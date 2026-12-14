// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getRasterRegionWorldCentroid} from '@luma.gl/graph/gpu-raster';
import {
  AnalysisValidationError,
  validateCapacity,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUEmbeddingFewShotClassifierParameterValues,
  type GPUEmbeddingFewShotClassifierProps
} from '@luma-contributors/analysis/raster-analysis';
import {LadderCoordinator} from '../../../computation-views/coordinator/ladder-coordinator';
import type {CoordinatorWriter} from '../../../computation-views/types';
import {
  createFewShotMapCorrectionReplay,
  type FewShotMapCorrectionImport,
  type FewShotMapCorrectionResult
} from './few-shot-map-correction-replay';
import {getCheckedPixelEditPosition} from './pixel-edit-position';

const LENS_ID = 'few-shot-map-correction';
const MISSING_CLASS = 0xffffffff;

/** Slot replacements are absolute and may change a label's class, location, or both. */
export type FewShotMapCorrectionEdit =
  | {kind: 'set'; slot: number; classIndex: number; position: readonly [number, number]}
  | {kind: 'set-pixel'; slot: number; classIndex: number; pixelId: number}
  | {kind: 'erase'; slot: number};

export type FewShotMapCorrectionLensProps = {
  /** Use a distinct id for each lens on a shared coordinator. */
  id?: string;
  coordinator?: LadderCoordinator;
  /** Display names indexed by the original classifier class IDs. */
  classes: readonly string[];
  temperature?: number;
  /**
   * Bind all classifier views once. Storage remains caller-owned and device-local. Keep vectors
   * and mask fixed for the lens lifetime and reserve its writable buffers for this lens.
   */
  bind(importBuffer: FewShotMapCorrectionImport): GPUEmbeddingFewShotClassifierProps;
};

export type FewShotMapCorrectionFrame = Readonly<FewShotMapCorrectionResult & {revision: number}>;

export type FewShotMapCorrectionCommit =
  | {
      status: 'applied';
      frame: FewShotMapCorrectionFrame;
      /** Delivery failed after the frame committed. The next edit uses the new revision. */
      notificationFailure?: {error: unknown};
    }
  | {status: 'stale'; revision: number};

/** Coordinates revisioned map edits against a single persistent classifier replay. */
export class FewShotMapCorrectionLens {
  readonly id: string;
  readonly coordinator: LadderCoordinator;
  readonly revisionParam: string;
  readonly pixelParam: string;
  readonly classes: readonly string[];
  readonly width: number;
  readonly height: number;
  readonly labelCapacity: number;

  private readonly replay: ReturnType<typeof createFewShotMapCorrectionReplay>;
  private readonly parameters: Uint32Array;
  private readonly ownsCoordinator: boolean;
  private currentFrame?: FewShotMapCorrectionFrame;
  private pending: Promise<void> = Promise.resolve();
  private closing?: Promise<void>;
  private failed = false;

  constructor(
    device: Device,
    {id = LENS_ID, coordinator, classes, temperature, bind}: FewShotMapCorrectionLensProps
  ) {
    validateRequirement(
      LENS_ID,
      typeof id === 'string' && id.trim().length > 0,
      'id must be a nonempty string'
    );
    validateRequirement(id, device?.type === 'webgpu', 'device must be WebGPU');
    validateRequirement(id, Array.isArray(classes), 'classes must contain nonempty string names');
    const classNames: string[] = [...classes];
    validateRequirement(
      id,
      classNames.every(name => typeof name === 'string' && name.trim().length > 0),
      'classes must contain nonempty string names'
    );
    validateRequirement(id, typeof bind === 'function', 'bind must be a classifier storage binder');
    this.id = id;
    this.revisionParam = `${id}.revision`;
    this.pixelParam = `${id}.pixel`;
    this.classes = Object.freeze(classNames);
    try {
      this.parameters = getGPUEmbeddingFewShotClassifierParameterValues({temperature});
    } catch (error) {
      if (!(error instanceof AnalysisValidationError)) throw error;
      throw new AnalysisValidationError(id, error.message.slice(error.id.length + 1), {
        code: error.code,
        path: error.path,
        received: error.received,
        expected: error.expected
      });
    }
    this.replay = createFewShotMapCorrectionReplay(device, id, bind, this.classes.length);
    this.width = this.replay.grid.width;
    this.height = this.replay.grid.height;
    this.labelCapacity = this.replay.labelCapacity;
    this.ownsCoordinator = coordinator === undefined;
    this.coordinator = coordinator ?? new LadderCoordinator({id});
  }

  /** Treat the snapshot's typed arrays as read-only. Later replays allocate independent snapshots. */
  get frame(): FewShotMapCorrectionFrame | undefined {
    return this.currentFrame;
  }

  get revision(): number {
    return this.currentFrame?.revision ?? 0;
  }

  /** Pixel IDs are row-major. Positions use the source grid's native CRS and axis order. */
  positionForPixel(pixelId: number): readonly [number, number] {
    validateCapacity(this.id, 'pixelId', pixelId, 0, this.replay.pixelCount - 1);
    const grid = this.replay.grid;
    const center = grid.pixelInterpretation === 'area' ? 0.5 : 0;
    return getRasterRegionWorldCentroid(
      grid,
      (pixelId % grid.width) + center,
      Math.floor(pixelId / grid.width) + center
    );
  }

  /** Resolve only the live suggestion prefix; the classifier is the sole authority on ordering. */
  getSuggestion(rank: number) {
    const frame = this.currentFrame;
    if (!frame || !Number.isInteger(rank) || rank < 0 || rank >= frame.suggestions.count) return;
    const pixelId = frame.suggestions.ids[rank];
    return {rank, pixelId, position: this.positionForPixel(pixelId), margin: frame.margin[pixelId]};
  }

  /** Shares the inspected raster pixel with any linked view of this scenario. */
  selectPixel(
    pixelId: number,
    expectedRevision: number,
    writer: CoordinatorWriter = 'pointer'
  ): boolean {
    if (this.closing || !this.currentFrame || expectedRevision !== this.revision) return false;
    validateCapacity(this.id, 'pixelId', pixelId, 0, this.replay.pixelCount - 1);
    return this.coordinator.setParam(this.pixelParam, pixelId, {
      writer,
      heat: 'hot',
      label: 'Inspect pixel'
    });
  }

  /**
   * Initialize with revision 0, with or without seed labels. Subsequent calls reuse the classifier
   * state, never reset it, and give the GPU every edit in order. A stale request queues no GPU work.
   * Revisions advance even when the GPU reports a partially rejected or empty batch.
   */
  async applyEdits(
    expectedRevision: number,
    edits: readonly FewShotMapCorrectionEdit[],
    writer: CoordinatorWriter = 'pointer'
  ): Promise<FewShotMapCorrectionCommit> {
    this.requireAvailable();
    if (expectedRevision !== this.revision) return {status: 'stale', revision: this.revision};

    validateCapacity(this.id, 'edits.length', edits.length, 0, this.replay.editCapacity);
    const positions = new Float32Array(edits.length * 2);
    const words = new Uint32Array(edits.length * 2);
    let editRow = 0;
    for (const edit of edits) {
      const name = `edits[${editRow}]`;
      validateRequirement(
        this.id,
        edit?.kind === 'set' || edit?.kind === 'set-pixel' || edit?.kind === 'erase',
        `${name}.kind must be set, set-pixel or erase`
      );
      validateCapacity(this.id, `${name}.slot`, edit.slot, 0, MISSING_CLASS);
      const offset = editRow * 2;
      words[offset] = edit.slot;
      words[offset + 1] = MISSING_CLASS;
      if (edit.kind !== 'erase') {
        // The GPU rejects out-of-range class and slot words per row. Reserve its removal sentinel.
        validateCapacity(this.id, `${name}.classIndex`, edit.classIndex, 0, MISSING_CLASS - 1);
        if (edit.kind === 'set-pixel') {
          const center = this.positionForPixel(edit.pixelId);
          const packed = getCheckedPixelEditPosition(this.replay.grid, edit.pixelId, center);
          validateRequirement(
            this.id,
            packed !== undefined,
            `${name}.pixelId ${edit.pixelId} cannot be addressed reliably at float32 map precision`
          );
          positions.set(packed, offset);
        } else {
          const {position} = edit;
          validateRequirement(
            this.id,
            position?.length === 2 &&
              typeof position[0] === 'number' &&
              typeof position[1] === 'number',
            `${name}.position must contain two numeric native coordinates`
          );
          positions.set(position, offset);
        }
        words[offset + 1] = edit.classIndex;
      }
      editRow++;
    }

    const commit = this.pending.then(async (): Promise<FewShotMapCorrectionCommit> => {
      this.requireAvailable();
      if (expectedRevision !== this.revision) return {status: 'stale', revision: this.revision};

      // The classifier's replay record is [temperature bits, edit count, reset].
      this.parameters[1] = words.length / 2;
      this.parameters[2] = Number(this.currentFrame === undefined);
      let result: FewShotMapCorrectionResult;
      try {
        result = await this.replay.run(positions, words, this.parameters);
      } catch (error) {
        // GPU state may already have changed. Continuing from the old revision could double-apply edits.
        this.failed = true;
        throw error;
      }

      const frame = Object.freeze({...result, revision: expectedRevision + 1});
      this.currentFrame = frame;
      if (!this.closing) {
        try {
          this.coordinator.setParam(this.revisionParam, frame.revision, {
            writer,
            heat: 'hot',
            label: 'Apply map corrections'
          });
        } catch (error) {
          return {status: 'applied', frame, notificationFailure: {error}};
        }
      }
      return {status: 'applied', frame};
    });
    this.pending = commit.then(
      () => undefined,
      () => undefined
    );
    return commit;
  }

  /** Waits for submitted work before releasing the compiled graph. Release your imports afterward. */
  destroy(): Promise<void> {
    this.closing ??= this.pending.then(() => {
      try {
        this.replay.destroy();
      } finally {
        if (this.ownsCoordinator) this.coordinator.destroy();
      }
    });
    return this.closing;
  }

  private requireAvailable(): void {
    validateRequirement(
      this.id,
      !this.closing && !this.failed,
      'session must be open with usable classifier state'
    );
  }
}
