// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT,
  planGPUTiledInference,
  type GPUTiledInferencePlan,
  type GPUTiledInferencePlanProps,
  type GPUTiledInferenceTile,
  type GPUTiledInferenceWindow
} from './tiled-inference-parameters';

const VIEWPORT_CACHE_ID = 'tiled-inference-viewport-cache';
// Revisions and byte budgets use exact integer arithmetic on the host.
const MAXIMUM_SAFE_COUNT = Number.MAX_SAFE_INTEGER;

export type TiledInferenceViewportCacheLevel = Omit<GPUTiledInferencePlanProps, 'id'> & {
  /** Initial revision for this grid. The level is grid.level, defaulting to zero. */
  inputRevision: number;
};

export type TiledInferenceViewportCacheProps = {
  id?: string;
  /** One immutable tiled-inference lattice per level of a single source pyramid. */
  levels: readonly TiledInferenceViewportCacheLevel[];
  /** Shared by predictions and embeddings. */
  maximumEntryCount: number;
  /** Maximum sum of the byte lengths declared for retained entries. */
  maximumCacheByteLength: number;
  /** Bounds the number of tile descriptors returned per request. */
  maximumViewportTileCount: number;
};

export type TiledInferenceViewportRequest = {
  level: number;
  /** Include weights, preprocessing, calibration and parameters in this identity. */
  modelId: string;
  /** Embeddings can use their encoder identity independently of any prediction head. */
  kind: 'prediction' | 'embedding';
  outputBounds?: GPURasterPixelBounds;
};

export type TiledInferenceViewportValue<Values, Validity> = Readonly<{
  /** For cloud mosaics, supply the model's pre-softmax logits in the stitcher's input layout. */
  values: Values;
  validity: Validity;
  /** Charge all retained payload bytes to the entry, including validity. */
  byteLength: number;
}>;

export type TiledInferenceViewportPublication<Values, Validity> = Readonly<{
  /** False for stale, duplicate or oversized results, or after cache disposal. */
  accepted: boolean;
  /** Payloads removed by this insertion, in eviction order. */
  evicted: readonly TiledInferenceViewportValue<Values, Validity>[];
}>;

export type TiledInferenceViewport<Values, Validity> = Readonly<{
  window: GPUTiledInferenceWindow;
  inputRevision: number;
  tiles: readonly Readonly<{
    tile: GPUTiledInferenceTile;
    value: TiledInferenceViewportValue<Values, Validity> | undefined;
    /**
     * Publish an immutable, completed tile result. A successful publication consumes this
     * request. A declined publication stays available to the caller for uncached use.
     */
    publish(
      value: TiledInferenceViewportValue<Values, Validity>
    ): TiledInferenceViewportPublication<Values, Validity>;
  }>[];
}>;

type CacheLevel = {
  plan: GPUTiledInferencePlan;
  inputRevision: number;
};

type CacheEntry<Values, Validity> = {
  level: number;
  bounds: GPURasterPixelBounds;
  value: TiledInferenceViewportValue<Values, Validity>;
};

type CachePublication = {
  key: string;
  level: number;
  bounds: GPURasterPixelBounds;
  inputRevision: number;
  accepted: boolean;
};

const DECLINED_PUBLICATION = Object.freeze({accepted: false, evicted: Object.freeze([])});

/**
 * Host-side residency of completed model artifacts over the GPUTiledInference lattice.
 * A record covers the full input tile, including halo and any tile-wide preprocessing.
 * Each overview uses its own pixel coordinates and revision. The caller declares edits in
 * every affected overview, conservatively accounting for resampling and other upstream work.
 *
 * Results are borrowed by identity. The caller owns the payloads, keeps them immutable and
 * alive while cached or in use, and manages submission and synchronization. A viewport is a
 * snapshot at its inputRevision. Discard that snapshot after the level advances. Removals
 * return the affected payloads so callers can release them after outstanding uses finish.
 */
export class TiledInferenceViewportCache<Values, Validity> {
  readonly id: string;
  private readonly maximumEntryCount: number;
  private readonly maximumCacheByteLength: number;
  private readonly maximumViewportTileCount: number;
  private readonly levels = new Map<number, CacheLevel>();
  private readonly entries = new Map<string, CacheEntry<Values, Validity>>();
  private retainedByteLength = 0;
  private destroyed = false;

  constructor(inputProps: TiledInferenceViewportCacheProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'levels',
      'maximumEntryCount',
      'maximumCacheByteLength',
      'maximumViewportTileCount'
    ]);
    const id = props.id ?? VIEWPORT_CACHE_ID;
    validateCapacity(id, 'maximumEntryCount', props.maximumEntryCount);
    validateCapacity(
      id,
      'maximumCacheByteLength',
      props.maximumCacheByteLength,
      1,
      MAXIMUM_SAFE_COUNT
    );
    validateCapacity(id, 'maximumViewportTileCount', props.maximumViewportTileCount);
    validateRequirement(
      id,
      Array.isArray(props.levels) && props.levels.length > 0,
      'levels must supply at least one tiled raster grid'
    );
    for (const [index, levelProps] of props.levels.entries()) {
      validateRequirement(
        id,
        levelProps !== null && typeof levelProps === 'object',
        `levels[${index}] must supply a tiled raster grid and inputRevision`
      );
      const fields = captureConstructionFields(levelProps, [
        'grid',
        'tileWidth',
        'tileHeight',
        'halo',
        'receptiveFieldRadius',
        'inputRevision'
      ]);
      const plan = planGPUTiledInference({...fields, id});
      const level = plan.grid.level ?? 0;
      validateRequirement(
        id,
        !this.levels.has(level),
        `levels must contain unique grid.level values (duplicate ${level})`
      );
      validateCapacity(
        id,
        `levels[${index}].inputRevision`,
        fields.inputRevision,
        0,
        MAXIMUM_SAFE_COUNT
      );
      this.levels.set(level, {plan, inputRevision: fields.inputRevision});
    }
    this.id = id;
    this.maximumEntryCount = props.maximumEntryCount;
    this.maximumCacheByteLength = props.maximumCacheByteLength;
    this.maximumViewportTileCount = props.maximumViewportTileCount;
  }

  /** Resolve row-major tiles on the original global lattice, including overlap contributors. */
  requestViewport(request: TiledInferenceViewportRequest): TiledInferenceViewport<Values, Validity> {
    const {level, modelId, kind, outputBounds} = request;
    const state = this.getLevel(level);
    validateRequirement(
      this.id,
      typeof modelId === 'string' && modelId.length > 0,
      'modelId must be a nonempty string'
    );
    validateRequirement(
      this.id,
      kind === 'prediction' || kind === 'embedding',
      'kind must be prediction or embedding'
    );
    const {plan} = state;
    const window = plan.getWindow(outputBounds);
    validateCapacity(
      this.id,
      'viewport tileCount',
      window.tileCount,
      1,
      this.maximumViewportTileCount
    );
    const {inputRevision} = state;
    const [firstColumn, firstRow, lastColumn] = window.tileBounds;
    const columnCount = lastColumn - firstColumn;
    const tiles = Array.from({length: window.tileCount}, (_, ordinal) => {
      const column = firstColumn + (ordinal % columnCount);
      const row = firstRow + Math.floor(ordinal / columnCount);
      const tile = plan.getTile(row * plan.tileColumns + column);
      // Each level's map entries always represent that level's current revision.
      const key = JSON.stringify([level, tile.bounds, kind, modelId]);
      const entry = this.entries.get(key);
      if (entry) {
        this.entries.delete(key);
        this.entries.set(key, entry);
      }
      const publication = {key, level, bounds: tile.bounds, inputRevision, accepted: false};
      return Object.freeze({
        tile,
        value: entry?.value,
        publish: (value: TiledInferenceViewportValue<Values, Validity>) =>
          this.publish(publication, value)
      });
    });
    return Object.freeze({window, inputRevision, tiles: Object.freeze(tiles)});
  }

  /**
   * Advance a level to a strictly newer revision and return removed payloads. Entries whose
   * full tile bounds intersect the half-open edit are dropped. Omitted bounds invalidate the
   * whole level. Equal edges represent an empty edit. Intersection clips to the tile bounds.
   */
  invalidate(
    level: number,
    inputRevision: number,
    pixelBounds?: GPURasterPixelBounds
  ): readonly TiledInferenceViewportValue<Values, Validity>[] {
    const state = this.getLevel(level);
    let edit: GPURasterPixelBounds | undefined;
    if (pixelBounds !== undefined) {
      validateRequirement(
        this.id,
        Array.isArray(pixelBounds) && pixelBounds.length === 4,
        'pixelBounds must contain four half-open edges'
      );
      const [left, top, right, bottom] = pixelBounds;
      edit = [left, top, right, bottom];
      for (const [index, edge] of edit.entries()) {
        validateCapacity(
          this.id,
          `pixelBounds[${index}]`,
          edge,
          0,
          MAXIMUM_TILED_INFERENCE_ELEMENT_COUNT
        );
      }
      validateRequirement(
        this.id,
        left <= right && top <= bottom,
        'pixelBounds must have ordered half-open edges'
      );
    }

    validateCapacity(
      this.id,
      'inputRevision',
      inputRevision,
      state.inputRevision + 1,
      MAXIMUM_SAFE_COUNT
    );
    const invalidated: TiledInferenceViewportValue<Values, Validity>[] = [];
    if (!edit || (edit[0] < edit[2] && edit[1] < edit[3])) {
      for (const [key, entry] of this.entries) {
        if (entry.level === level && (!edit || intersects(entry.bounds, edit))) {
          invalidated.push(entry.value);
          this.removeEntry(key, entry);
        }
      }
    }
    state.inputRevision = inputRevision;
    return invalidated;
  }

  /** Permanently close this cache and return its remaining borrowed payloads. */
  destroy(): readonly TiledInferenceViewportValue<Values, Validity>[] {
    this.destroyed = true;
    const values = Array.from(this.entries.values(), entry => entry.value);
    this.entries.clear();
    this.levels.clear();
    this.retainedByteLength = 0;
    return values;
  }

  private getLevel(level: number): CacheLevel {
    validateRequirement(this.id, !this.destroyed, 'cache must be live');
    const state = this.levels.get(level);
    validateRequirement(
      this.id,
      state !== undefined,
      `level must be one of the declared grid.level values (received ${level})`
    );
    return state;
  }

  private publish(
    publication: CachePublication,
    value: TiledInferenceViewportValue<Values, Validity>
  ): TiledInferenceViewportPublication<Values, Validity> {
    if (this.destroyed || publication.accepted) return DECLINED_PUBLICATION;
    const {key, level, bounds, inputRevision} = publication;
    const state = this.getLevel(level);
    if (state.inputRevision !== inputRevision || this.entries.has(key)) return DECLINED_PUBLICATION;
    validateRequirement(
      this.id,
      value !== null && typeof value === 'object',
      'value must supply values, validity and byteLength'
    );
    const captured = captureConstructionFields(value, ['values', 'validity', 'byteLength']);
    if (
      this.destroyed ||
      publication.accepted ||
      state.inputRevision !== inputRevision ||
      this.entries.has(key)
    ) {
      return DECLINED_PUBLICATION;
    }
    validateRequirement(
      this.id,
      captured.values !== undefined && captured.values !== null,
      'value.values must supply a non-null payload'
    );
    validateRequirement(
      this.id,
      captured.validity !== undefined && captured.validity !== null,
      'value.validity must supply a non-null payload'
    );
    validateCapacity(this.id, 'value.byteLength', captured.byteLength, 1, MAXIMUM_SAFE_COUNT);
    if (captured.byteLength > this.maximumCacheByteLength) return DECLINED_PUBLICATION;

    // Map iteration visits entries from least to most recently used.
    const availableByteLength = this.maximumCacheByteLength - captured.byteLength;
    const evicted: TiledInferenceViewportValue<Values, Validity>[] = [];
    for (const [oldKey, oldEntry] of this.entries) {
      if (
        this.entries.size < this.maximumEntryCount &&
        this.retainedByteLength <= availableByteLength
      ) {
        break;
      }
      evicted.push(oldEntry.value);
      this.removeEntry(oldKey, oldEntry);
    }
    this.entries.set(key, {level, bounds, value: captured});
    this.retainedByteLength += captured.byteLength;
    publication.accepted = true;
    return {accepted: true, evicted};
  }

  private removeEntry(key: string, entry: CacheEntry<Values, Validity>): void {
    this.entries.delete(key);
    this.retainedByteLength -= entry.value.byteLength;
  }
}

function intersects(first: GPURasterPixelBounds, second: GPURasterPixelBounds): boolean {
  return (
    first[0] < second[2] &&
    second[0] < first[2] &&
    first[1] < second[3] &&
    second[1] < first[3]
  );
}
