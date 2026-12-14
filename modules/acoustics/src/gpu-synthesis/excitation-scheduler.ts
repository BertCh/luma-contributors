// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  clearExcitationRecords,
  createExcitationRecords,
  type ExcitationRecordFields,
  writeExcitationRecord
} from './excitation-records';
import {createReleasedPluckShape, type StiffStringStaticModel} from './string-bank-parameters';
import type {
  LateExcitationPolicy,
  ScheduleResult,
  SynthesisTimeAnchor
} from './synthesis-engine-types';

/** Bank addressed by a normalized excitation. @internal */
export type ExcitationBank = 'modal' | 'string' | 'membrane';

/** Physical excitation ready to pack, apart from the block-relative frame. @internal */
export type BankExcitation = Omit<ExcitationRecordFields, 'frameOffset' | 'pluckRampFrames'> & {
  bank: ExcitationBank;
  pluckTiming?: 'onset' | 'release';
};

type QueuedExcitation = BankExcitation & {
  frame: number;
  frameOffset: number;
  releaseFrame?: number;
  pluckRampFrames?: number;
  compressedPluck?: boolean;
  releasedPluckShape?: Float32Array;
};

/** Snapshot of the scheduler at a block boundary, with onsets in signed engine frames. */
export interface ExcitationScheduleState {
  readonly pending: readonly Readonly<QueuedExcitation>[];
  readonly active: readonly Readonly<QueuedExcitation>[];
  readonly lateExcitations: number;
  readonly droppedExcitations: number;
  readonly deferredExcitations: number;
  /** Omitted by snapshots taken before release-timed ramps were introduced. */
  readonly compressedPluckCount?: number;
}

/** Converts audio-clock seconds to the nearest wrapping engine frame using a clock anchor. */
export function getFrameForTime(
  seconds: number,
  anchor: SynthesisTimeAnchor,
  sampleRate: number
): number {
  const offset = Math.round((seconds - anchor.seconds) * sampleRate);
  if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(anchor.frame) || !(sampleRate > 0)) {
    throw new RangeError(
      'ExcitationScheduler requires a finite clock offset and an integer anchor frame'
    );
  }
  return ((anchor.frame | 0) + (offset | 0)) | 0;
}

const ID = 'ExcitationScheduler';
const EXACT_FLOAT_FRAME_LIMIT = 2 ** 24;

/** Buckets absolute onsets into preallocated bank records. @internal */
export class ExcitationScheduler {
  /** Packed record arrays reused on each call to prepareBlock. */
  readonly records: Readonly<Record<ExcitationBank, Float32Array>>;
  /** Next unsubmitted absolute int32 frame. */
  renderFrame: number;
  /** Count of events scheduled after their target frame. */
  lateExcitations = 0;
  /** Count of late events discarded by policy. */
  droppedExcitations = 0;
  /** Count of deferrals, including an additional count for each subsequent full block. */
  deferredExcitations = 0;
  /** Count of release ramps with insufficient lead for their original length. */
  compressedPluckCount = 0;
  /**
   * Optional displacement payload in metres. Each string record owns stateStride floats,
   * starting at its record index times stateStride. Only static-release records read it.
   */
  readonly releasedPluckShapes?: Float32Array<ArrayBuffer>;
  /** Exclusive end of the last static shape in this block, measured in floats. */
  releasedPluckEnd = 0;
  /** Whether the prepared block uses the displacement payload. */
  get hasReleasedPluckShapes(): boolean {
    return this.releasedPluckEnd > 0;
  }
  private readonly pending: QueuedExcitation[] = [];
  private readonly active: QueuedExcitation[] = [];
  private readonly counts = {modal: 0, string: 0, membrane: 0};
  private readonly timeStep: number;

  /** Occupied records form a dense prefix of each prepared bank. */
  getRecordCount(bank: ExcitationBank): number {
    return this.counts[bank];
  }

  /** Configures packed record capacity and a block duration in frames at the given sample rate. */
  constructor(
    private readonly blockFrames: number,
    sampleRate: number,
    private readonly capacity: number,
    private readonly latePolicy: LateExcitationPolicy,
    startFrame: number,
    private readonly releasedPlucks?: {
      stateStride: number;
      models: readonly StiffStringStaticModel[];
    }
  ) {
    validateCapacity(ID, 'blockFrames', blockFrames, 1, EXACT_FLOAT_FRAME_LIMIT);
    validateCapacity(ID, 'excitationCapacity', capacity, 1, 0xffffff);
    this.timeStep = Math.fround(1 / sampleRate);
    validateRequirement(
      ID,
      this.timeStep > 0 && Number.isFinite(this.timeStep),
      'sampleRate must give a positive finite float32 time step'
    );
    validateRequirement(
      ID,
      latePolicy === 'drop' || latePolicy === 'play-at-next-block',
      'lateExcitationPolicy must be drop or play-at-next-block'
    );
    this.renderFrame = this.validateFrame(startFrame);
    this.records = {
      modal: createExcitationRecords(capacity),
      string: createExcitationRecords(capacity),
      membrane: createExcitationRecords(capacity)
    };
    if (releasedPlucks)
      this.releasedPluckShapes = new Float32Array(capacity * releasedPlucks.stateStride);
  }

  /** Queues a normalized event. Frames assume a horizon shorter than half an int32 cycle. */
  schedule(frame: number, excitation: BankExcitation): ScheduleResult {
    if (!Number.isSafeInteger(frame)) return {status: 'rejected', reason: 'invalid-frame'};
    frame |= 0;
    const duration = Math.fround(excitation.duration ?? 0);
    // The bank subtracts packed float32 frame offsets. Keep every elapsed pulse frame exact.
    if (
      !Number.isFinite(duration) ||
      duration < 0 ||
      duration > Math.fround((EXACT_FLOAT_FRAME_LIMIT - this.blockFrames) * this.timeStep)
    ) {
      return {status: 'rejected', reason: 'invalid-event'};
    }
    if (
      (excitation.releasedPluck || excitation.pluckTiming === 'release') &&
      (excitation.bank !== 'string' ||
        excitation.kind !== 'pluck' ||
        (!excitation.releasedPluck && duration === 0))
    ) {
      return {status: 'rejected', reason: 'invalid-event'};
    }
    const late = ((frame - this.renderFrame) | 0) < 0;
    if (late) {
      this.lateExcitations++;
      if (this.latePolicy === 'drop') {
        this.droppedExcitations++;
        return {status: 'dropped', reason: 'late'};
      }
      frame = this.renderFrame;
    }

    const queued: QueuedExcitation = {...excitation, duration, frame, frameOffset: 0};
    if (excitation.releasedPluck) {
      const model = this.releasedPlucks?.models[excitation.elementIndex];
      if (!model) return {status: 'rejected', reason: 'invalid-event'};
      queued.releasedPluckShape = createReleasedPluckShape(
        model,
        excitation.positionX,
        excitation.amplitude
      );
      if (!queued.releasedPluckShape.every(Number.isFinite))
        return {status: 'rejected', reason: 'invalid-event'};
    } else if (excitation.pluckTiming === 'release') {
      // Use the same first unloaded frame as the legacy float32 pulse clock.
      let rampFrames = Math.ceil(duration / this.timeStep);
      while (Math.fround((rampFrames - 1) * this.timeStep) >= duration) rampFrames--;
      while (Math.fround(rampFrames * this.timeStep) < duration) rampFrames++;
      queued.releaseFrame = frame;
      queued.frame = (frame - rampFrames) | 0;
      if (((frame - this.renderFrame) | 0) < rampFrames)
        this.compressPluckRamp(queued, this.renderFrame, frame);
      else this.setPluckRampLength(queued, rampFrames);
    }

    let lower = 0;
    let upper = this.pending.length;
    while (lower < upper) {
      const middle = Math.floor((lower + upper) / 2);
      if (((queued.frame - this.pending[middle].frame) | 0) < 0) upper = middle;
      else lower = middle + 1;
    }
    this.pending.splice(lower, 0, queued);
    return {status: late ? 'late' : 'scheduled', frame};
  }

  /** Packs and advances the next block. Continuing pulses retain their slots until completion. */
  prepareBlock(): number {
    const startFrame = this.renderFrame;
    const nextFrame = (startFrame + this.blockFrames) | 0;
    clearExcitationRecords(this.records.modal);
    clearExcitationRecords(this.records.string);
    clearExcitationRecords(this.records.membrane);
    this.releasedPluckEnd = 0;
    this.counts.modal = this.counts.string = this.counts.membrane = 0;

    let used = this.active.length;
    let retained = 0;
    for (let index = 0; index < this.active.length; index++) {
      const excitation = this.active[index];
      this.packExcitation(excitation, startFrame);
      if (this.continuesAt(excitation, nextFrame)) this.active[retained++] = excitation;
    }
    this.active.length = retained;

    let index = 0;
    for (; index < this.pending.length && used < this.capacity; index++) {
      const excitation = this.pending[index];
      if (((excitation.frame - nextFrame) | 0) >= 0) break;
      this.packExcitation(excitation, startFrame);
      if (this.continuesAt(excitation, nextFrame)) this.active.push(excitation);
      used++;
    }
    let deferred = index;
    while (deferred < this.pending.length && ((this.pending[deferred].frame - nextFrame) | 0) < 0) {
      const excitation = this.pending[deferred++];
      if (excitation.releaseFrame === undefined) excitation.frame = nextFrame;
      else this.compressPluckRamp(excitation, nextFrame, excitation.releaseFrame);
      this.deferredExcitations++;
    }
    if (index > 0) {
      for (let remaining = index; remaining < this.pending.length; remaining++) {
        this.pending[remaining - index] = this.pending[remaining];
      }
      this.pending.length -= index;
    }
    this.renderFrame = nextFrame;
    return startFrame;
  }

  /** Clears events and moves the clock to the requested frame. Counters remain cumulative. */
  resetTo(frame: number): void {
    this.renderFrame = this.validateFrame(frame);
    this.pending.length = this.active.length = 0;
  }

  /** Copies pending and active records for transfer at the current frame. */
  exportState(): ExcitationScheduleState {
    return {
      pending: this.pending.map(copyQueuedExcitation),
      active: this.active.map(copyQueuedExcitation),
      lateExcitations: this.lateExcitations,
      droppedExcitations: this.droppedExcitations,
      deferredExcitations: this.deferredExcitations,
      compressedPluckCount: this.compressedPluckCount
    };
  }

  /** Restores a matching scheduler's records and counters at the given absolute frame. */
  importState(frame: number, state: ExcitationScheduleState): void {
    validateCapacity(ID, 'state.active.length', state.active.length, 0, this.capacity);
    this.resetTo(frame);
    for (const excitation of state.pending) this.pending.push(copyQueuedExcitation(excitation));
    for (const excitation of state.active) this.active.push(copyQueuedExcitation(excitation));
    this.lateExcitations = state.lateExcitations;
    this.droppedExcitations = state.droppedExcitations;
    this.deferredExcitations = state.deferredExcitations;
    this.compressedPluckCount = state.compressedPluckCount ?? 0;
  }

  private packExcitation(excitation: QueuedExcitation, startFrame: number): void {
    excitation.frameOffset = (excitation.frame - startFrame) | 0;
    const record = this.counts[excitation.bank]++;
    writeExcitationRecord(this.records[excitation.bank], record, excitation);
    if (excitation.releasedPluckShape && this.releasedPlucks) {
      this.releasedPluckShapes!.set(
        excitation.releasedPluckShape,
        record * this.releasedPlucks.stateStride
      );
      this.releasedPluckEnd = (record + 1) * this.releasedPlucks.stateStride;
    }
  }

  private continuesAt(excitation: QueuedExcitation, frame: number): boolean {
    const elapsedFrames = (frame - excitation.frame) | 0;
    if (excitation.pluckRampFrames !== undefined) return elapsedFrames < excitation.pluckRampFrames;
    return Math.fround(elapsedFrames * this.timeStep) < (excitation.duration ?? 0);
  }

  private compressPluckRamp(
    excitation: QueuedExcitation,
    startFrame: number,
    releaseFrame: number
  ): void {
    if (!excitation.compressedPluck) {
      this.compressedPluckCount++;
      excitation.compressedPluck = true;
    }
    excitation.frame = startFrame;
    this.setPluckRampLength(excitation, Math.max(1, (releaseFrame - startFrame) | 0));
  }

  private setPluckRampLength(excitation: QueuedExcitation, rampFrames: number): void {
    excitation.pluckRampFrames = rampFrames;
    excitation.duration = Math.fround(rampFrames * this.timeStep);
  }

  private validateFrame(frame: number): number {
    if (!Number.isSafeInteger(frame))
      throw new RangeError('ExcitationScheduler frame must be an integer');
    return frame | 0;
  }
}

function copyQueuedExcitation(excitation: Readonly<QueuedExcitation>): QueuedExcitation {
  const {releasedPluckShape} = excitation;
  return releasedPluckShape
    ? {...excitation, releasedPluckShape: releasedPluckShape.slice()}
    : {...excitation};
}
