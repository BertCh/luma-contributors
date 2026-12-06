// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCameraFrameStamp} from '../contracts/camera-geometry';

/** Signed integer microseconds, with bigint for values outside the safe number range. */
export type PerceptionTimestampMicroseconds = GPUCameraFrameStamp['timestampMicroseconds'];

/** One caller-prepared input shape and its initial per-submission GPU cost. */
export type PerceptionResolution = Readonly<{
  width: number;
  height: number;
  estimatedGPUTimeMilliseconds: number;
}>;

export type PerceptionStageDependency = Readonly<{
  stageId: string;
  /** Defaults to 'cached'. 'current-frame' requires publication on this frame. */
  freshness?: 'cached' | 'current-frame';
}>;

export type PerceptionStage = Readonly<{
  id: string;
  /** Unique name of the caller-owned resident result. */
  outputSlot: string;
  /** Positive Hertz, 'every-frame' for critical work, or 'on-demand' for requests. */
  targetRate: number | 'every-frame' | 'on-demand';
  dependencies?: readonly PerceptionStageDependency[];
  /** Inherit source provenance from this declared dependency. Omission uses the current frame. */
  sourceFrameDependency?: string;
  /**
   * Cached producer that supersedes this leaf stage when it publishes on the same frame.
   * Each producer can have one fallback.
   */
  fallbackFor?: string;
  /** In increasing input size, with neither dimension decreasing. One entry fixes the shape. */
  resolutions: readonly PerceptionResolution[];
}>;

export type PerceptionSchedulerProps = Readonly<{
  id?: string;
  /** GPU time reserved for perception per frame, after the caller's display allowance. */
  gpuTimeBudgetMilliseconds: number;
  stages: readonly PerceptionStage[];
}>;

export type PerceptionTiming = Readonly<{
  stageId: string;
  submittedFrameId: number;
  /** Copy the originating run's epoch to reject feedback across a seek or invalid clock. */
  clockEpoch?: number;
  resolutionIndex: number;
  gpuTimeMilliseconds: number;
  /** Omission means caller-reported timing. */
  source?: 'gpu' | 'caller';
}>;

type PerceptionFrameSignals = Readonly<{
  /** Non-negative safe integer source frame index. A repeated or lower index starts a new epoch. */
  frameId: number;
  /** Normalized motion in [0, 1]. Omission means zero. */
  motionMagnitude?: number;
  interacting?: boolean;
  /** Requests coalesce by known stage ID and persist until successful submission. */
  requestedStageIds?: readonly string[];
  /** Available prior-frame costs, tagged with the original submission's frame and resolution. */
  timings?: readonly PerceptionTiming[];
  /** Report a busy queue to keep all perception work out of this frame. */
  queueBusy?: boolean;
}>;

export type PerceptionFrame = PerceptionFrameSignals &
  (
    | Readonly<{
        /** Signed source timestamp. A lower timestamp starts a new epoch. */
        timestampMicroseconds: PerceptionTimestampMicroseconds;
        timeMilliseconds?: never;
      }>
    | Readonly<{
        timestampMicroseconds?: never;
        /** @deprecated Pass integer timestampMicroseconds. This input rounds to safe microseconds. */
        timeMilliseconds: number;
      }>
  );

/** Clock disposition for this call. Invalid clocks clear the epoch and suppress submissions. */
export type PerceptionClockStatus = 'ok' | 'reset' | 'invalidInput';

export type PerceptionCachedOutput = Readonly<{
  stageId: string;
  outputSlot: string;
  submittedFrameId: number;
  submittedTimestampMicroseconds: PerceptionTimestampMicroseconds;
  /** @deprecated Display projection of submittedTimestampMicroseconds. */
  submittedTimeMilliseconds: number;
  sourceFrameId: number;
  sourceTimestampMicroseconds: PerceptionTimestampMicroseconds;
  /** @deprecated Display projection of sourceTimestampMicroseconds. */
  sourceTimeMilliseconds: number;
  /** Current source frame index minus the cited source frame index. */
  ageFrames: number;
  ageMicroseconds: PerceptionTimestampMicroseconds;
  /** @deprecated Display projection of ageMicroseconds. */
  ageMilliseconds: number;
  resolutionIndex: number;
  resolution: PerceptionResolution;
}>;

/** One admitted run. Dependency metadata follows declaration order and reflects actual submissions. */
export type PerceptionStageRun = Readonly<{
  stageId: string;
  outputSlot: string;
  /** Changes after a seek or invalid clock so temporal GPU state can restart before encoding. */
  clockEpoch: number;
  submittedFrameId: number;
  submittedTimestampMicroseconds: PerceptionTimestampMicroseconds;
  /** @deprecated Display projection of submittedTimestampMicroseconds. */
  submittedTimeMilliseconds: number;
  sourceFrameId: number;
  sourceTimestampMicroseconds: PerceptionTimestampMicroseconds;
  /** @deprecated Display projection of sourceTimestampMicroseconds. */
  sourceTimeMilliseconds: number;
  resolutionIndex: number;
  resolution: PerceptionResolution;
  estimatedGPUTimeMilliseconds: number;
  dependencies: readonly PerceptionCachedOutput[];
}>;

/**
 * True acknowledges enqueue with a fresh output. False means the stage was skipped without work.
 * Report enqueued work with a skipped writer separately so its cost stays in the frame budget.
 * Report invalidation when a failure may already have queued writes to the output slot.
 */
export type PerceptionStageSubmission =
  | boolean
  | Readonly<{enqueued: true}>
  | Readonly<{invalidateOutput: true; error: unknown}>;

/** Host-side scheduling status. 'submitted' acknowledges enqueue of a publishing writer. */
export type PerceptionStageStatus =
  | 'not-due'
  | 'budget'
  | 'queue-busy'
  | 'dependency-unavailable'
  | 'skipped'
  | 'failed'
  | 'invalidInput'
  | 'submitted';

export type PerceptionFrameResult = Readonly<{
  clockStatus: PerceptionClockStatus;
  clockEpoch: number;
  /** Successful submissions that published a slot, in queue order. */
  submissions: readonly PerceptionStageRun[];
  /** Latest submitted metadata for each initialized output slot, aged against this frame. */
  outputs: ReadonlyMap<string, PerceptionCachedOutput>;
  status: ReadonlyMap<string, PerceptionStageStatus>;
  /** Target cadence before frame sampling and admission. Requests and critical work have no Hertz cap. */
  ratesHz: ReadonlyMap<string, number>;
  /** Sum of the predicted costs of work queued or potentially queued, rounded to nanoseconds. */
  estimatedGPUTimeMilliseconds: number;
  /** Synchronous preparation or submission errors, by stage ID. */
  errors: ReadonlyMap<string, unknown>;
  /** Replay these timing inputs and the queue signal with the same frame clock and submit outcomes. */
  timings: readonly PerceptionTiming[];
  queueBusy: boolean;
}>;
