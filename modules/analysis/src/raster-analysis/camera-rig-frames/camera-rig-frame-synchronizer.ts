// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_CAMERA_AVAILABILITY,
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp,
  type GPUCameraFrameStamp
} from '../../analysis-core/contracts/camera-geometry';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {VideoFrameReplayEntry} from '../video-frame-tensor/index';
import {
  CAMERA_RIG_FRAMES_ID,
  captureCameraRigCameras,
  validateCameraRigDuration,
  type CameraRigFrameSynchronizerProps,
  type GPUCameraRigCamera,
  type GPUCameraRigPinholeIntrinsics
} from './camera-rig-frames-parameters';

type FrameTime = GPUCameraFrameStamp['timestampMicroseconds'];
const MISSING_FRAME_INDEX_WORD = 0xffffffff;

export type GPUCameraRigFrame<Frame, Timestamp extends FrameTime = number> = VideoFrameReplayEntry<
  Frame,
  Timestamp
>;

/** By camera ID. Each list is in ascending source timestamp, with equal times by ascending index. */
export type GPUCameraRigFrameWindows<Frame, Timestamp extends FrameTime = number> = ReadonlyMap<
  string,
  readonly GPUCameraRigFrame<Frame, Timestamp>[]
>;

type GPUCameraRigFrameTiming = Readonly<{
  /** Signed corrected timestamp in the rig clock. */
  rigTimestampMicroseconds: bigint;
  /** Corrected timestamp minus reference timestamp. Positive means a future frame. */
  skewMicroseconds: bigint;
  /** Elapsed time since capture on the rig clock, clamped to zero for future frames. */
  ageMicroseconds: bigint;
}>;

export type GPUCameraRigFrameSelection<Frame, Timestamp extends FrameTime = number> = Readonly<{
  cameraId: string;
}> &
  (
    | Readonly<{status: 'dropped'}>
    | (Readonly<{status: 'out-of-tolerance'; nearestFrameIndex: number}> & GPUCameraRigFrameTiming)
    | (Readonly<{status: 'fresh' | 'stale'; frame: GPUCameraRigFrame<Frame, Timestamp>}> &
        GPUCameraRigFrameTiming)
  );

export type GPUCameraRigFrameSet<
  Frame,
  Timestamp extends FrameTime = number,
  ReferenceTimestamp extends FrameTime = number
> = Readonly<{
  referenceTimestampMicroseconds: ReferenceTimestamp;
  cameras: readonly GPUCameraRigFrameSelection<Frame, Timestamp>[];
}>;

export type GPUCameraRigFrameAvailabilityOptions = Readonly<{
  /** Allow a repeated capture for consumers that explicitly reuse stale frames. Defaults to false. */
  reuseStale?: boolean;
}>;

/**
 * Aligns host media metadata in the caller's shared rig timeline. Frame contents are borrowed.
 * Intrinsics, distortion, extrinsics, nominal rates and offsets are snapshotted at construction.
 * Alignment consumes only integer microsecond timestamps and the offsets. It does not undistort,
 * convert time origins, infer a hardware dropout from cadence, or borrow a frame from outside
 * the supplied windows. Source and reference times are safe integer numbers or bigint
 * microseconds. A usable frame must fit the signed 64-bit source stamp. Frame indices are
 * safe nonnegative integer numbers.
 */
export class CameraRigFrameSynchronizer {
  readonly id: string;
  readonly cameras: readonly GPUCameraRigCamera[];
  readonly toleranceMicroseconds: number;
  private readonly offsets: readonly bigint[];
  private readonly tolerance: bigint;

  constructor(inputProps: CameraRigFrameSynchronizerProps) {
    const props = captureConstructionFields(inputProps, ['id', 'cameras', 'toleranceMicroseconds']);
    const {id = CAMERA_RIG_FRAMES_ID, toleranceMicroseconds} = props;
    this.id = id;
    this.cameras = captureCameraRigCameras(id, props.cameras);
    validateCameraRigDuration(id, 'toleranceMicroseconds', toleranceMicroseconds);
    this.toleranceMicroseconds = toleranceMicroseconds;
    this.offsets = this.cameras.map(camera => BigInt(camera.timestampOffsetMicroseconds));
    this.tolerance = BigInt(toleranceMicroseconds);
  }

  /** Intrinsics for pinhole-only geometry. Supply rectified pixels and calibration for this handoff. */
  getPinholeIntrinsics(cameraIndex: number): GPUCameraRigPinholeIntrinsics {
    const {id, cameras} = this;
    validateCapacity(id, 'cameraIndex', cameraIndex, 0, cameras.length - 1);
    const camera = cameras[cameraIndex];
    validateRequirement(
      id,
      camera.distortion.every(coefficient => coefficient === 0),
      `cameras[${cameraIndex}].distortion must be zero for pinhole geometry; supply rectified pixels and intrinsics`
    );
    return camera.intrinsics;
  }

  /**
   * Select the nearest supplied frame within the inclusive tolerance. Ties choose the earlier
   * timestamp, then the lowest frame index. A frame with the same stamp as the previous set's
   * selected frame is stale. Empty windows are dropped, and nonempty windows with no admissible
   * frame are out of tolerance. Omit the previous set when seeking or starting a new source.
   */
  synchronize<
    Frame,
    Timestamp extends FrameTime = number,
    ReferenceTimestamp extends FrameTime = number
  >(
    referenceTimestampMicroseconds: ReferenceTimestamp,
    windows: GPUCameraRigFrameWindows<Frame, Timestamp>,
    previousFrameSet?: GPUCameraRigFrameSet<Frame, FrameTime, FrameTime>
  ): GPUCameraRigFrameSet<Frame, Timestamp, ReferenceTimestamp> {
    validateRequirement(
      this.id,
      typeof referenceTimestampMicroseconds === 'bigint' ||
        Number.isSafeInteger(referenceTimestampMicroseconds),
      'referenceTimestampMicroseconds must be a safe integer number or bigint'
    );
    const reference = BigInt(referenceTimestampMicroseconds);
    const cameras = this.cameras.map(
      (camera, cameraIndex): GPUCameraRigFrameSelection<Frame, Timestamp> => {
        const cameraId = camera.id;
        const frames = windows.get(cameraId);
        if (!frames?.length) return Object.freeze({cameraId, status: 'dropped'});

        const offset = this.offsets[cameraIndex];
        const nearest = findNearestFrame(frames, reference - offset);
        const {frameIndex, timestampMicroseconds} = nearest;
        const rigTimestampMicroseconds = BigInt(timestampMicroseconds) + offset;
        const skewMicroseconds = rigTimestampMicroseconds - reference;
        const timing = {
          rigTimestampMicroseconds,
          skewMicroseconds,
          ageMicroseconds: skewMicroseconds < 0n ? -skewMicroseconds : 0n
        };
        if (skewMicroseconds < -this.tolerance || skewMicroseconds > this.tolerance) {
          return Object.freeze({
            cameraId,
            status: 'out-of-tolerance',
            nearestFrameIndex: frameIndex,
            ...timing
          });
        }

        packGPUFrameStamp({frameIndex, timestampMicroseconds}, this.id);
        const previous = previousFrameSet?.cameras[cameraIndex];
        const stale =
          previous?.cameraId === cameraId &&
          (previous.status === 'fresh' || previous.status === 'stale') &&
          previous.frame.frameIndex === frameIndex &&
          BigInt(previous.frame.timestampMicroseconds) === BigInt(timestampMicroseconds);
        const frame = Object.freeze({frameIndex, timestampMicroseconds, source: nearest.source});
        return Object.freeze({cameraId, status: stale ? 'stale' : 'fresh', frame, ...timing});
      }
    );
    return Object.freeze({referenceTimestampMicroseconds, cameras: Object.freeze(cameras)});
  }
}

/** Pack measurement availability. Repeated captures require an explicit stale-reuse opt-in. */
export function getGPUCameraRigFramesParameterValues(
  frameSet: GPUCameraRigFrameSet<unknown, FrameTime, FrameTime>,
  {reuseStale = false}: GPUCameraRigFrameAvailabilityOptions = {}
): Uint32Array {
  return Uint32Array.from(frameSet.cameras, camera =>
    camera.status === 'fresh' || (reuseStale && camera.status === 'stale')
      ? GPU_CAMERA_AVAILABILITY.available
      : GPU_CAMERA_AVAILABILITY.unavailable
  );
}

/**
 * Pack four uint32 words per camera: index low/high, then raw signed source timestamp low/high.
 * Both fresh and stale selections retain their capture identity. A missing selection has index
 * words 0xffffffff and timestamp words zero. The rig clock and reference tick stay in the host set.
 */
export function getGPUCameraRigFrameStampValues(
  frameSet: GPUCameraRigFrameSet<unknown, FrameTime, FrameTime>
): Uint32Array {
  const {wordCount, frameIndexLow, frameIndexHigh} = GPU_FRAME_STAMP_LAYOUT;
  const words = new Uint32Array(frameSet.cameras.length * wordCount);
  for (const [cameraIndex, camera] of frameSet.cameras.entries()) {
    const offset = cameraIndex * wordCount;
    if ('frame' in camera) {
      words.set(packGPUFrameStamp(camera.frame, 'getGPUCameraRigFrameStampValues'), offset);
    } else {
      words[offset + frameIndexLow] = MISSING_FRAME_INDEX_WORD;
      words[offset + frameIndexHigh] = MISSING_FRAME_INDEX_WORD;
    }
  }
  return words;
}

/**
 * Replay timestamped sources at the caller's reference ticks. Pass VideoFrameReplaySource.frames
 * or sorted frame entries per camera. Omit an entry for a missing capture. Each iteration starts
 * with no prior selection. For live sources pass bounded, sorted windows to synchronize instead.
 */
export function* replayCameraRigFrames<
  Frame,
  Timestamp extends FrameTime = number,
  ReferenceTimestamp extends FrameTime = number
>(
  synchronizer: CameraRigFrameSynchronizer,
  windows: GPUCameraRigFrameWindows<Frame, Timestamp>,
  referenceTimestampsMicroseconds: Iterable<ReferenceTimestamp>
): IterableIterator<GPUCameraRigFrameSet<Frame, Timestamp, ReferenceTimestamp>> {
  let previous: GPUCameraRigFrameSet<Frame, Timestamp, ReferenceTimestamp> | undefined;
  for (const reference of referenceTimestampsMicroseconds) {
    previous = synchronizer.synchronize(reference, windows, previous);
    yield previous;
  }
}

function findNearestFrame<Frame, Timestamp extends FrameTime>(
  frames: readonly GPUCameraRigFrame<Frame, Timestamp>[],
  reference: bigint
): GPUCameraRigFrame<Frame, Timestamp> {
  const afterIndex = findFirstFrameAtOrAfter(frames, reference);
  const after = frames[afterIndex];
  if (afterIndex === 0) return after;
  const beforeTime = BigInt(frames[afterIndex - 1].timestampMicroseconds);
  if (after && BigInt(after.timestampMicroseconds) - reference < reference - beforeTime)
    return after;
  // Lower-bound the earlier timestamp as well, so a duplicate run picks the lowest index.
  return frames[findFirstFrameAtOrAfter(frames, beforeTime)];
}

function findFirstFrameAtOrAfter(
  frames: readonly Pick<GPUCameraFrameStamp, 'timestampMicroseconds'>[],
  time: bigint
): number {
  let lower = 0;
  let upper = frames.length;
  while (lower < upper) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (BigInt(frames[middle].timestampMicroseconds) < time) lower = middle + 1;
    else upper = middle;
  }
  return lower;
}
