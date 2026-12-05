// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_FRAME_STAMP_LAYOUT,
  packGPUFrameStamp,
  type GPUCameraFrameStamp
} from '../../analysis-core/contracts/camera-geometry';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUModelTensorSize} from '../model-tensor/index';
import type {GPUVideoFrameCropTransform} from './video-frame-tensor-parameters';

export const VIDEO_FRAME_STAMP_WORD_COUNT = GPU_FRAME_STAMP_LAYOUT.wordCount;
export const VIDEO_FRAME_IDENTITY_WORD_COUNT = 20;

export type GPUVideoFrameStamp = GPUCameraFrameStamp;

export type GPUVideoFrameIdentity = GPUVideoFrameStamp &
  Readonly<{
    sourceSize: GPUModelTensorSize;
    tensorSize: GPUModelTensorSize;
    cropTransform: GPUVideoFrameCropTransform;
  }>;

type FrameTimestamp = GPUVideoFrameStamp['timestampMicroseconds'];

export type VideoFrameReplayInput<
  Frame,
  Timestamp extends FrameTimestamp = FrameTimestamp
> = Readonly<{source: Frame; timestampMicroseconds: Timestamp}>;

export type VideoFrameReplayEntry<
  Frame,
  Timestamp extends FrameTimestamp = FrameTimestamp
> = VideoFrameReplayInput<Frame, Timestamp> & Readonly<{frameIndex: number}>;

/**
 * Clock-free indexed replay of caller-provided synthetic or decoded frames. The sequence and
 * signed microsecond timestamps are snapshotted, preserving any bigint timestamps. Payloads
 * are borrowed. Every iteration starts at frame index zero.
 */
export class VideoFrameReplaySource<Frame, Timestamp extends FrameTimestamp = FrameTimestamp>
  implements Iterable<VideoFrameReplayEntry<Frame, Timestamp>>
{
  readonly frames: readonly VideoFrameReplayEntry<Frame, Timestamp>[];

  constructor(frames: readonly VideoFrameReplayInput<Frame, Timestamp>[]) {
    const id = 'video-frame-replay-source';
    validateRequirement(id, Array.isArray(frames), 'frames must be an array');
    let previousTimestamp: bigint | undefined;
    this.frames = Object.freeze(
      Array.from(frames, (entry: VideoFrameReplayInput<Frame, Timestamp>, frameIndex) => {
        validateRequirement(
          id,
          entry?.source != null,
          `frames[${frameIndex}].source must be present`
        );
        const {source, timestampMicroseconds} = entry;
        packGPUFrameStamp({frameIndex, timestampMicroseconds}, `${id} frames[${frameIndex}]`);
        const exactTimestamp = BigInt(timestampMicroseconds);
        validateRequirement(
          id,
          previousTimestamp === undefined || exactTimestamp >= previousTimestamp,
          `frames[${frameIndex}].timestampMicroseconds must be nondecreasing`
        );
        previousTimestamp = exactTimestamp;
        return Object.freeze({source, frameIndex, timestampMicroseconds});
      })
    );
  }

  getFrame(frameIndex: number): VideoFrameReplayEntry<Frame, Timestamp> | undefined {
    return this.frames[frameIndex];
  }

  [Symbol.iterator](): Iterator<VideoFrameReplayEntry<Frame, Timestamp>> {
    return this.frames[Symbol.iterator]();
  }
}

/** Four uint32 words: frame index low/high, then signed timestamp low/high (two's complement). */
export function getGPUVideoFrameStampWords(stamp: GPUVideoFrameStamp): Uint32Array {
  return packGPUFrameStamp(stamp, 'getGPUVideoFrameStampWords');
}

export function captureVideoFrameStamp(id: string, stamp: GPUVideoFrameStamp): GPUVideoFrameStamp {
  const {frameIndex, timestampMicroseconds} = stamp;
  const captured = {frameIndex, timestampMicroseconds};
  packGPUFrameStamp(captured, id);
  return captured;
}
