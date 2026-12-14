// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraphSubmissionPacer} from '@luma.gl/graph/api/diagnostics';
import type {GPUCameraRigFrameSet} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';

export type DepthSource = Readonly<{
  frameIndex: number;
  timestampMicroseconds: number;
  rigTimestampMicroseconds: bigint;
}>;

/** Decide which accepted sources can advance the per-camera depth publication. */
export function depthUpdates<Frame>(
  selection: GPUCameraRigFrameSet<Frame>,
  accepted: Uint32Array,
  published: readonly (DepthSource | undefined)[]
): (DepthSource | undefined)[] {
  return selection.cameras.map((entry, index) => {
    if (!accepted[index] || (entry.status !== 'fresh' && entry.status !== 'stale'))
      return undefined;
    const previous = published[index];
    if (previous && entry.rigTimestampMicroseconds <= previous.rigTimestampMicroseconds)
      return undefined;
    return {
      frameIndex: entry.frame.frameIndex,
      timestampMicroseconds: entry.frame.timestampMicroseconds,
      rigTimestampMicroseconds: entry.rigTimestampMicroseconds
    };
  });
}

export function depthAgeFrames(source: DepthSource, latestSourceFrame: number | undefined): number {
  return Math.max(0, (latestSourceFrame ?? source.frameIndex) - source.frameIndex);
}

/** The example requests depth explicitly because periodic scheduler rates are adaptive. */
export function liveDepthDue(
  nowMilliseconds: number,
  lastDepthMilliseconds: number | undefined
): boolean {
  return lastDepthMilliseconds === undefined || nowMilliseconds - lastDepthMilliseconds >= 1000;
}

/** Covers both the analysis commands and the display queued by this frame. */
export class LiveFramePacing {
  private readonly pacer = new GPUCommandGraphSubmissionPacer({
    dutyCycle: 1,
    minimumCooldownMilliseconds: 0,
    maximumCooldownMilliseconds: 0
  });

  constructor(private readonly device: Pick<Device, 'createFence'>) {}

  submit<Frame>(enqueue: () => Frame): Promise<Frame> | undefined {
    if (!this.pacer.isReady()) return undefined;
    const frame = enqueue();
    const fence = this.device.createFence();
    return this.pacer
      .trackSubmission(fence.signaled.finally(() => fence.destroy()))
      .then(() => frame);
  }
}
