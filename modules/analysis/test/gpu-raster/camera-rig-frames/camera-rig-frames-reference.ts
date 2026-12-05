// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCameraRigCamera,
  GPUCameraRigFrameSelection,
  GPUCameraRigFrameSet,
  GPUCameraRigFrameWindows
} from '../../../src/raster-analysis/camera-rig-frames/index';

export function alignCameraRigOnCPU<Frame>(
  cameras: readonly Pick<GPUCameraRigCamera, 'id' | 'timestampOffsetMicroseconds'>[],
  referenceTimestampMicroseconds: number,
  toleranceMicroseconds: number,
  windows: GPUCameraRigFrameWindows<Frame>,
  previous?: GPUCameraRigFrameSet<Frame>
): GPUCameraRigFrameSet<Frame> {
  return {
    referenceTimestampMicroseconds,
    cameras: cameras.map(
      ({id: cameraId, timestampOffsetMicroseconds}): GPUCameraRigFrameSelection<Frame> => {
        // Exhaustive and insensitive to input order. The production search uses sorted windows.
        const ranked = (windows.get(cameraId) ?? [])
          .map(frame => {
            const rigTimestampMicroseconds =
              BigInt(frame.timestampMicroseconds) + BigInt(timestampOffsetMicroseconds);
            const skewMicroseconds =
              rigTimestampMicroseconds - BigInt(referenceTimestampMicroseconds);
            const ageMicroseconds = skewMicroseconds < 0n ? -skewMicroseconds : 0n;
            const distance = skewMicroseconds + 2n * ageMicroseconds;
            return {
              frame,
              timing: {rigTimestampMicroseconds, skewMicroseconds, ageMicroseconds},
              distance
            };
          })
          .sort((left, right) => {
            if (left.distance !== right.distance) return left.distance < right.distance ? -1 : 1;
            return (
              left.frame.timestampMicroseconds - right.frame.timestampMicroseconds ||
              left.frame.frameIndex - right.frame.frameIndex
            );
          });
        const best = ranked[0];
        if (!best) return {cameraId, status: 'dropped'};
        if (best.distance > BigInt(toleranceMicroseconds)) {
          return {
            cameraId,
            status: 'out-of-tolerance',
            nearestFrameIndex: best.frame.frameIndex,
            ...best.timing
          };
        }
        const previousCamera = previous?.cameras.find(camera => camera.cameraId === cameraId);
        const reused =
          previousCamera &&
          'frame' in previousCamera &&
          best.frame.frameIndex === previousCamera.frame.frameIndex &&
          best.frame.timestampMicroseconds === previousCamera.frame.timestampMicroseconds;
        return {cameraId, status: reused ? 'stale' : 'fresh', frame: best.frame, ...best.timing};
      }
    )
  };
}

export function makeRigCamera(id: string, timestampOffsetMicroseconds = 0) {
  return {
    id,
    intrinsics: [2, 3, 0.5, 0.5],
    distortion: {
      radial: [0.02, -0.01, 0] as [number, number, number],
      tangential: [0.001, 0] as [number, number]
    },
    cameraToRig: [0, -1, 0, 1.5, 1, 0, 0, -2, 0, 0, 1, 3],
    nominalRateHz: 30,
    timestampOffsetMicroseconds
  };
}

/** Half-pixel bilinear resampling into the fixtures' hand-specified content rectangles. */
export function prepareCameraRowsOnCPU(
  frameSet: GPUCameraRigFrameSet<Uint8Array>,
  width: number,
  layout: 'NCHW' | 'NHWC',
  mean: readonly number[],
  standardDeviation: readonly number[],
  fillValue: number,
  contentRanges: readonly (readonly [left: number, width: number])[],
  reuseStale: boolean
) {
  const tensor: number[] = [];
  const validity: number[] = [];
  const cameraValidity: number[] = [];
  for (const [cameraIndex, selection] of frameSet.cameras.entries()) {
    const pixels =
      selection.status === 'fresh' || (reuseStale && selection.status === 'stale')
        ? selection.frame.source
        : undefined;
    const cameraTensor = Array<number>(3 * width).fill(pixels ? fillValue : 0);
    const cameraPixelValidity = Array<number>(width).fill(0);
    if (pixels) {
      const sourceWidth = pixels.length / 4;
      const [contentLeft, contentWidth] = contentRanges[cameraIndex];
      for (let contentColumn = 0; contentColumn < contentWidth; contentColumn++) {
        const column = contentLeft + contentColumn;
        cameraPixelValidity[column] = 1;
        const center = Math.max(
          0,
          Math.min(sourceWidth - 1, ((contentColumn + 0.5) * sourceWidth) / contentWidth - 0.5)
        );
        const left = Math.floor(center);
        const right = Math.ceil(center);
        for (let channel = 0; channel < 3; channel++) {
          const leftValue = pixels[left * 4 + channel];
          const color =
            (leftValue + (center - left) * (pixels[right * 4 + channel] - leftValue)) / 255;
          cameraTensor[layout === 'NCHW' ? channel * width + column : 3 * column + channel] =
            (color - mean[channel]) / standardDeviation[channel];
        }
      }
    }
    tensor.push(...cameraTensor);
    validity.push(...cameraPixelValidity);
    cameraValidity.push(Number(Boolean(pixels)));
  }
  return {tensor, validity, cameraValidity, complete: Number(cameraValidity.every(Boolean))};
}
