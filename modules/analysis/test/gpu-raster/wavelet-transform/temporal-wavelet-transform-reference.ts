// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Reflects a one-step neighbor around either endpoint in the original time coordinates. */
function reflectFrame(frame: number, frameCount: number): number {
  if (frame < 0) return -frame;
  return frame < frameCount ? frame : 2 * (frameCount - 1) - frame;
}

/** Independent split/lift/merge oracle. Number sums are exact for these signed integer fixtures. */
export function liftTemporalWaveletOnCPU(
  values: ArrayLike<number>,
  frameCount: number,
  direction: 'forward' | 'inverse'
): number[] {
  const result = Array.from(values);
  if (frameCount === 1) return result;

  const frameStride = values.length / frameCount;
  const lowFrameCount = Math.ceil(frameCount / 2);
  const coefficientFrame = (frame: number) =>
    Math.floor(frame / 2) + (frame % 2 === 0 ? 0 : lowFrameCount);

  for (let cell = 0; cell < frameStride; cell++) {
    const line = Array.from({length: frameCount}, (_, frame) => {
      const inputFrame = direction === 'forward' ? frame : coefficientFrame(frame);
      return values[inputFrame * frameStride + cell];
    });
    const neighborSum = (frame: number) =>
      line[reflectFrame(frame - 1, frameCount)] + line[reflectFrame(frame + 1, frameCount)];

    if (direction === 'forward') {
      for (let frame = 1; frame < frameCount; frame += 2) {
        line[frame] -= Math.floor(neighborSum(frame) / 2);
      }
      for (let frame = 0; frame < frameCount; frame += 2) {
        line[frame] += Math.floor((neighborSum(frame) + 2) / 4);
      }
    } else {
      for (let frame = 0; frame < frameCount; frame += 2) {
        line[frame] -= Math.floor((neighborSum(frame) + 2) / 4);
      }
      for (let frame = 1; frame < frameCount; frame += 2) {
        line[frame] += Math.floor(neighborSum(frame) / 2);
      }
    }

    for (let frame = 0; frame < frameCount; frame++) {
      const outputFrame = direction === 'forward' ? coefficientFrame(frame) : frame;
      result[outputFrame * frameStride + cell] = line[frame];
    }
  }
  return result;
}

/** Independent prefix recursion using whole-sample reflection in original frame coordinates. */
export function liftMultilevelTemporalWaveletOnCPU(
  values: ArrayLike<number>,
  frameCount: number,
  levelCount: number,
  direction: 'forward' | 'inverse'
): number[] {
  if (levelCount === 1) return liftTemporalWaveletOnCPU(values, frameCount, direction);

  const lowFrameCount = Math.ceil(frameCount / 2);
  const prefixLength = (values.length / frameCount) * lowFrameCount;
  const words = Array.from(values);
  if (direction === 'forward') {
    const split = liftTemporalWaveletOnCPU(words, frameCount, direction);
    const prefix = liftMultilevelTemporalWaveletOnCPU(
      split.slice(0, prefixLength),
      lowFrameCount,
      levelCount - 1,
      direction
    );
    return [...prefix, ...split.slice(prefixLength)];
  }

  const prefix = liftMultilevelTemporalWaveletOnCPU(
    words.slice(0, prefixLength),
    lowFrameCount,
    levelCount - 1,
    direction
  );
  return liftTemporalWaveletOnCPU([...prefix, ...words.slice(prefixLength)], frameCount, direction);
}
