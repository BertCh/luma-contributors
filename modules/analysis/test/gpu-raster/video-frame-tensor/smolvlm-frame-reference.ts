// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Fixed fixture, 8×3. The 2048×768 aspect resize precedes a 2048×1024 split grid. */
export const SMOLVLM_TEST_SIZE = [8, 3] as const;
export const SMOLVLM_TEST_RGBA = Uint8Array.from({length: 8 * 3 * 4}, (_, component) => {
  const pixel = Math.floor(component / 4);
  const channel = component % 4;
  return channel === 3 ? [0, 128, 255][pixel % 3] : (pixel * 47 + channel * 67) % 256;
});

type ByteSample = (column: number, row: number, channel: number) => number;

/** Sparse CPU oracle. Independently evaluates the clipped convolution and each byte round. */
export function referenceSmolVLMFrameTile(
  pixels: Uint8Array,
  tileIndex: number,
  column: number,
  row: number,
  channel: number
): number {
  const source: ByteSample = (sourceColumn, sourceRow, sourceChannel) =>
    pixels[4 * (8 * sourceRow + sourceColumn) + sourceChannel];
  const aspectResize = resizeReference(source, [8, 3], [2048, 768]);
  const splitResize = resizeReference(aspectResize, [2048, 768], [2048, 1024]);
  const read =
    tileIndex === 8 ? resizeReference(splitResize, [2048, 1024], [512, 512]) : splitResize;
  const sourceColumn = tileIndex === 8 ? column : column + (tileIndex % 4) * 512;
  const sourceRow = tileIndex === 8 ? row : row + Math.floor(tileIndex / 4) * 512;
  const alpha = read(sourceColumn, sourceRow, 3) / 255;
  const value = Math.round(255 + alpha * (read(sourceColumn, sourceRow, channel) - 255));
  return (value - 127.5) / 127.5;
}

function resizeReference(
  read: ByteSample,
  [sourceWidth, sourceHeight]: readonly number[],
  [width, height]: readonly number[]
): ByteSample {
  if (sourceWidth === width && sourceHeight === height) return read;
  const premultiplied: ByteSample = (column, row, channel) =>
    channel === 3
      ? read(column, row, 3)
      : Math.round((read(column, row, channel) * read(column, row, 3)) / 255);
  const horizontal = memoize((column, row, channel) =>
    sampleAxis(sourceWidth, width, column, tap => premultiplied(tap, row, channel))
  );
  const vertical = memoize((column, row, channel) =>
    sampleAxis(sourceHeight, height, row, tap => horizontal(column, tap, channel))
  );
  return memoize((column, row, channel) => {
    const value = vertical(column, row, channel);
    if (channel === 3) return value;
    const alpha = vertical(column, row, 3);
    return alpha === 0 ? value : Math.min(255, Math.floor((255 * value) / alpha));
  });
}

function memoize(read: ByteSample): ByteSample {
  const values = new Map<number, number>();
  return (column, row, channel) => {
    const key = 4 * (row * 2048 + column) + channel;
    const cached = values.get(key);
    if (cached !== undefined) return cached;
    const value = read(column, row, channel);
    values.set(key, value);
    return value;
  };
}

function sampleAxis(
  sourceLength: number,
  length: number,
  coordinate: number,
  read: (tap: number) => number
): number {
  if (sourceLength === length) return read(coordinate);
  const spacing = sourceLength / length;
  const centre = spacing * (coordinate + 0.5) - 0.5;
  const dilation = Math.max(1, spacing);
  const first = Math.max(0, Math.ceil(centre - 3 * dilation));
  const last = Math.min(sourceLength - 1, Math.floor(centre + 3 * dilation));
  const weights = Array.from({length: last - first + 1}, (_, offset) => {
    const angle = (Math.PI * (first + offset - centre)) / dilation;
    if (angle === 0) return 1;
    if (Math.abs(angle) >= 3 * Math.PI) return 0;
    return (3 * Math.sin(angle) * Math.sin(angle / 3)) / (angle * angle);
  });
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const scale = 4194304;
  const sum = weights.reduce((accumulator, weight, index) => {
    const fixed = Math.round(Math.abs(weight / total) * scale) * Math.sign(weight);
    return accumulator + read(first + index) * fixed;
  }, 0);
  return Math.min(255, Math.max(0, Math.floor(sum / scale + 0.5)));
}
