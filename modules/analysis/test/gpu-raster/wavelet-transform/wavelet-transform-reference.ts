// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// A sequential parity-split reference. Number arithmetic represents the full numerator
// exactly on the small test grids, including values where a WGSL i32 sum would overflow.
function splitLine(line: readonly number[]): number[] {
  if (line.length === 1) return [...line];
  const even = line.filter((_, position) => position % 2 === 0);
  const odd = line.filter((_, position) => position % 2 === 1);
  const detail = odd.map(
    (value, index) => value - Math.floor((even[index] + (even[index + 1] ?? even[index])) / 2)
  );
  const approximation = even.map((value, index) => {
    const previous = detail[index - 1] ?? detail[0];
    const next = detail[index] ?? detail[detail.length - 1];
    return value + Math.floor((previous + next + 2) / 4);
  });
  return [...approximation, ...detail];
}

function mergeLine(line: readonly number[]): number[] {
  if (line.length === 1) return [...line];
  const split = Math.ceil(line.length / 2);
  const detail = line.slice(split);
  const even = line.slice(0, split).map((value, index) => {
    const previous = detail[index - 1] ?? detail[0];
    const next = detail[index] ?? detail[detail.length - 1];
    return value - Math.floor((previous + next + 2) / 4);
  });
  const odd = detail.map(
    (value, index) => value + Math.floor((even[index] + (even[index + 1] ?? even[index])) / 2)
  );
  return line.map((_, index) => {
    const parityIndex = Math.floor(index / 2);
    return index % 2 === 0 ? even[parityIndex] : odd[parityIndex];
  });
}

function transformRectangle(
  values: number[],
  stride: number,
  width: number,
  height: number,
  direction: 'forward' | 'inverse'
): void {
  const operate = direction === 'forward' ? splitLine : mergeLine;
  const transformColumns = () => {
    for (let column = 0; column < width; column++) {
      const line = Array.from({length: height}, (_, row) => values[row * stride + column]);
      operate(line).forEach((value, row) => {
        values[row * stride + column] = value;
      });
    }
  };
  const transformRows = () => {
    for (let row = 0; row < height; row++) {
      const start = row * stride;
      operate(values.slice(start, start + width)).forEach((value, column) => {
        values[start + column] = value;
      });
    }
  };
  if (direction === 'forward') {
    transformColumns();
    transformRows();
  } else {
    transformRows();
    transformColumns();
  }
}

export function decomposeRasterOnCPU(
  input: ArrayLike<number>,
  width: number,
  height: number,
  levelCount: number
): number[] {
  const values = Array.from(input);
  let levelWidth = width;
  let levelHeight = height;
  for (let level = 0; level < levelCount; level++) {
    transformRectangle(values, width, levelWidth, levelHeight, 'forward');
    levelWidth = Math.ceil(levelWidth / 2);
    levelHeight = Math.ceil(levelHeight / 2);
  }
  return values;
}

export function reconstructRasterOnCPU(
  atlas: ArrayLike<number>,
  width: number,
  height: number,
  levelCount: number,
  reconstructionLevel = 0
): number[] {
  const values = Array.from(atlas);
  for (let level = levelCount - 1; level >= reconstructionLevel; level--) {
    transformRectangle(
      values,
      width,
      Math.ceil(width / 2 ** level),
      Math.ceil(height / 2 ** level),
      'inverse'
    );
  }
  const outputWidth = Math.ceil(width / 2 ** reconstructionLevel);
  const outputHeight = Math.ceil(height / 2 ** reconstructionLevel);
  return Array.from({length: outputHeight}, (_, row) =>
    values.slice(row * width, row * width + outputWidth)
  ).flat();
}
