// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const BASIN_WIDTH = 7;
export const BASIN_HEIGHT = 5;
export const BASIN_NO_DATA = -99;
export const BASIN_SCALE = 0.5;
export const BASIN_OFFSET = 2;
export const BASIN_STAGE = 3.5;

// An original DEM. The height-9 levee and low explicit barrier separate the right-hand pocket.
// The left corridor is interrupted by the validity mask; eight-connectivity can cross its corner.
export const BASIN_ELEVATION = new Float32Array([
  1,
  1,
  9,
  0,
  9,
  9,
  9,
  1,
  1,
  9,
  9,
  9,
  9,
  0,
  9,
  1,
  1,
  1,
  9,
  9,
  1,
  9,
  9,
  9,
  BASIN_NO_DATA,
  NaN,
  9,
  3,
  9,
  0,
  0,
  9,
  9,
  9,
  1
]);

function makeMask(setRows: readonly number[], initial = 0): Uint32Array {
  const result = new Uint32Array(BASIN_WIDTH * BASIN_HEIGHT).fill(initial);
  for (const row of setRows) result[row] = initial === 0 ? 1 : 0;
  return result;
}

export const BASIN_VALIDITY = makeMask([8], 1);
export const BASIN_BARRIERS = makeMask([16]);
export const BASIN_SOURCES = makeMask([1, 13, 16, 20, 27]);

export type InundationOracleResult = {
  wetExtent: number[];
  depth: number[];
  validity: number[];
};

/** Independent seeded queue flood fill. It never computes a component label or root. */
export function floodBasinOnCPU(
  stage: number,
  connectivity: 4 | 8,
  sources = BASIN_SOURCES
): InundationOracleResult {
  const heights = Array.from(BASIN_ELEVATION, raw => raw * BASIN_SCALE + BASIN_OFFSET);
  const wetExtent = heights.map(() => 0);
  const validity = heights.map((height, index) =>
    Number(
      Number.isFinite(stage) &&
        Number.isFinite(height) &&
        BASIN_VALIDITY[index] !== 0 &&
        BASIN_ELEVATION[index] !== BASIN_NO_DATA
    )
  );
  const eligible = (index: number) =>
    validity[index] !== 0 && BASIN_BARRIERS[index] === 0 && heights[index] < stage;
  const queue: number[] = [];
  for (const [index, source] of sources.entries()) {
    if (source !== 0 && eligible(index)) {
      wetExtent[index] = 1;
      queue.push(index);
    }
  }
  for (let head = 0; head < queue.length; head++) {
    const cell = queue[head];
    const column = cell % BASIN_WIDTH;
    const row = Math.floor(cell / BASIN_WIDTH);
    for (
      let nextRow = Math.max(0, row - 1);
      nextRow <= Math.min(BASIN_HEIGHT - 1, row + 1);
      nextRow++
    ) {
      for (
        let nextColumn = Math.max(0, column - 1);
        nextColumn <= Math.min(BASIN_WIDTH - 1, column + 1);
        nextColumn++
      ) {
        if (connectivity === 4 && Math.abs(nextRow - row) + Math.abs(nextColumn - column) !== 1)
          continue;
        const neighbor = nextRow * BASIN_WIDTH + nextColumn;
        if (wetExtent[neighbor] === 0 && eligible(neighbor)) {
          wetExtent[neighbor] = 1;
          queue.push(neighbor);
        }
      }
    }
  }
  const depth = heights.map((height, index) => {
    if (validity[index] === 0) return NaN;
    return wetExtent[index] === 0 ? 0 : Math.fround(stage - height);
  });
  return {wetExtent, depth, validity};
}

export const HAND_ELEVATION = new Float32Array([115, 113, 110, 30, 33, 89, NaN, 35]);
export const HAND_DIRECTIONS = new Uint32Array([1, 1, 0, 0, 16, 0, 0xffffffff, 0]);
export const HAND_STREAMS = new Uint32Array([0, 0, 1, 1, 0, 0, 0, 0]);

// Cells 0 and 1 drain east to the 110 stream. Cell 4 drains west to the 30 stream.
// Cells 5 and 7 are known outlets without a stream, and cell 6 is missing elevation.
export const HAND_PROFILE = [5, 3, 0, 0, 3, NaN, NaN, NaN];

export const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;

/** Applies stage to a hand-calculated HAND profile, with no shared GPU routing logic. */
export function screenHANDProfileOnCPU(
  heights: readonly number[],
  stage: number,
  barriers?: Uint32Array
): InundationOracleResult {
  const observed = heights.map(
    height => Number.isFinite(stage) && stage >= 0 && Number.isFinite(height)
  );
  const wetExtent = heights.map((height, index) =>
    Number(observed[index] && !barriers?.[index] && height < stage)
  );
  const depth = heights.map((height, index) => {
    if (!observed[index]) return NaN;
    if (wetExtent[index] === 0) return 0;
    // Subtract the larger magnitude from the limit first, retaining even a tiny
    // excess when one operand is already at the finite float32 limit.
    const overflow =
      height < 0 && Math.min(stage, -height) > MAXIMUM_FLOAT32 - Math.max(stage, -height);
    return overflow ? NaN : Math.fround(stage - height);
  });
  return {
    depth,
    wetExtent,
    validity: depth.map(value => Number(Number.isFinite(value)))
  };
}
