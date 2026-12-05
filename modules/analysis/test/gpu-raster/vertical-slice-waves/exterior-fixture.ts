// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import type {CPUVerticalSliceModel} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  WATER_DENSITY,
  type VerticalSliceProps
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
export function splineWeight(offset: number) {
  const distance = Math.abs(offset);
  return distance < 0.5 ? 0.75 - distance ** 2 : 0.5 * Math.max(0, 1.5 - distance) ** 2;
}

export function rasterizeWater(
  model: Pick<CPUVerticalSliceModel, 'particles'>,
  cellSize: number,
  firstX: number,
  firstZ: number,
  columns: number,
  rows: number
) {
  const spacing = cellSize / 4;
  const fill = new Float64Array(rows * columns);
  const {count, data} = model.particles;
  const weights = new Float64Array(13);
  for (let particle = 0; particle < count; particle++) {
    const start = particle * PARTICLE.stride;
    const x = data[start + PARTICLE.x];
    const z = data[start + PARTICLE.z];
    const centre = (x - firstX) / spacing;
    const level = (z - firstZ) / spacing;
    if (centre < -6 || centre >= columns + 6 || level < -6 || level >= rows + 6) continue;
    const left = Math.max(0, Math.ceil(centre - 6));
    const right = Math.min(columns - 1, Math.floor(centre + 6));
    for (let column = left; column <= right; column++)
      weights[column - left] = splineWeight((column - centre) / 4);
    const volume =
      (data[start + PARTICLE.mass] * Math.min(1, data[start + PARTICLE.volumeRatio])) /
      (WATER_DENSITY * cellSize ** 2);
    for (
      let row = Math.max(0, Math.ceil(level - 6));
      row <= Math.min(rows - 1, Math.floor(level + 6));
      row++
    ) {
      const rowVolume = volume * splineWeight((row - level) / 4);
      for (let column = left; column <= right; column++)
        fill[row * columns + column] += rowVolume * weights[column - left];
    }
  }
  return fill;
}

// Independent exterior-face gauge: volume-weighted B-spline reconstruction on
// a quarter-cell lattice. Follow the right edge of water at 50% occupancy up
// from the still-water line. Measure positive overhang across a fixed 5 cm of rise in the benchmark flume.
export function measureExterior(
  model: Pick<CPUVerticalSliceModel, 'particles'>,
  props: VerticalSliceProps,
  crestX: number
) {
  const cellSize = props.cellSize;
  const spacing = cellSize / 4;
  const firstX = Math.floor((crestX - 1) / spacing) * spacing;
  const columns = Math.ceil(2.5 / spacing) + 1;
  const firstZ = props.waterLevel + 0.05;
  const rows = Math.ceil(0.85 / spacing) + 1;
  const fill = rasterizeWater(model, cellSize, firstX, firstZ, columns, rows);
  // Follow the connected water body rooted under the crest. At a given
  // height its two sides can be joined through water in another row.
  const visited = new Uint8Array(fill.length);
  const queue = new Uint32Array(fill.length);
  const crestColumn = Math.round((crestX - firstX) / spacing);
  let root = crestColumn;
  for (let column = 0; column < columns; column++) {
    if (
      fill[column] >= 0.5 &&
      (fill[root] < 0.5 || Math.abs(column - crestColumn) < Math.abs(root - crestColumn))
    )
      root = column;
  }
  if (fill[root] < 0.5) return {peakReach: 0, frontX: NaN, height: 0, crestX: NaN};
  visited[root] = 1;
  queue[0] = root;
  let countWet = 1;
  const rightEdge = new Int32Array(rows).fill(-1);
  const visit = (node: number) => {
    if (!visited[node] && fill[node] >= 0.5) {
      visited[node] = 1;
      queue[countWet++] = node;
    }
  };
  for (let index = 0; index < countWet; index++) {
    const node = queue[index];
    const column = node % columns;
    const row = Math.floor(node / columns);
    rightEdge[row] = Math.max(rightEdge[row], column);
    if (column > 0) visit(node - 1);
    if (column + 1 < columns) visit(node + 1);
    if (row > 0) visit(node - columns);
    if (row + 1 < rows) visit(node + columns);
  }
  // At least 5 cm of rise between the two locations witnessing a
  // reversal. Keep the earliest admissible minimum, including intervening rows.
  const riseRows = Math.ceil(0.05 / spacing);
  const positions = new Float64Array(rows).fill(NaN);
  let minimumX = Infinity;
  let peakReach = 0;
  let frontX = NaN;
  let highestRow = 0;
  for (let row = 0; row < rows; row++) {
    const right = rightEdge[row];
    if (right < 0) break;
    highestRow = row;
    if (right === columns - 1) continue;
    const level = fill[row * columns + right];
    const next = fill[row * columns + right + 1];
    const x = firstX + (right + (level - 0.5) / (level - next)) * spacing;
    positions[row] = x;
    if (row >= riseRows && Number.isFinite(positions[row - riseRows]))
      minimumX = Math.min(minimumX, positions[row - riseRows]);
    if (x - minimumX > peakReach) {
      peakReach = x - minimumX;
      frontX = x;
    }
  }
  // Interpolate the upper half-occupancy crossing in the highest connected
  // row. Keep position and height on this same surface, even if a tag submerges.
  let crestColumnAtTop = 0;
  let highestFraction = -1;
  for (let column = 0; column < columns; column++) {
    const index = highestRow * columns + column;
    if (!visited[index]) continue;
    const upper = fill[index + columns] ?? 0;
    const fraction = (fill[index] - 0.5) / (fill[index] - upper);
    if (fraction > highestFraction) {
      highestFraction = fraction;
      crestColumnAtTop = column;
    }
  }
  return {
    peakReach,
    frontX,
    height: firstZ + (highestRow + highestFraction) * spacing - props.waterLevel,
    crestX: firstX + crestColumnAtTop * spacing
  };
}

// Compare the same minimum rise (5 cm) and persistence (three 95 Hz samples)
// at every spacing in the one-metre-depth qualification flume.
export function trackExteriorOnset() {
  let count = 0;
  let first:
    | {x: number; height: number; time: number; depth: number; crestX: number; crestDepth: number}
    | undefined;
  let previousX = NaN;
  return (face: ReturnType<typeof measureExterior>, time: number) => {
    if (face.peakReach <= 0 || Math.abs(face.frontX - previousX) > 0.15) count = 0;
    if (face.peakReach > 0) {
      if (count++ === 0)
        first = {
          x: face.frontX,
          height: face.height,
          time,
          depth: 1 - (face.frontX - 12) / 15,
          crestX: face.crestX,
          crestDepth: 1 - (face.crestX - 12) / 15
        };
      previousX = face.frontX;
    }
    return count >= 3 ? first : undefined;
  };
}
