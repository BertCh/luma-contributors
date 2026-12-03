// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type GridShape = readonly [number, number] | readonly [number, number, number];
type GridPoint = readonly [number, number, number];
export type GridRay = readonly [start: GridPoint, end: GridPoint];

const MISSING = 0xffffffff;
const TICKS_PER_CELL = 256;

export function computeEmptySpaceSkipOracle(
  shape: GridShape,
  occupied: ArrayLike<number>
): {directionalDistances: number[]; chebyshevDistance: number[]} {
  const [width, height, depth = 1] = shape;
  const strides = [1, width, width * height];
  const coordinates = Array.from({length: width * height * depth}, (_, index) => [
    index % width,
    Math.floor(index / width) % height,
    Math.floor(index / (width * height))
  ]);
  const seeds = coordinates.filter((_, index) => occupied[index] !== 0);
  const directionalDistances: number[] = [];
  const chebyshevDistance: number[] = [];
  for (const [index, cell] of coordinates.entries()) {
    for (const [axis, size] of shape.entries()) {
      for (const sign of [-1, 1]) {
        let distance = 0;
        let coordinate = cell[axis];
        let neighbor = index;
        while (coordinate >= 0 && coordinate < size && occupied[neighbor] === 0) {
          coordinate += sign;
          neighbor += sign * strides[axis];
          distance++;
        }
        directionalDistances.push(coordinate < 0 || coordinate >= size ? MISSING : distance);
      }
    }
    let nearest = MISSING;
    for (const seed of seeds) {
      const displacement = seed.map((coordinate, axis) => Math.abs(coordinate - cell[axis]));
      nearest = Math.min(nearest, Math.max(...displacement));
    }
    chebyshevDistance.push(nearest);
  }
  return {directionalDistances, chebyshevDistance};
}

/**
 * Plain DDA oracle by sorting all grid-face events, independent of the GPU's slab and
 * next-face walks. For the supported signed tick range all products are exact JS integers.
 */
export function tracePlainGridDDA(
  shape: GridShape,
  occupied: ArrayLike<number>,
  [start, end]: GridRay
): {cellIndex: number; iterationCount: number; complete: number} {
  const dimensions = [shape[0], shape[1], shape[2] ?? 1];
  const delta = end.map((coordinate, axis) => coordinate - start[axis]);
  type Fraction = readonly [number, number];
  const compare = (
    [leftNumerator, leftDenominator]: Fraction,
    [rightNumerator, rightDenominator]: Fraction
  ) => leftNumerator * rightDenominator - rightNumerator * leftDenominator;
  const times: Fraction[] = [[0, 1]];
  for (const [axis, size] of dimensions.entries()) {
    const speed = Math.abs(delta[axis]);
    if (speed === 0) continue;
    for (let face = 0; face <= size; face++) {
      const numerator = (face * TICKS_PER_CELL - start[axis]) * Math.sign(delta[axis]);
      if (numerator >= 0 && numerator < speed) times.push([numerator, speed]);
    }
  }
  times.sort(compare);
  let previous: Fraction | undefined;
  let iterationCount = 0;
  for (const time of times) {
    if (previous && compare(previous, time) === 0) continue;
    previous = time;
    const [numerator, denominator] = time;
    const scaledCellSize = denominator * TICKS_PER_CELL;
    const cell = start.map((coordinate, axis) => {
      const scaledCoordinate = coordinate * denominator + delta[axis] * numerator;
      const afterFace = delta[axis] < 0 && scaledCoordinate % scaledCellSize === 0;
      return Math.floor(scaledCoordinate / scaledCellSize) - Number(afterFace);
    });
    if (cell.some((coordinate, axis) => coordinate < 0 || coordinate >= dimensions[axis])) continue;
    iterationCount++;
    const cellIndex = cell[0] + dimensions[0] * (cell[1] + dimensions[1] * cell[2]);
    if (occupied[cellIndex] !== 0) return {cellIndex, iterationCount, complete: 1};
  }
  return {cellIndex: MISSING, iterationCount, complete: 1};
}

export function packVolumeOccupancy(occupied: Uint32Array): Uint32Array {
  const words = new Uint32Array(Math.ceil(occupied.length / 32));
  for (const [index, value] of occupied.entries()) {
    if (value !== 0) words[Math.floor(index / 32)] |= 1 << (index % 32);
  }
  return words;
}
