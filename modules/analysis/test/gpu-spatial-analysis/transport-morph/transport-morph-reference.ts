// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number];
export type TransportPair = {sourceRow: number; targetRow: number; mass: number};
export type TransportAtom = TransportPair & {position: Point};

/** Independent monotone sweep: repeatedly exhaust at least one remaining atom. */
export function coupleQuantiles(
  sourceMass: readonly number[],
  targetMass: readonly number[]
): TransportPair[] {
  const pairs: TransportPair[] = [];
  let sourceRow = 0;
  let targetRow = 0;
  let sourceRemaining = sourceMass[0];
  let targetRemaining = targetMass[0];
  while (sourceRow < sourceMass.length && targetRow < targetMass.length) {
    const mass = Math.min(sourceRemaining, targetRemaining);
    if (mass > 0) pairs.push({sourceRow, targetRow, mass});
    sourceRemaining -= mass;
    targetRemaining -= mass;
    if (sourceRemaining === 0) sourceRemaining = sourceMass[++sourceRow];
    if (targetRemaining === 0) targetRemaining = targetMass[++targetRow];
  }
  return pairs;
}

/** Binary64 displacement and barycentric reference for a supplied sparse coupling. */
export function morphReference(
  source: readonly Point[],
  target: readonly Point[],
  pairs: readonly TransportPair[],
  time: number
) {
  const rowMass = source.map(() => 0);
  const columnMass = target.map(() => 0);
  const moments = source.map(() => [0, 0]);
  const atoms: TransportAtom[] = [];
  for (const pair of pairs) {
    const {sourceRow, targetRow, mass} = pair;
    const first = source[sourceRow];
    const second = target[targetRow];
    rowMass[sourceRow] += mass;
    columnMass[targetRow] += mass;
    moments[sourceRow][0] += mass * second[0];
    moments[sourceRow][1] += mass * second[1];
    atoms.push({
      ...pair,
      position: [first[0] + time * (second[0] - first[0]), first[1] + time * (second[1] - first[1])]
    });
  }
  const barycentric: Point[] = moments.map((moment, row) => [
    moment[0] / rowMass[row],
    moment[1] / rowMass[row]
  ]);
  const projected: Point[] = source.map((point, row) => [
    point[0] + time * (barycentric[row][0] - point[0]),
    point[1] + time * (barycentric[row][1] - point[1])
  ]);
  return {atoms, barycentric, projected, rowMass, columnMass};
}

/** Hat functions centered on grid pixels. Summed hat weights integrate each atom to its mass. */
export function rasterDensityReference(
  width: number,
  height: number,
  area: number,
  atoms: readonly TransportAtom[]
): number[] {
  return Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return atoms.reduce(
      (density, {position, mass}) =>
        density +
        (mass *
          Math.max(0, 1 - Math.abs(position[0] - column)) *
          Math.max(0, 1 - Math.abs(position[1] - row))) /
          area,
      0
    );
  });
}
