// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Coordinates = readonly [number, number, number];

export type LatticeRay = {
  start: Coordinates;
  endpoint: Coordinates;
  hit?: boolean;
  mask?: number;
};

export const LATTICE_UNITS_PER_CELL = 4;
// The published format supports +/-32 log-odds units at 1024 steps per unit.
const MAXIMUM_PRIOR_UNITS = 32768;

type Fraction = readonly [numerator: number, positiveDenominator: number];

function compareFractions(first: Fraction, second: Fraction): number {
  return first[0] * second[1] - second[0] * first[1];
}

/**
 * Enumerate integer cells and clip the ray separately to each cell. The test lattice uses four
 * ticks per cell. Exact-denominator comparisons use small integer products throughout. The GPU
 * advances through a single sequence of planes and never visits the rest of the grid.
 */
function traversesCell(ray: LatticeRay, coordinates: Coordinates): boolean {
  let entry: Fraction = [0, 1];
  let exit: Fraction = [1, 1];
  for (const axis of [0, 1, 2] as const) {
    const minimum = coordinates[axis] * LATTICE_UNITS_PER_CELL;
    const maximum = minimum + LATTICE_UNITS_PER_CELL;
    const start = ray.start[axis];
    const direction = ray.endpoint[axis] - start;
    if (direction === 0) {
      if (start < minimum || start >= maximum) return false;
      continue;
    }
    const near: Fraction =
      direction > 0 ? [minimum - start, direction] : [start - maximum, -direction];
    const far: Fraction =
      direction > 0 ? [maximum - start, direction] : [start - minimum, -direction];
    if (compareFractions(near, entry) > 0) entry = near;
    if (compareFractions(far, exit) < 0) exit = far;
  }
  return compareFractions(entry, exit) < 0;
}

export type OccupancyFrame = {
  logOdds: number[];
  validity: number[];
  invalidCount: number;
};

export function fuseOccupancyOnLattice(
  dimensions: Coordinates,
  rays: readonly LatticeRay[],
  previous?: OccupancyFrame,
  settings = {freeUnits: 512, occupiedUnits: 1024, maximumUnits: 4096}
): OccupancyFrame {
  const [width, height, depth] = dimensions;
  const cellCount = width * height * depth;
  const logOdds = previous ? previous.logOdds.slice() : Array<number>(cellCount).fill(0);
  const validity = previous ? previous.validity.slice() : Array<number>(cellCount).fill(0);
  const usable = rays.filter(ray => ray.mask !== 0);
  const valid = usable.filter(
    ray =>
      ray.start.every(Number.isFinite) &&
      ray.endpoint.every(Number.isFinite) &&
      ray.start.some((coordinate, axis) => coordinate !== ray.endpoint[axis])
  );
  for (let index = 0; index < cellCount; index++) {
    const coordinates = [
      index % width,
      Math.floor(index / width) % height,
      Math.floor(index / (width * height))
    ] as const;
    let change = 0;
    let observed = false;
    for (const ray of valid) {
      const ownsHit =
        ray.hit !== false &&
        coordinates.every(
          (coordinate, axis) =>
            coordinate === Math.floor(ray.endpoint[axis] / LATTICE_UNITS_PER_CELL)
        );
      if (ownsHit) {
        change += settings.occupiedUnits;
        observed = true;
      } else if (traversesCell(ray, coordinates)) {
        change -= settings.freeUnits;
        observed = true;
      }
    }
    if (observed) {
      const prior = validity[index]
        ? Math.max(-MAXIMUM_PRIOR_UNITS, Math.min(MAXIMUM_PRIOR_UNITS, logOdds[index]))
        : 0;
      logOdds[index] = Math.max(
        -settings.maximumUnits,
        Math.min(settings.maximumUnits, prior + change)
      );
      validity[index] = 1;
    }
  }
  return {logOdds, validity, invalidCount: usable.length - valid.length};
}
