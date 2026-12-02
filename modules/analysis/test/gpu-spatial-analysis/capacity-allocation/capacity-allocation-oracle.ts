// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type PlanarPoint = readonly [number, number];

export type AllocationFixture = {
  demandPositions: readonly PlanarPoint[];
  demandMass: readonly number[];
  facilityPositions: readonly PlanarPoint[];
  capacities: readonly number[];
  stepSize: number;
  relativeTolerance: number;
  maximumIterations: number;
};

/** The exact integer represented by a finite binary64 value in units of 2^-1074. */
function getDyadicInteger(value: number, view: DataView): bigint {
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  const exponent = (bits >> 52n) & 0x7ffn;
  const fraction = bits & 0xfffffffffffffn;
  const magnitude = exponent === 0n ? fraction : (fraction | (1n << 52n)) << (exponent - 1n);
  return bits >> 63n ? -magnitude : magnitude;
}

/** Direct exact squared-distance evaluation, independent of the shader's filtered predicate. */
export function evaluatePowerDiagram(
  fixture: AllocationFixture,
  weights: readonly number[]
): {facilityIds: number[]; achievedMass: number[]} {
  const view = new DataView(new ArrayBuffer(8));
  const sites = fixture.facilityPositions.map(([east, north], facility) => {
    const weight = weights[facility];
    if (!Number.isFinite(weight)) return undefined;
    return {
      east: getDyadicInteger(east, view),
      north: getDyadicInteger(north, view),
      // Shift the weight to the squared-distance unit, 2^-2148.
      weight: getDyadicInteger(weight, view) << 1074n
    };
  });
  const facilityIds = fixture.demandPositions.map(([east, north]) => {
    const exactEast = getDyadicInteger(east, view);
    const exactNorth = getDyadicInteger(north, view);
    let nearest = -1;
    let lowestCost = 0n;
    for (const [facility, site] of sites.entries()) {
      if (!site) continue;
      const cost = (exactEast - site.east) ** 2n + (exactNorth - site.north) ** 2n - site.weight;
      if (nearest < 0 || cost < lowestCost) {
        nearest = facility;
        lowestCost = cost;
      }
    }
    return nearest;
  });
  const achievedMass = weights.map((_, facility) =>
    fixture.demandMass.reduce(
      (sum, mass, point) => (facilityIds[point] === facility ? sum + mass : sum),
      0
    )
  );
  return {facilityIds, achievedMass};
}

/** Float64 dual updates for valid fixtures, with an unanchored dual gauged at exit. */
export function solveCapacityAllocationOnCPU(fixture: AllocationFixture) {
  const {capacities, maximumIterations, relativeTolerance, stepSize} = fixture;
  const totalCapacity = capacities.reduce((total, capacity) => total + capacity, 0);
  const anchor = capacities.findIndex(capacity => capacity > 0);
  let weights = capacities.map(capacity => (capacity > 0 ? 0 : -Infinity));
  for (let iterationCount = 0; ; iterationCount++) {
    const result = evaluatePowerDiagram(fixture, weights);
    const residuals = capacities.map(
      (capacity, facility) => capacity - result.achievedMass[facility]
    );
    const maximumRelativeCapacityError = Math.max(
      ...residuals.map((residual, facility) =>
        capacities[facility] > 0 ? Math.abs(residual) / capacities[facility] : 0
      )
    );
    const converged = maximumRelativeCapacityError <= relativeTolerance;
    if (converged || iterationCount === maximumIterations) {
      return {
        ...result,
        weights: weights.map(weight => weight - weights[anchor]),
        iterationCount,
        converged: Number(converged),
        iterationLimitReached: Number(!converged),
        maximumRelativeCapacityError
      };
    }
    const scale = stepSize / (totalCapacity * Math.sqrt(iterationCount + 1));
    weights = weights.map((weight, facility) => weight + scale * residuals[facility]);
  }
}

export const QUANTILE_FIXTURE: AllocationFixture = {
  demandPositions: Array.from({length: 8}, (_, east) => [east, 0]),
  demandMass: Array(8).fill(1),
  facilityPositions: [
    [0, 0],
    [7, 0]
  ],
  capacities: [2, 6],
  stepSize: 64,
  relativeTolerance: 0,
  maximumIterations: 1
};

export const WEIGHTED_FIXTURE: AllocationFixture = {
  demandPositions: Array.from({length: 9}, (_, east) => [east, 0]),
  demandMass: [1, 1, 2, 1, 1, 1, 1, 4, 4],
  facilityPositions: [
    [0, 0],
    [4, 0],
    [8, 0]
  ],
  capacities: [2, 6, 8],
  stepSize: 20,
  relativeTolerance: 0,
  maximumIterations: 1
};

export const SYMMETRIC_FIXTURE: AllocationFixture = {
  demandPositions: Array.from({length: 16}, (_, point) => [
    (point % 4) - 1.5,
    Math.floor(point / 4) - 1.5
  ]),
  demandMass: Array(16).fill(1),
  facilityPositions: [
    [-1, 0],
    [1, 0]
  ],
  capacities: [8, 8],
  stepSize: 4,
  relativeTolerance: 0,
  maximumIterations: 4
};

export const INDIVISIBLE_FIXTURE: AllocationFixture = {
  demandPositions: [[0, 0]],
  demandMass: [3],
  facilityPositions: [
    [0, 0],
    [2, 0]
  ],
  capacities: [1, 2],
  stepSize: 4,
  relativeTolerance: 0.01,
  maximumIterations: 1
};

export const OUTLYING_PERPENDICULAR_FIXTURE: AllocationFixture = {
  demandPositions: [
    [2 ** 28, 0],
    [2 ** 28, 1]
  ],
  demandMass: [1, 1],
  facilityPositions: [
    [0, 0],
    [0, 1]
  ],
  capacities: [1, 1],
  stepSize: 1,
  relativeTolerance: 0,
  maximumIterations: 0
};

const CANCELLING_SITE_SEPARATION = 2 ** 30;

export const CANCELLING_POWER_COST_FIXTURE: AllocationFixture = {
  demandPositions: [
    [-1 / CANCELLING_SITE_SEPARATION, 0],
    [1 / CANCELLING_SITE_SEPARATION, 0]
  ],
  demandMass: [1, 1],
  facilityPositions: [
    [0, 0],
    [CANCELLING_SITE_SEPARATION, 0]
  ],
  capacities: [1, 1],
  stepSize: CANCELLING_SITE_SEPARATION ** 2,
  relativeTolerance: 0,
  maximumIterations: 1
};
