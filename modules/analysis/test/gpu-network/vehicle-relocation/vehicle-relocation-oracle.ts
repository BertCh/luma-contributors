// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_MOVE = 0xffffffff;

/** Original asymmetric four-customer instance. Depot diagonal is deliberately unusable. */
export const DIRECTED_FLEET_COSTS = [
  Infinity,
  4,
  3,
  6,
  5,
  3,
  0,
  1,
  9,
  9,
  4,
  3,
  0,
  8,
  7,
  5,
  8,
  9,
  0,
  1,
  7,
  8,
  8,
  2,
  0
];

export type FleetFixture = {
  costs: readonly number[];
  tours: readonly (readonly number[])[];
  demands: readonly number[];
  capacities: readonly number[];
};

export const DIRECTED_FLEET: FleetFixture = {
  costs: DIRECTED_FLEET_COSTS,
  tours: [[1, 2, 3], [4]],
  demands: [1, 1, 1, 1],
  capacities: [3, 2]
};

export const TIED_FLEET: FleetFixture = {
  costs: [Infinity, 3, 3, 3, 0, 1, 3, 1, 0],
  tours: [[1], [2]],
  demands: [1, 1],
  capacities: [2, 2]
};

export function getTourOffsets(tours: FleetFixture['tours']): number[] {
  const offsets = [0];
  for (const tour of tours) offsets.push(offsets[offsets.length - 1] + tour.length);
  return offsets;
}

export function getFleetLoads(tours: FleetFixture['tours'], demands: readonly number[]): number[] {
  return tours.map(tour => tour.reduce((load, customer) => load + demands[customer - 1], 0));
}

/** Binary64 oracle. Reconstructs each closed tour from scratch with the implicit depot. */
export function getFleetCost(fixture: FleetFixture, tours = fixture.tours): number {
  const stopCount = fixture.demands.length + 1;
  const loads = getFleetLoads(tours, fixture.demands);
  let total = 0;
  for (const [vehicle, tour] of tours.entries()) {
    if (loads[vehicle] > fixture.capacities[vehicle]) return Infinity;
    if (tour.length === 0) continue;
    const walk = [0, ...tour, 0];
    for (let position = 1; position < walk.length; position++) {
      const leg = Math.fround(fixture.costs[walk[position - 1] * stopCount + walk[position]]);
      if (!Number.isFinite(leg) || leg < 0) return Infinity;
      total += leg;
    }
  }
  return total;
}

/**
 * Binary64 exhaustive neighbor enumeration for well-formed fixtures with a feasible seed.
 * Whole-fleet subtraction can lose improvements smaller than the binary64 spacing of the totals.
 */
export function enumerateRelocations(fixture: FleetFixture) {
  const initialCost = getFleetCost(fixture);
  if (!Number.isFinite(initialCost)) {
    throw new Error('enumerateRelocations requires a feasible seed fleet');
  }
  const gapCount = fixture.demands.length + fixture.tours.length;
  const candidateDelta = new Array<number>(fixture.demands.length * gapCount).fill(Infinity);
  const candidateValidity = candidateDelta.map(() => 0);
  let selectedMove = MISSING_MOVE;
  let cost = initialCost;
  let tours = fixture.tours;
  let sourcePosition = 0;
  for (const [sourceVehicle, sourceTour] of fixture.tours.entries()) {
    for (const [localPosition, customer] of sourceTour.entries()) {
      let gapSlot = 0;
      for (const [destinationVehicle, destinationTour] of fixture.tours.entries()) {
        for (let localGap = 0; localGap <= destinationTour.length; localGap++, gapSlot++) {
          if (sourceVehicle === destinationVehicle) continue;
          const candidate = fixture.tours.map(tour => [...tour]);
          candidate[sourceVehicle].splice(localPosition, 1);
          candidate[destinationVehicle].splice(localGap, 0, customer);
          const total = getFleetCost(fixture, candidate);
          if (!Number.isFinite(total)) continue;
          const key = sourcePosition * gapCount + gapSlot;
          candidateValidity[key] = 1;
          candidateDelta[key] = total - initialCost;
          if (total < cost) {
            cost = total;
            selectedMove = key;
            tours = candidate;
          }
        }
      }
      sourcePosition++;
    }
  }
  return {selectedMove, cost, tours, candidateDelta, candidateValidity};
}

/** Exhausts all permutations and labelled partitions, including empty vehicles, for tiny fixtures. */
export function getExactFleetCost(fixture: FleetFixture): number {
  let best = Infinity;
  function partition(order: number[], offset: number, assignedTours: number[][]): void {
    if (assignedTours.length === fixture.capacities.length - 1) {
      best = Math.min(best, getFleetCost(fixture, [...assignedTours, order.slice(offset)]));
      return;
    }
    for (let end = offset; end <= order.length; end++) {
      partition(order, end, [...assignedTours, order.slice(offset, end)]);
    }
  }
  function permute(order: number[], remaining: number[]): void {
    if (remaining.length === 0) {
      partition(order, 0, []);
      return;
    }
    for (const [index, customer] of remaining.entries()) {
      permute(
        [...order, customer],
        remaining.filter((_, row) => row !== index)
      );
    }
  }
  permute(
    [],
    fixture.demands.map((_, row) => row + 1)
  );
  return best;
}

export function getWideFleet(): FleetFixture {
  const stopCount = 21;
  const costs = Array(stopCount * stopCount).fill(1);
  costs[18 * stopCount + 19] = 9;
  return {
    costs,
    tours: [Array.from({length: 19}, (_, row) => row + 1), [20]],
    demands: [...Array(18).fill(2), 1, 1],
    capacities: [37, 2]
  };
}
