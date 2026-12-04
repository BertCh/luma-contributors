// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeFireSpread, type FireSpreadOracleInput} from './fire-spread-oracle';

// Standard raster order starts at east, with the eight longer moves ordered after D8.
const STENCIL = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1],
  [2, 1],
  [1, 2],
  [-1, 2],
  [-2, 1],
  [-2, -1],
  [-1, -2],
  [1, -2],
  [2, -1]
];

/** Small float64 dense oracle with independently clipped segment costs and a round budget. */
export function computeFireFrontierRounds(input: FireSpreadOracleInput, maximumIterations: number) {
  const {width, height, ignitionMask} = input;
  const {incoming, times: settled} = computeFireSpread(input);
  let times = Float64Array.from(settled, (time, cell) =>
    time === 0 && ignitionMask[cell] !== 0 ? 0 : Infinity
  );
  let directions = new Float64Array(2 * width * height);
  const stencilOrder = (origin: number, destination: number) => {
    const column = (destination % width) - (origin % width);
    const row = Math.floor(destination / width) - Math.floor(origin / width);
    return STENCIL.findIndex(([columnStep, rowStep]) => column === columnStep && row === rowStep);
  };
  for (const edges of incoming) {
    edges.sort(
      (first, second) =>
        stencilOrder(first.origin, first.destination) -
        stencilOrder(second.origin, second.destination)
    );
  }
  let previousTimes = times;
  let iterationCount = 0;
  let converged = 0;
  for (let round = 1; round <= maximumIterations; round++) {
    previousTimes = times;
    const nextTimes = times.slice();
    const nextDirections = directions.slice();
    let changed = false;
    for (const [cell, edges] of incoming.entries()) {
      for (const edge of edges) {
        const proposed = times[edge.origin] + edge.time;
        if (proposed < nextTimes[cell]) {
          nextTimes[cell] = proposed;
          nextDirections.set(edge.direction, cell * 2);
          changed = true;
        }
      }
    }
    times = nextTimes;
    directions = nextDirections;
    iterationCount = round;
    if (!changed) {
      converged = 1;
      break;
    }
  }
  return {times, directions, iterationCount, converged, incoming, previousTimes};
}

/** Failed worlds are absent from the denominator. Unreached cells in a complete world are misses. */
export function foldFireDeadlineOnCPU(
  worlds: readonly {times: ArrayLike<number>; converged: number}[],
  cellCount: number,
  deadline: number
) {
  const complete =
    Number.isFinite(deadline) && deadline >= 0 ? worlds.filter(world => world.converged !== 0) : [];
  return {
    validCount: Array<number>(cellCount).fill(complete.length),
    probability: Array.from(
      {length: cellCount},
      (_, cell) => complete.filter(world => world.times[cell] <= deadline).length / complete.length
    )
  };
}
