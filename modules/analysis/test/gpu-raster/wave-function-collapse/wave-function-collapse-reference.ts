// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getPhilox4x32, PHILOX_PURPOSES} from '../../../src/analysis-core/kernels/philox-random';

export type WaveFunctionCollapseReferenceOptions = {
  width: number;
  height: number;
  tileCount: number;
  east: ArrayLike<number>;
  south: ArrayLike<number>;
  initialDomains?: ArrayLike<number>;
  seed?: number;
  maximumIterations: number;
  maximumRestarts?: number;
};

type Arc = {
  cell: number;
  neighbor: number;
  rules: ArrayLike<number>;
  reversed: boolean;
};

const MISSING_TILE = 0xffffffff;

function getInitialDomains(options: WaveFunctionCollapseReferenceOptions): number[][] {
  return Array.from({length: options.width * options.height}, (_, cell) => {
    const mask = options.initialDomains?.[cell] ?? MISSING_TILE;
    return Array.from({length: options.tileCount}, (_, tile) => tile).filter(
      tile => ((mask >>> tile) & 1) === 1
    );
  });
}

function getArcs(options: WaveFunctionCollapseReferenceOptions): Arc[] {
  const {width, height, east, south} = options;
  const arcs: Arc[] = [];
  const connect = (cell: number, neighbor: number, rules: ArrayLike<number>) => {
    arcs.push({cell, neighbor, rules, reversed: false});
    arcs.push({cell: neighbor, neighbor: cell, rules, reversed: true});
  };
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      if (column !== width - 1) connect(cell, cell + 1, east);
      if (row !== height - 1) connect(cell, cell + width, south);
    }
  }
  return arcs;
}

function hasSupport(tile: number, neighbors: readonly number[], arc: Arc): boolean {
  return neighbors.some(neighbor => {
    const source = arc.reversed ? neighbor : tile;
    const destination = arc.reversed ? tile : neighbor;
    return ((arc.rules[source] >>> destination) & 1) === 1;
  });
}

function reviseSnapshot(domains: number[][], arcs: readonly Arc[]): number[][] {
  const revised = domains.slice();
  for (const arc of arcs) {
    revised[arc.cell] = revised[arc.cell].filter(tile =>
      hasSupport(tile, domains[arc.neighbor], arc)
    );
  }
  return revised;
}

/** AC-3 updates live arrays of tile IDs and requeues incoming arcs when a domain shrinks. */
export function resolveArcConsistency(options: WaveFunctionCollapseReferenceOptions): number[][] {
  const domains = getInitialDomains(options);
  const arcs = getArcs(options);
  const queue = [...arcs];
  for (let head = 0; head < queue.length; head++) {
    const arc = queue[head];
    const before = domains[arc.cell];
    const after = before.filter(tile => hasSupport(tile, domains[arc.neighbor], arc));
    if (after.length < before.length) {
      domains[arc.cell] = after;
      queue.push(...arcs.filter(candidate => candidate.neighbor === arc.cell));
    }
  }
  return domains;
}

export function runWaveFunctionCollapsePropagationReference(
  options: WaveFunctionCollapseReferenceOptions
) {
  const arcs = getArcs(options);
  let domains = getInitialDomains(options);
  let iterationCount = 0;
  let contradiction = 0;
  let complete = 0;
  while (iterationCount < options.maximumIterations) {
    const revised = reviseSnapshot(domains, arcs);
    const changed = revised.some((domain, cell) => domain.length !== domains[cell].length);
    domains = revised;
    iterationCount++;
    if (domains.some(domain => domain.length === 0)) {
      contradiction = 1;
      break;
    }
    if (!changed) {
      complete = 1;
      break;
    }
  }
  return {
    domains: domains.map(domain => domain.reduce((mask, tile) => mask + 2 ** tile, 0)),
    status: {
      complete,
      converged: complete,
      contradiction,
      iterationCount,
      iterationLimitReached: Number(!complete && !contradiction)
    }
  };
}

/**
 * Reproduce stop and replay semantics with explicit tile lists and pairwise checks over grid arcs.
 * The snapshot here counts synchronous sweeps; the AC-3 oracle above checks the closure separately.
 * Philox uses the shared primitive so the CPU and GPU receive the same addresses and random words.
 */
export function runWaveFunctionCollapseReference(options: WaveFunctionCollapseReferenceOptions) {
  const {maximumIterations, maximumRestarts = 0, seed = 0} = options;
  const arcs = getArcs(options);
  let domains = getInitialDomains(options);
  let iterationCount = 0;
  let restartCount = 0;
  let complete = 0;
  let contradiction = 0;
  let iterationLimitReached = 1;
  while (iterationCount < maximumIterations) {
    const revised = reviseSnapshot(domains, arcs);
    const changed = revised.some((domain, cell) => domain.length !== domains[cell].length);
    domains = revised;
    const randomStep = iterationCount++;
    if (domains.some(domain => domain.length === 0)) {
      if (restartCount < maximumRestarts && iterationCount < maximumIterations) {
        restartCount++;
        domains = getInitialDomains(options);
        continue;
      }
      contradiction = 1;
      iterationLimitReached = Number(restartCount < maximumRestarts);
      break;
    }
    if (changed) continue;
    if (domains.every(domain => domain.length === 1)) {
      complete = 1;
      iterationLimitReached = 0;
      break;
    }
    if (iterationCount === maximumIterations) break;

    const observations = domains.flatMap((domain, cell) => {
      if (domain.length <= 1) return [];
      const [priority, tileWord] = getPhilox4x32(
        [cell, randomStep, 0, PHILOX_PURPOSES.counterRandomStream.id],
        [seed, restartCount]
      );
      return [{cell, domain, priority, tileWord}];
    });
    observations.sort(
      (first, second) =>
        first.domain.length - second.domain.length ||
        first.priority - second.priority ||
        first.cell - second.cell
    );
    const {cell, domain, tileWord} = observations[0];
    domains[cell] = [domain[Math.floor((tileWord * domain.length) / 2 ** 32)]];
  }
  return {
    tileIds: domains.map(domain => (domain.length === 1 ? domain[0] : MISSING_TILE)),
    status: {
      complete,
      converged: complete,
      contradiction,
      iterationCount,
      iterationLimitReached,
      restartCount
    }
  };
}

/** Only tile 3 can solve the square: east and south swaps fail to commute on tiles 0..2. */
export const NONCOMMUTING_SQUARE = {
  width: 2,
  height: 2,
  tileCount: 4,
  east: [2, 1, 4, 8],
  south: [1, 4, 2, 8],
  maximumIterations: 10
} satisfies WaveFunctionCollapseReferenceOptions;

// Independently calculated with 64-bit products in the published Philox 4x32-10 rounds.
// Cell 0 wins both races. At sweep index 0 its priority is 0x22509df2 and its draw is
// 0x28114d94 (tile 0). At sweep index 3 in attempt 1 they are 0x2f1b2238 and
// 0xdae0a65d (tile 3). The former empties the opposite domain and the latter solves the square.
export const RESTART_WITNESS_SEED = 4;

// Cell 190 has priority 0x544eef7d and cell 237 has 0x544e0a5d for seed 2, attempt 0,
// sweep index 0. Their high 16 bits collide, so the low 16 bits must beat row order.
export const FULL_PRIORITY_TIE = {
  width: 257,
  height: 1,
  tileCount: 2,
  east: [3, 3],
  south: [3, 3],
  initialDomains: Array.from({length: 257}, (_, cell) => (cell === 190 || cell === 237 ? 3 : 1)),
  maximumIterations: 2,
  seed: 2
} satisfies WaveFunctionCollapseReferenceOptions;
