// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCounterRandomSample} from '../../../src/analysis-core/counter-random-stream/counter-random-stream-numerics';
import type {
  GPUVegetationStandModelSettings,
  GPUVegetationStandNiche,
  GPUVegetationStandSpeciesSettings
} from '../../../src/gpu-terrain/vegetation-stand/vegetation-stand-parameters';

export const REFERENCE_SPECIES: GPUVegetationStandSpeciesSettings = {
  elevation: {minimum: 0, optimum: 10, maximum: 30},
  insolation: {minimum: 0, optimum: 20, maximum: 40},
  moisture: {minimum: -4, optimum: 0, maximum: 8},
  recruitmentCover: 0.5,
  annualGrowthRate: 0.5,
  annualMortalityRate: 0.25,
  shadeSensitivity: 1,
  maximumBiomass: 20,
  crowdingMortalityRate: 0
};

export type StandCell = {
  elevation: number;
  insolation: number;
  moisture: number;
  valid?: boolean;
};
export const OPTIMUM_CELL: StandCell = {elevation: 10, insolation: 20, moisture: 0};

// Philox4x32-10 first words computed with full-width products. Seed is 1, scenario, year and
// species are zero, and the counter includes the shared stream's registered domain word.
export const FIRST_YEAR_PRIORITIES = [
  [0, 0x85c20d1d],
  [1, 0x921a43df],
  [255, 0x1b28b3b3],
  [256, 0x454e92d8]
] as const;

const MINIMUM_RETAINED_COVER = 2 ** -20;

function getSuitability(value: number, {minimum, optimum, maximum}: GPUVegetationStandNiche) {
  return Math.max(
    0,
    Math.min((value - minimum) / (optimum - minimum), (maximum - value) / (maximum - optimum))
  );
}

type Proposal = {cell: number; speciesIndex: number; priority: number};

/** Small quadratic CPU oracle with cell-major doubles and a sorted list of proposals. */
export function simulateVegetationStand(
  width: number,
  height: number,
  cells: readonly StandCell[],
  species: readonly GPUVegetationStandSpeciesSettings[],
  {yearCount, seed, scenario = 0}: GPUVegetationStandModelSettings,
  maximumIterations: number
) {
  if (cells.length !== width * height) throw new Error('cells must match width * height');
  const validity = cells.map(cell =>
    Number(
      cell.valid !== false &&
        Number.isFinite(cell.elevation) &&
        Number.isFinite(cell.insolation) &&
        cell.insolation >= 0 &&
        Number.isFinite(cell.moisture)
    )
  );
  const neighbors = cells.map((_, cell) =>
    cells.flatMap((_, other) => {
      const distance =
        Math.abs((cell % width) - (other % width)) +
        Math.abs(Math.floor(cell / width) - Math.floor(other / width));
      return distance === 1 && validity[other] ? [other] : [];
    })
  );
  const suitability = cells.map((cell, index) =>
    species.map(settings =>
      validity[index]
        ? (['elevation', 'insolation', 'moisture'] as const).reduce(
            (result, name) => result * getSuitability(cell[name], settings[name]),
            1
          )
        : 0
    )
  );
  let cover = cells.map(() => species.map(() => 0));
  const iterationCount = Math.min(yearCount, maximumIterations);
  for (let step = 0; step < iterationCount; step++) {
    const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);
    const totalCover = cover.map(row => Math.min(1, sum(row)));
    const meanNeighborCover = neighbors.map(
      adjacent => sum(adjacent.map(cell => totalCover[cell])) / Math.max(1, adjacent.length)
    );
    const growthFactors = cells.map((_, cell) =>
      species.map(
        (settings, speciesIndex) =>
          suitability[cell][speciesIndex] *
          (1 - settings.shadeSensitivity * meanNeighborCover[cell])
      )
    );
    const proposals: Proposal[] = [];
    for (const [cell, row] of cover.entries()) {
      for (const [speciesIndex, fraction] of row.entries()) {
        const seedCover =
          species[speciesIndex].recruitmentCover * growthFactors[cell][speciesIndex];
        if (fraction === 0 && seedCover >= MINIMUM_RETAINED_COVER) {
          proposals.push({
            cell,
            speciesIndex,
            priority: getCounterRandomSample({seed, scenario, cell, step, draw: speciesIndex})
              .uint32
          });
        }
      }
    }
    proposals.sort(
      (first, second) =>
        second.priority - first.priority ||
        first.cell - second.cell ||
        first.speciesIndex - second.speciesIndex
    );
    const best = new Map<number, number>();
    for (const [rank, proposal] of proposals.entries()) {
      if (!best.has(proposal.cell)) best.set(proposal.cell, rank);
    }
    cover = cover.map((row, cell) => {
      const rank = best.get(cell) ?? Infinity;
      const recruits =
        rank < Infinity && neighbors[cell].every(other => (best.get(other) ?? Infinity) > rank)
          ? proposals[rank].speciesIndex
          : -1;
      const provisional = row.map((fraction, speciesIndex) => {
        const {
          annualGrowthRate,
          annualMortalityRate,
          recruitmentCover,
          crowdingMortalityRate = 0.25
        } = species[speciesIndex];
        const increase =
          speciesIndex === recruits
            ? recruitmentCover
            : annualGrowthRate * fraction * (1 - fraction);
        const backgroundLoss = annualMortalityRate * fraction;
        const crowdingLoss = (fraction - backgroundLoss) * crowdingMortalityRate * totalCover[cell];
        return (
          fraction - backgroundLoss - crowdingLoss + increase * growthFactors[cell][speciesIndex]
        );
      });
      const capacity = Math.max(1, sum(provisional));
      return provisional.map(fraction => {
        const normalized = fraction / capacity;
        return normalized < MINIMUM_RETAINED_COVER ? 0 : normalized;
      });
    });
  }
  return {
    species: species.map(({maximumBiomass}, speciesIndex) => ({
      cover: cover.map((row, cell) => (validity[cell] ? row[speciesIndex] : NaN)),
      biomass: cover.map((row, cell) => (validity[cell] ? maximumBiomass * row[speciesIndex] : NaN))
    })),
    validity,
    status: {
      validity: 1,
      iterationCount,
      converged: Number(yearCount <= maximumIterations),
      iterationLimitReached: Number(yearCount > maximumIterations)
    }
  };
}
