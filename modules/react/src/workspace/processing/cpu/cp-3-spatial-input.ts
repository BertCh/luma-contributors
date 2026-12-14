// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeContiguityWeightsOnCPU,
  getChiSquareSurvival
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {packMapPolygons} from '../../../map/polygons';
import {getMoments} from '../../../statistics/numeric';
import type {ToolRun} from '../types';
import {
  calculateRates,
  checkVariable,
  getCriterion,
  getPermutations,
  packObservations
} from '../statistics-input';

type SpatialTest = 'local' | 'hot' | 'global' | 'rate';

export function reportSpatialProgress(input: ToolRun, fraction: number, message: string) {
  input.signal.throwIfAborted();
  input.progress?.(fraction, message);
  input.signal.throwIfAborted();
}

export function getTwoSidedProbability(score: number) {
  // A squared standard normal variate has a chi-square distribution with one degree of freedom.
  // The analytic contributors floor their tails at the smallest normal float32 value.
  return Number.isFinite(score) ? Math.max(2 ** -126, getChiSquareSurvival(score ** 2, 1)) : NaN;
}

export function prepareSpatialInput(input: ToolRun, test: SpatialTest) {
  const {layer, rows, values, signal} = input;
  signal.throwIfAborted();
  const permutations = test === 'global' ? 0 : getPermutations(values, 999);
  const rates = test === 'rate' ? calculateRates(input) : undefined;
  const features = rates?.features ?? rows.map(row => layer.features[row]);
  const field = rates?.style?.field ?? String(values['field']);
  const observations = rates
    ? Float32Array.from(features, feature => Number(feature.properties[field] ?? NaN))
    : packObservations(input, field);
  const issue = checkVariable(
    observations,
    test === 'global' ? 4 : 5,
    test === 'hot' && permutations > 0
  );
  if (issue)
    throw new Error(
      rates ? 'Smoothed rates have too little variation for a cluster test. ' + issue : issue
    );
  const criterion = getCriterion(values);
  const {vertices, count, ringOffsets, polygonOffsets, featureOffsets} = packMapPolygons(features);
  reportSpatialProgress(input, 0.1, 'Preparing polygon boundaries');
  const capacity = Math.max(1, Math.min(count - 1, 24) * count);
  const {offsets, neighbors, status} = computeContiguityWeightsOnCPU(
    {positions: vertices, ringOffsets, polygonOffsets, featureOffsets},
    {criterion, capacity, pairCapacity: Math.max(4 * capacity, vertices.length)}
  );
  signal.throwIfAborted();
  if (status.overflow[0] || status.candidateOverflow[0]) {
    throw new Error('Too many shared boundaries. Filter to a smaller region.');
  }

  // Compact finite non-islands in feature order. Contiguity is symmetric, so removing
  // finite islands cannot remove an edge from any remaining row.
  const population: number[] = [];
  const activeNeighbors: number[][] = [];
  const degrees = new Uint32Array(count);
  const positions = new Int32Array(count).fill(-1);
  let islandCount = 0;
  for (let row = 0; row < count; row++) {
    if ((row & 1023) === 0) signal.throwIfAborted();
    if (!Number.isFinite(observations[row])) continue;
    const active = [];
    for (let edge = offsets[row]; edge < offsets[row + 1]; edge++) {
      const neighbor = neighbors[edge];
      if (Number.isFinite(observations[neighbor])) active.push(neighbor);
    }
    degrees[row] = active.length;
    if (active.length) {
      positions[row] = population.length;
      population.push(row);
      activeNeighbors.push(active);
    } else {
      islandCount++;
    }
  }
  const included = Float32Array.from(population, row => observations[row]);
  const moments = getMoments(included);
  const centered = Float64Array.from(included, moments.center);
  return {
    features,
    field,
    criterion,
    rates,
    permutations,
    population,
    included,
    positions,
    activeNeighbors,
    degrees,
    offsets,
    islandCount,
    centered,
    moments
  };
}

export type SpatialInput = ReturnType<typeof prepareSpatialInput>;
