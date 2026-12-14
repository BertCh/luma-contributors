// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSpatialAutocorrelationParameterValues,
  GPUHotSpotAnalysis
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {classifyHotSpot} from '../../../statistics/colors';
import {collectObservations, createPointGrid, gridResult} from '../points-grid';
import {bind, requireColumnDevice, runColumnGraph} from './column-graph';
import {
  addDensePointGroups,
  bindGridWeights,
  checkFlags,
  checkPointGridCapacity,
  checkPointGridOutput,
  checkPointRowLimit,
  finiteOrNull,
  getGridPairCount,
  packCellKeys,
  packPointValues,
  type PointGridToolRun,
  requireCompleteCounts
} from './gp-2-grid';
import {isAtMostFloat32, readFloat32Buffer, readUint32Buffer} from './pack';

const FEATURE_FIELD_COUNT = 9; // Eight result fields and the grid cell name.

export function getHotSpotProperties(
  score: number,
  probability: number,
  adjusted: number,
  count: number,
  total: number,
  neighbors: number
) {
  return {
    'Gi* z-score': finiteOrNull(score),
    'p-value': finiteOrNull(probability),
    'BH adjusted p': finiteOrNull(adjusted),
    'Confidence (%)': !Number.isFinite(adjusted)
      ? null
      : isAtMostFloat32(adjusted, 0.01)
        ? 99
        : isAtMostFloat32(adjusted, 0.05)
          ? 95
          : isAtMostFloat32(adjusted, 0.1)
            ? 90
            : 0,
    'Pattern (BH 5%)': classifyHotSpot(score, adjusted, 0.05),
    Count: count,
    Total: total,
    Neighbors: neighbors
  };
}

export async function runHotSpotMap(input: PointGridToolRun, contributors: readonly string[]) {
  const device = requireColumnDevice(input);
  const {layer, rows, signal, values} = input;
  input.progress?.(0, 'Preparing point hot spots');
  checkPointRowLimit(rows.length);
  const field = String(values['weight'] || '');
  const {observations, skipped} = collectObservations(layer, rows, {field});
  const grid = createPointGrid(observations, Number(values['resolution']));
  const diagonal = values['criterion'] !== 'rook';
  const {size} = grid;
  checkPointGridOutput(input, size, FEATURE_FIELD_COUNT);
  checkPointGridCapacity(
    device,
    'Point hot spots',
    grid,
    observations.length,
    size,
    getGridPairCount(grid, diagonal)
  );
  const keys = packCellKeys(grid, observations);
  const measure = field
    ? {values: packPointValues(observations), statistic: 'sum' as const}
    : undefined;
  return runColumnGraph(input, 'atlas-point-hot-spots', async context => {
    const {graph, storage, submit} = context;
    const groups = addDensePointGroups(context, 'events', keys, size, measure);
    const score = storage('z-scores', size);
    const probability = storage('probabilities', size);
    const adjusted = storage('adjusted-probabilities', size);
    const neighbors = storage('neighbor-counts', size);
    const invalid = storage('invalid-input', 1);
    const overflow = storage('weight-overflow', 1);
    const candidateOverflow = storage('candidate-overflow', 1);
    const moments = storage('global-statistics', 5);
    graph.add(
      new GPUHotSpotAnalysis({
        values: groups.measureView ?? groups.countView,
        weights: bindGridWeights(context, grid, diagonal),
        selfWeight: 1,
        islands: 'keep',
        minimumNeighbors: 1,
        multipleTesting: 'benjamini-hochberg',
        parameters: bind(
          graph,
          storage(
            'settings',
            getGPUSpatialAutocorrelationParameterValues({significanceLevel: 0.05})
          ),
          'float32'
        ),
        output: {
          zScores: bind(graph, score, 'float32'),
          pValues: bind(graph, probability, 'float32'),
          adjustedPValues: bind(graph, adjusted, 'float32'),
          neighborCounts: bind(graph, neighbors, 'uint32'),
          globalStatistics: bind(graph, moments, 'float32'),
          status: {
            invalidCount: bind(graph, invalid, 'uint32'),
            overflow: bind(graph, overflow, 'uint32'),
            candidateOverflow: bind(graph, candidateOverflow, 'uint32')
          }
        }
      })
    );
    await submit();
    input.progress?.(0.8, 'Reading Gi* scores and map-wide confidence');
    await Promise.all([
      groups.checkStatus(signal),
      checkFlags(signal, [
        [invalid, 'GPUHotSpotAnalysis float32 input totals'],
        [overflow, 'GPUHotSpotAnalysis neighbor capacity'],
        [candidateOverflow, 'GPUHotSpotAnalysis candidate capacity']
      ])
    ]);
    const [
      counts,
      totals,
      scores,
      probabilities,
      adjustedValues,
      neighborCounts,
      globalStatistics
    ] = await Promise.all([
      readUint32Buffer(groups.counts, signal, size),
      groups.measured && readFloat32Buffer(groups.measured, signal, size),
      readFloat32Buffer(score, signal, size),
      readFloat32Buffer(probability, signal, size),
      readFloat32Buffer(adjusted, signal, size),
      readUint32Buffer(neighbors, signal, size),
      readFloat32Buffer(moments, signal, 5)
    ]);
    requireCompleteCounts(counts, observations.length);
    if (!Number.isFinite(globalStatistics[2]))
      throw new Error('Gi* variance exceeds float32 range. Choose the CPU engine.');
    if (!scores.some(Number.isFinite)) throw new Error('Include more cells and varying totals.');
    let occupied = 0;
    let tested = 0;
    let hot = 0;
    let cold = 0;
    const float32Bands = ['Gi* z-score', 'p-value', 'BH adjusted p'];
    if (measure) float32Bands.push('Total');
    const result = gridResult(
      grid,
      input,
      'Point hot spots',
      'Gi* z-score',
      [
        'WebGPU ' + contributors.join(' and '),
        'Getis–Ord Gi* over the observed extent, empty cells included',
        field ? 'Sum of ' + field : 'Event counts',
        skipped + ' skipped',
        (diagonal ? 'Queen' : 'Rook') +
          ' adjacency and self, two-sided normal inference, Benjamini–Hochberg adjustment'
      ].join(' · '),
      index => {
        const properties = getHotSpotProperties(
          scores[index],
          probabilities[index],
          adjustedValues[index],
          counts[index],
          totals?.[index] ?? counts[index],
          neighborCounts[index]
        );
        occupied += Number(counts[index] > 0);
        tested += Number(properties['Gi* z-score'] !== null);
        hot += Number(properties['Pattern (BH 5%)'] === 'Hot spot');
        cold += Number(properties['Pattern (BH 5%)'] === 'Cold spot');
        return properties;
      },
      true,
      float32Bands
    );
    result.summary = [
      {label: 'Occupied cells', value: occupied},
      {label: 'Tested cells', value: tested},
      {label: 'Hot spots at BH 5%', value: hot},
      {label: 'Cold spots at BH 5%', value: cold},
      ...(result.summary ?? [])
    ];
    return result;
  });
}
