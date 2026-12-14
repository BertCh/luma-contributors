// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUEmergingHotSpotsParameterValues,
  GPUEmergingHotSpots,
  GPU_EMERGING_HOT_SPOTS_CATEGORIES,
  GPU_EMERGING_HOT_SPOTS_MAXIMUM_SLICE_COUNT
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import {getExtent} from '../../../statistics/numeric';
import {
  collectObservations,
  createPointGrid,
  createTimeBoundaries,
  findTimePeriod,
  gridResult,
  type Observation
} from '../points-grid';
import type {ToolRun} from '../types';
import {bind, requireColumnDevice, runColumnGraph} from './column-graph';
import {
  addDensePointGroups,
  bindGridWeights,
  checkPointGridCapacity,
  checkPointGridOutput,
  checkPointRowLimit,
  finiteOrNull,
  getGridPairCount,
  packCellKeys,
  type PointGridToolRun,
  requireCompleteCounts
} from './gp-2-grid';
import {isAtMostFloat32, readFloat32Buffer, readUint32Buffer} from './pack';

const MINIMUM_PERIODS = 8;
const MAXIMUM_PERIODS = Math.min(36, GPU_EMERGING_HOT_SPOTS_MAXIMUM_SLICE_COUNT);
const FEATURE_FIELD_COUNT = 10; // Nine result fields and the grid cell name.
const REPORT_FIELD_COUNT = 7;
const PATTERNS = new Map(
  Object.entries(GPU_EMERGING_HOT_SPOTS_CATEGORIES).map(([name, code]) => [
    Number(code),
    name[0] + name.slice(1).toLowerCase().replaceAll('_', ' ')
  ])
);

/** Cell-major keys, with exact time cutoffs and an inclusive final endpoint. */
export function packPeriodKeys(
  observations: readonly Observation[],
  cells: Uint32Array,
  boundaries: readonly number[]
) {
  const periods = boundaries.length - 1;
  return Uint32Array.from(
    observations,
    ({time}, index) => cells[index] * periods + findTimePeriod(time, boundaries)
  );
}

export function getEmergingPattern(events: number, tested: number, category: number) {
  if (!events) return 'Outside study';
  if (!tested) return 'Undetermined';
  const pattern = PATTERNS.get(category);
  if (pattern === undefined) throw new Error('GPUEmergingHotSpots returned an unknown category.');
  return pattern;
}

export function prepareEmergingHotSpots({layer, rows, values}: ToolRun) {
  checkPointRowLimit(rows.length);
  const time = String(values['time']);
  const periods = Number(values['periods']);
  if (!Number.isInteger(periods) || periods < MINIMUM_PERIODS || periods > MAXIMUM_PERIODS)
    throw new Error(
      `Choose ${MINIMUM_PERIODS} to ${MAXIMUM_PERIODS} time slices for WebGPU, or choose CPU.`
    );
  const diagonal = values['criterion'] !== 'rook';
  const {observations, skipped, representation} = collectObservations(layer, rows, {time});
  const isDate = representation === 'date';
  const [start, end] = getExtent(observations.map(sample => sample.time));
  if (start === end) throw new Error('Select observations spanning multiple periods.');
  const grid = createPointGrid(observations, Number(values['resolution']));
  const boundaries = createTimeBoundaries(start, end, periods, isDate);
  return {grid, observations, skipped, isDate, time, periods, diagonal, boundaries};
}

export async function runEmergingHotSpots(
  input: PointGridToolRun,
  contributors: readonly string[]
) {
  const device = requireColumnDevice(input);
  const {signal} = input;
  input.progress?.(0, 'Preparing the emerging hot spot cube');
  const {grid, observations, skipped, isDate, time, periods, diagonal, boundaries} =
    prepareEmergingHotSpots(input);
  const {size} = grid;
  checkPointGridOutput(input, size, FEATURE_FIELD_COUNT, {
    rows: periods,
    fields: REPORT_FIELD_COUNT
  });
  const binCount = size * periods;
  checkPointGridCapacity(
    device,
    'Emerging hot spots',
    grid,
    observations.length,
    binCount,
    getGridPairCount(grid, diagonal)
  );
  const cells = packCellKeys(grid, observations);
  const keys = packPeriodKeys(observations, cells, boundaries);
  const format = (value: number) => (isDate ? new Date(value).toISOString() : String(value));

  return runColumnGraph(input, 'atlas-emerging-hot-spots', async context => {
    const {graph, storage, submit} = context;
    const occupancy = addDensePointGroups(context, 'ever-occupied', cells, size);
    const cube = addDensePointGroups(context, 'cube', keys, binCount);
    const scores = storage('gi-z', binCount);
    const adjusted = storage('adjusted-p', binCount);
    const category = storage('category', size);
    const hotSlices = storage('hot-slices', size);
    const coldSlices = storage('cold-slices', size);
    const trendZ = storage('trend-z', size);
    const trendP = storage('trend-p', size);
    graph.add(
      new GPUEmergingHotSpots({
        values: cube.countView,
        mask: occupancy.countView,
        weights: bindGridWeights(context, grid, diagonal),
        sliceCount: periods,
        selfWeight: 1,
        multipleTesting: 'benjamini-hochberg',
        finalSlice: 'require',
        trendAutocorrelationCorrection: 'none',
        parameters: bind(
          graph,
          storage(
            'settings',
            getGPUEmergingHotSpotsParameterValues({
              temporalWindow: 0,
              confidenceLevel: 0.95,
              trendSignificanceLevel: 0.05,
              minimumTrendSliceCount: MINIMUM_PERIODS,
              sporadicRequiresFinalSlice: true
            })
          ),
          'float32'
        ),
        output: {
          giZScores: bind(graph, scores, 'float32'),
          adjustedPValues: bind(graph, adjusted, 'float32'),
          category: bind(graph, category, 'uint32'),
          hotSliceCount: bind(graph, hotSlices, 'uint32'),
          coldSliceCount: bind(graph, coldSlices, 'uint32'),
          trendZ: bind(graph, trendZ, 'float32'),
          trendP: bind(graph, trendP, 'float32'),
          trendS: createTransientView(graph, 'trend-s', 'sint32', size)
        }
      })
    );
    // The emerging contributor has no separate status destination; its uploaded CSR is complete.
    await submit();
    input.progress?.(0.8, 'Reading emerging patterns and period totals');
    await Promise.all([occupancy.checkStatus(signal), cube.checkStatus(signal)]);
    const [
      events,
      binEvents,
      zScores,
      adjustedValues,
      categories,
      hot,
      cold,
      trends,
      trendProbabilities
    ] = await Promise.all([
      readUint32Buffer(occupancy.counts, signal, size),
      readUint32Buffer(cube.counts, signal, binCount),
      readFloat32Buffer(scores, signal, binCount),
      readFloat32Buffer(adjusted, signal, binCount),
      readUint32Buffer(category, signal, size),
      readUint32Buffer(hotSlices, signal, size),
      readUint32Buffer(coldSlices, signal, size),
      readFloat32Buffer(trendZ, signal, size),
      readFloat32Buffer(trendP, signal, size)
    ]);
    requireCompleteCounts(events, observations.length);
    requireCompleteCounts(binEvents, observations.length);
    if (!zScores.some(Number.isFinite))
      throw new Error('No testable neighbors. Use a coarser grid or include more observations.');
    const table = Array.from({length: periods}, (_, index) => ({
      Period: index + 1,
      Start: format(boundaries[index]),
      End: format(boundaries[index + 1]),
      Events: 0,
      Tested: 0,
      Hot: 0,
      Cold: 0
    }));
    const result = gridResult(
      grid,
      input,
      'Emerging hot spots',
      'Hot minus cold periods',
      [
        'WebGPU ' + contributors.join(' and '),
        time,
        format(boundaries[0]) + ' to ' + format(boundaries[periods]),
        periods + ' equal periods',
        skipped + ' skipped',
        diagonal ? 'Queen adjacency and self' : 'Rook adjacency and self',
        'Ever-occupied cells, Gi* standardized and adjusted across the cube at 5%',
        'Consecutive patterns use testable periods and require a testable final period',
        'Mann–Kendall at 5% from ≥8 valid periods, no autocorrelation adjustment'
      ].join(' · '),
      index => {
        let tested = 0;
        let cellHot = 0;
        let cellCold = 0;
        for (const [period, entry] of table.entries()) {
          const bin = index * periods + period;
          const score = zScores[bin];
          entry.Events += binEvents[bin];
          if (!Number.isFinite(score)) continue;
          tested++;
          entry.Tested++;
          if (isAtMostFloat32(adjustedValues[bin], 0.05)) {
            if (score > 0) {
              entry.Hot++;
              cellHot++;
            }
            if (score < 0) {
              entry.Cold++;
              cellCold++;
            }
          }
        }
        if (cellHot !== hot[index] || cellCold !== cold[index])
          throw new Error('GPUEmergingHotSpots returned inconsistent significance counts.');
        return {
          'Hot minus cold periods': tested ? hot[index] - cold[index] : null,
          Pattern: getEmergingPattern(events[index], tested, categories[index]),
          Events: events[index],
          'Tested periods': tested,
          'Hot periods': hot[index],
          'Cold periods': cold[index],
          'Trend z-score': finiteOrNull(trends[index]),
          'Trend p-value': finiteOrNull(trendProbabilities[index]),
          'Final Gi*': finiteOrNull(zScores[(index + 1) * periods - 1])
        };
      },
      true,
      ['Trend z-score', 'Trend p-value', 'Final Gi*']
    );
    result.table = table;
    return result;
  });
}
