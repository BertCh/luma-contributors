// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPURasterArithmeticParameterValues,
  GPURasterArithmetic
} from '@luma-contributors/analysis/raster-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import {getExtent} from '../../../statistics/numeric';
import {
  collectObservations,
  createPointGrid,
  getPeriodMidpoint,
  gridResult,
  type Observation
} from '../points-grid';
import type {ToolRun} from '../types';
import {bind, requireColumnDevice, runColumnGraph} from './column-graph';
import {
  addDensePointGroups,
  checkPointGridCapacity,
  checkPointGridOutput,
  checkPointRowLimit,
  packCellKeys,
  packPointValues,
  type PointGridToolRun,
  requireCompleteCounts
} from './gp-2-grid';
import {readFloat32Buffer, readUint32Buffer} from './pack';

const FEATURE_FIELD_COUNT = 8; // Seven result fields and the grid cell name.

export function preparePeriodComparison(input: ToolRun) {
  const {layer, rows, values} = input;
  const timed = values['source'] === 'time';
  const statistic = values['statistic'];
  if (statistic !== 'count' && statistic !== 'sum' && statistic !== 'mean')
    throw new Error('Choose count, sum or mean.');
  const field = statistic === 'count' ? undefined : String(values['field']);
  checkPointRowLimit(rows.length);
  let first: Observation[];
  let second: Observation[];
  let description: string;
  if (timed) {
    const time = String(values['time'] || layer.dates[0]?.key || '');
    if (!time) throw new Error('Choose a time field.');
    const earlier = collectObservations(layer, rows, {time, field});
    const [start, end] = getExtent(earlier.observations.map(item => item.time));
    const isDate = earlier.representation === 'date';
    const split = getPeriodMidpoint(start, end, isDate);
    first = earlier.observations.filter(item => item.time < split);
    second = earlier.observations.filter(item => item.time >= split);
    if (!first.length || !second.length) throw new Error('Include at least two distinct times.');
    const marker = isDate ? new Date(split).toISOString() : String(split);
    description = time + ' split at ' + marker + ' · ' + earlier.skipped + ' skipped';
  } else {
    const target = input.layers.find(item => item.id === values['target']);
    if (!target || target.id === layer.id) throw new Error('Choose a second point layer.');
    checkPointRowLimit(target.features.length);
    const earlier = collectObservations(layer, rows, {field});
    const other = statistic === 'count' ? undefined : String(values['other']);
    const targetRows = target.features.map((_, row) => row);
    const later = collectObservations(target, targetRows, {field: other});
    first = earlier.observations;
    second = later.observations;
    description = [
      layer.name,
      target.name + ' (all rows)',
      other,
      earlier.skipped + later.skipped + ' skipped',
      target.source
    ]
      .filter(Boolean)
      .join(' · ');
  }
  const grid = createPointGrid([...first, ...second], Number(values['resolution']));
  return {grid, first, second, description, statistic, field};
}

export function getPeriodProperties(
  initial: number,
  final: number,
  change: number,
  percent: number,
  beforeCount: number,
  afterCount: number,
  mean: boolean
) {
  const before = mean && beforeCount === 0 ? null : initial;
  const after = mean && afterCount === 0 ? null : final;
  const covered = before !== null && after !== null;
  if (
    (before !== null && !Number.isFinite(before)) ||
    (after !== null && !Number.isFinite(after)) ||
    (covered && !Number.isFinite(change)) ||
    (covered && before !== 0 && !Number.isFinite(percent))
  )
    throw new Error('Period change exceeds float32 range. Choose the CPU engine.');
  return {
    Difference: covered ? change : null,
    'Change (%)': covered && before !== 0 ? percent : null,
    Before: before,
    After: after,
    'Before count': beforeCount,
    'After count': afterCount,
    Coverage: beforeCount
      ? afterCount
        ? 'Both'
        : 'Disappeared'
      : afterCount
        ? 'Appeared'
        : 'Empty'
  };
}

export async function runPeriodComparison(
  input: PointGridToolRun,
  contributors: readonly string[]
) {
  const device = requireColumnDevice(input);
  const {signal} = input;
  input.progress?.(0, 'Preparing observations for period comparison');
  const {grid, first, second, description, statistic, field} = preparePeriodComparison(input);
  const {size} = grid;
  checkPointGridOutput(input, size, FEATURE_FIELD_COUNT);
  checkPointGridCapacity(device, 'Period comparison', grid, first.length + second.length, 2 * size);
  const firstKeys = packCellKeys(grid, first);
  const secondKeys = packCellKeys(grid, second);
  const firstValues = packPointValues(first);
  const secondValues = packPointValues(second);
  const measure = statistic === 'mean' ? 'mean' : 'sum';
  return runColumnGraph(input, 'atlas-period-comparison', async context => {
    const {graph, storage, submit} = context;
    // Count mode sums unit values for the float arithmetic and keeps exact integer coverage counts.
    const before = addDensePointGroups(context, 'before', firstKeys, size, {
      values: firstValues,
      statistic: measure
    });
    const after = addDensePointGroups(context, 'after', secondKeys, size, {
      values: secondValues,
      statistic: measure
    });
    const difference = storage('difference', size);
    const percentChange = storage('percent-change', size);
    const differenceView = bind(graph, difference, 'float32');
    const ratio = createTransientView(graph, 'ratio', 'float32', size);
    graph.add(
      new GPURasterArithmetic({
        id: 'difference',
        cellCount: size,
        a: after.measureView!,
        b: before.measureView!,
        parameters: bind(
          graph,
          storage(
            'difference-settings',
            getGPURasterArithmeticParameterValues({operation: 'subtract'})
          ),
          'float32'
        ),
        output: {values: differenceView}
      })
    );
    graph.add(
      new GPURasterArithmetic({
        id: 'ratio',
        cellCount: size,
        a: differenceView,
        b: before.measureView!,
        parameters: bind(
          graph,
          storage('ratio-settings', getGPURasterArithmeticParameterValues({operation: 'divide'})),
          'float32'
        ),
        output: {values: ratio}
      })
    );
    graph.add(
      new GPURasterArithmetic({
        id: 'percent-change',
        cellCount: size,
        a: ratio,
        parameters: bind(
          graph,
          storage(
            'percent-settings',
            getGPURasterArithmeticParameterValues({operation: 'multiply', constantB: 100})
          ),
          'float32'
        ),
        output: {values: bind(graph, percentChange, 'float32')}
      })
    );
    await submit();
    input.progress?.(0.8, 'Reading period totals and change');
    await Promise.all([before.checkStatus(signal), after.checkStatus(signal)]);
    const [beforeCounts, afterCounts, beforeValues, afterValues, changes, percentages] =
      await Promise.all([
        readUint32Buffer(before.counts, signal, size),
        readUint32Buffer(after.counts, signal, size),
        readFloat32Buffer(before.measured!, signal, size),
        readFloat32Buffer(after.measured!, signal, size),
        readFloat32Buffer(difference, signal, size),
        readFloat32Buffer(percentChange, signal, size)
      ]);
    requireCompleteCounts(beforeCounts, first.length);
    requireCompleteCounts(afterCounts, second.length);
    if (statistic === 'mean' && !beforeCounts.some((count, index) => count && afterCounts[index]))
      throw new Error('No shared occupied cells for means. Reduce the resolution.');
    return gridResult(
      grid,
      input,
      'Period change',
      'Difference',
      [
        'WebGPU ' + contributors.join(' and '),
        description,
        statistic,
        field,
        first.length + ' before vs ' + second.length + ' after',
        'No normalization for reporting effort'
      ]
        .filter(Boolean)
        .join(' · '),
      index =>
        getPeriodProperties(
          beforeValues[index],
          afterValues[index],
          changes[index],
          percentages[index],
          beforeCounts[index],
          afterCounts[index],
          statistic === 'mean'
        ),
      true,
      statistic === 'count' ? ['Change (%)'] : ['Before', 'After', 'Difference', 'Change (%)']
    );
  });
}
