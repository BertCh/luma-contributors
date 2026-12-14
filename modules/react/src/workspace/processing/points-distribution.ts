// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {measureDistance} from '../../map/projection';
import {getExtent} from '../../statistics/numeric';
import {
  cellCenter,
  cellIndex,
  collectObservations,
  createPointGrid,
  getPeriodMidpoint,
  gridResult,
  yieldPointWork,
  type Observation,
  type PointGrid
} from './points-grid';
import type {ToolRun} from './types';

export async function pointDensity(run: ToolRun) {
  const {layer, values, signal} = run;
  signal.throwIfAborted();
  const field = String(values['weight'] || '');
  const {observations, skipped} = collectObservations(layer, run.rows, {field});
  const bandwidth = Number(values['bandwidth']);
  const grid = createPointGrid(observations, Number(values['resolution']));
  if (!(bandwidth > 0 && Number.isFinite(bandwidth)))
    throw new Error('Choose a positive bandwidth.');
  if (observations.some(point => point.value < 0))
    throw new Error('Density weights must be nonnegative.');
  if (grid.size * observations.length > 30000000)
    throw new Error(
      'Reduce the resolution or filter the sample to at most 30 million point–cell pairs.'
    );
  const density = new Float64Array(grid.size);
  const normalization = 1 / (2 * Math.PI * bandwidth ** 2);
  let previous = performance.now();
  for (let index = 0; index < grid.size; index++) {
    if (performance.now() - previous > 20) {
      await yieldPointWork(run, index / grid.size, 'Smoothing event locations');
      previous = performance.now();
    }
    const center = cellCenter(grid, index);
    let total = 0;
    for (const sample of observations) {
      const distance = measureDistance([center, sample.point]) / (bandwidth * 1000);
      total += normalization * sample.value * Math.exp(-0.5 * distance ** 2);
    }
    if (!Number.isFinite(total))
      throw new Error('Density overflow. Reduce the weights or increase bandwidth.');
    density[index] = total;
  }
  if (!density.some(Boolean))
    throw new Error(
      'No measurable intensity. Check the weights, increase bandwidth or use a finer grid.'
    );
  const metric = field ? 'Weight per km²' : 'Events per km²';
  return gridResult(
    grid,
    run,
    'Kernel density',
    metric,
    [
      'Gaussian kernel',
      bandwidth + ' km bandwidth',
      field || 'Equal weights',
      observations.length + ' observations',
      skipped + ' skipped',
      'Great-circle distances and local planar normalization, no edge correction'
    ].join(' · '),
    index => ({[metric]: density[index]})
  );
}

export function binPoints(observations: Observation[], grid: PointGrid) {
  const counts = new Uint32Array(grid.size);
  const sums = new Float64Array(grid.size);
  const corrections = new Float64Array(grid.size);
  for (const sample of observations) {
    const index = cellIndex(grid, sample.point);
    counts[index]++;
    // Neumaier summation, as in createSum, with one pair of words per cell.
    const previous = sums[index];
    const next = previous + sample.value;
    if (!Number.isFinite(next)) throw new Error('Cell sum exceeds numeric range.');
    corrections[index] +=
      Math.abs(previous) >= Math.abs(sample.value)
        ? previous - next + sample.value
        : sample.value - next + previous;
    sums[index] = next;
  }
  for (let index = 0; index < sums.length; index++) {
    sums[index] += corrections[index];
    if (!Number.isFinite(sums[index])) throw new Error('Cell sum exceeds numeric range.');
  }
  return {counts, sums};
}

export function comparePointSets(run: ToolRun) {
  const {layer, values, signal} = run;
  signal.throwIfAborted();
  const timed = values['source'] === 'time';
  const statistic = String(values['statistic']);
  const field = statistic === 'count' ? undefined : String(values['field']);
  const time = timed ? String(values['time'] || layer.dates[0]?.key || '') : undefined;
  if (timed && !time) throw new Error('Choose a time field.');
  const earlier = collectObservations(layer, run.rows, {field, time});
  let first: Observation[];
  let second: Observation[];
  let description: string;
  if (timed) {
    const [start, end] = getExtent(earlier.observations.map(item => item.time));
    const dateTime = earlier.representation === 'date';
    const split = getPeriodMidpoint(start, end, dateTime);
    first = earlier.observations.filter(item => item.time < split);
    second = earlier.observations.filter(item => item.time >= split);
    if (!first.length || !second.length) throw new Error('Include at least two distinct times.');
    const marker = dateTime ? new Date(split).toISOString() : String(split);
    description = time + ' split at ' + marker + ' · ' + earlier.skipped + ' skipped';
  } else {
    const target = run.layers.find(item => item.id === values['target']);
    if (!target || target.id === layer.id) throw new Error('Choose a second point layer.');
    const other = statistic === 'count' ? undefined : String(values['other']);
    const later = collectObservations(
      target,
      target.features.map((_, row) => row),
      {field: other}
    );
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
  const before = binPoints(first, grid);
  const after = binPoints(second, grid);
  function getValue(bins: typeof before, index: number) {
    if (statistic === 'count') return bins.counts[index];
    if (statistic === 'mean')
      return bins.counts[index] ? bins.sums[index] / bins.counts[index] : null;
    return bins.sums[index];
  }
  if (
    statistic === 'mean' &&
    !before.counts.some((count, index) => count && after.counts[index] > 0)
  )
    throw new Error('No shared occupied cells for means. Reduce the resolution.');
  return gridResult(
    grid,
    run,
    'Period change',
    'Difference',
    [
      description,
      statistic,
      field,
      first.length + ' before vs ' + second.length + ' after',
      'No normalization for reporting effort'
    ]
      .filter(Boolean)
      .join(' · '),
    index => {
      const initial = getValue(before, index);
      const final = getValue(after, index);
      const change = initial === null || final === null ? null : final - initial;
      if (change !== null && !Number.isFinite(change))
        throw new Error('Cell change exceeds numeric range.');
      const percent = initial && change !== null ? (change / initial) * 100 : NaN;
      return {
        Difference: change,
        'Change (%)': Number.isFinite(percent) ? percent : null,
        Before: initial,
        After: final,
        'Before count': before.counts[index],
        'After count': after.counts[index],
        Coverage: before.counts[index]
          ? after.counts[index]
            ? 'Both'
            : 'Disappeared'
          : after.counts[index]
            ? 'Appeared'
            : 'Empty'
      };
    },
    true
  );
}
