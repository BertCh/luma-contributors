// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import {getChiSquareSurvival} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {getExtent, getMoments} from '../../statistics/numeric';
import {binPoints} from './points-distribution';
import {
  cellIndex,
  collectObservations,
  createPointGrid,
  createTimeBoundaries,
  findTimePeriod,
  gridResult,
  yieldPointWork,
  type PointGrid
} from './points-grid';
import type {ToolRun} from './types';

function twoSidedProbability(score: number) {
  return getChiSquareSurvival(score * score, 1);
}

function adjustProbabilities(probabilities: Float64Array) {
  const order = Array.from(probabilities.keys()).filter(index =>
    Number.isFinite(probabilities[index])
  );
  order.sort((first, second) => probabilities[first] - probabilities[second]);
  const adjusted = new Float64Array(probabilities.length).fill(NaN);
  let smallest = 1;
  for (let rank = order.length; rank > 0; rank--) {
    const index = order[rank - 1];
    smallest = Math.min(smallest, (probabilities[index] * order.length) / rank);
    adjusted[index] = smallest;
  }
  return adjusted;
}

/** Binary neighborhood with the focal cell included. Missing cells are outside the study. */
export function analyzeLattice(grid: PointGrid, values: Float64Array, diagonal = true) {
  const {width, height, size} = grid;
  const {count, center, deviation} = getMoments(values);
  const scores = new Float64Array(size).fill(NaN);
  const probabilities = new Float64Array(size).fill(NaN);
  const neighbors = new Uint8Array(size);
  for (let index = 0; index < size; index++) {
    if (!Number.isFinite(values[index])) continue;
    const row = Math.floor(index / width);
    const column = index % width;
    let total = 0;
    let weight = 0;
    for (
      let vertical = Math.max(0, row - 1);
      vertical <= Math.min(row + 1, height - 1);
      vertical++
    ) {
      for (
        let horizontal = Math.max(0, column - 1);
        horizontal <= Math.min(column + 1, width - 1);
        horizontal++
      ) {
        if (!diagonal && vertical !== row && horizontal !== column) continue;
        const value = values[vertical * width + horizontal];
        if (!Number.isFinite(value)) continue;
        total += center(value);
        weight++;
      }
    }
    neighbors[index] = weight - 1;
    if (deviation > 0 && weight > 1 && weight < count) {
      scores[index] = total / (deviation * Math.sqrt((weight * (count - weight)) / (count - 1)));
      probabilities[index] = twoSidedProbability(scores[index]);
    }
  }
  return {scores, probabilities, adjusted: adjustProbabilities(probabilities), neighbors};
}

const finite = (value: number) => (Number.isFinite(value) ? value : null);

export function analyzePointHotspots(run: ToolRun) {
  run.signal.throwIfAborted();
  const {values} = run;
  const field = String(values['weight'] || '');
  const {observations, skipped} = collectObservations(run.layer, run.rows, {field});
  const grid = createPointGrid(observations, Number(values['resolution']));
  const {counts, sums} = binPoints(observations, grid);
  const diagonal = values['criterion'] !== 'rook';
  const {scores, probabilities, adjusted, neighbors} = analyzeLattice(grid, sums, diagonal);
  if (!scores.some(Number.isFinite)) throw new Error('Include more cells and varying totals.');
  const result = gridResult(
    grid,
    run,
    'Point hot spots',
    'Gi* z-score',
    [
      'Getis–Ord Gi* over the observed extent, empty cells included',
      field ? 'Sum of ' + field : 'Event counts',
      skipped + ' skipped',
      (diagonal ? 'Queen' : 'Rook') +
        ' adjacency and self, two-sided normal inference, Benjamini–Hochberg adjustment'
    ].join(' · '),
    index => {
      const probability = adjusted[index];
      const score = scores[index];
      return {
        'Gi* z-score': finite(score),
        'p-value': finite(probabilities[index]),
        'BH adjusted p': finite(probability),
        'Confidence (%)': !Number.isFinite(probability)
          ? null
          : compareWithThreshold(probability, '<=', 0.01)
            ? 99
            : compareWithThreshold(probability, '<=', 0.05)
              ? 95
              : compareWithThreshold(probability, '<=', 0.1)
                ? 90
                : 0,
        'Pattern (BH 5%)': !Number.isFinite(probability)
          ? 'Untested'
          : compareWithThreshold(probability, '>', 0.05)
            ? 'Not significant'
            : score > 0
              ? 'Hot spot'
              : 'Cold spot',
        Count: counts[index],
        Total: sums[index],
        Neighbors: neighbors[index]
      };
    },
    true
  );
  result.summary = [
    {label: 'Occupied cells', value: counts.filter(Boolean).length},
    {label: 'Tested cells', value: scores.filter(Number.isFinite).length},
    {
      label: 'Hot spots at BH 5%',
      value: scores.filter(
        (score, index) => score > 0 && compareWithThreshold(adjusted[index], '<=', 0.05)
      ).length
    },
    {
      label: 'Cold spots at BH 5%',
      value: scores.filter(
        (score, index) => score < 0 && compareWithThreshold(adjusted[index], '<=', 0.05)
      ).length
    }
  ];
  return result;
}

/** Mann–Kendall with tie and continuity corrections. Assumes independent time slices. */
export function getScoreTrend(scores: number[]) {
  const series = scores.filter(Number.isFinite);
  const count = series.length;
  if (count < 8) return {score: NaN, probability: NaN};
  let statistic = 0;
  const ties = new Map<number, number>();
  for (const [index, first] of series.entries()) {
    ties.set(first, (ties.get(first) || 0) + 1);
    for (let other = index + 1; other < count; other++)
      statistic += Math.sign(series[other] - first);
  }
  const term = (size: number) => size * (size - 1) * (2 * size + 5);
  let numerator = term(count);
  for (const size of ties.values()) numerator -= term(size);
  const score = numerator ? (statistic - Math.sign(statistic)) / Math.sqrt(numerator / 18) : 0;
  return {score, probability: twoSidedProbability(score)};
}

function describePattern(states: number[], trend: ReturnType<typeof getScoreTrend>) {
  const valid = states.filter(Number.isFinite);
  const last = states[states.length - 1];
  if (!Number.isFinite(last)) return 'Undetermined';
  for (const direction of [1, -1]) {
    const count = valid.filter(value => value === direction).length;
    const persistent = count >= valid.length * 0.9;
    const type = direction > 0 ? ' hot' : ' cold';
    if (last === direction) {
      if (count === 1) return 'New' + type;
      if (persistent) {
        if (!Number.isFinite(trend.probability)) return 'Undetermined';
        if (compareWithThreshold(trend.probability, '>', 0.05)) return 'Persistent' + type;
        return (trend.score * direction > 0 ? 'Intensifying' : 'Diminishing') + type;
      }
      if (valid.slice(-count).every(value => value === direction)) return 'Consecutive' + type;
      return (valid.includes(-direction) ? 'Oscillating' : 'Sporadic') + type;
    }
    if (!last && persistent) return 'Historical' + type;
  }
  return 'No pattern';
}

export async function emergingHotspots(run: ToolRun) {
  run.signal.throwIfAborted();
  const time = String(run.values['time']);
  const periodCount = Number(run.values['periods']);
  const diagonal = run.values['criterion'] !== 'rook';
  const {observations, skipped, representation} = collectObservations(run.layer, run.rows, {time});
  const dateTime = representation === 'date';
  const [start, end] = getExtent(observations.map(sample => sample.time));
  if (start === end) throw new Error('Select observations spanning multiple periods.');
  const grid = createPointGrid(observations, Number(run.values['resolution']));
  const boundaries = createTimeBoundaries(start, end, periodCount, dateTime);
  const counts = Array.from({length: periodCount}, () => new Float64Array(grid.size));
  const totals = new Uint32Array(grid.size);
  for (const sample of observations) {
    const index = cellIndex(grid, sample.point);
    const period = findTimePeriod(sample.time, boundaries);
    counts[period][index]++;
    totals[index]++;
  }
  const periods: ReturnType<typeof analyzeLattice>[] = [];
  for (const [period, cells] of counts.entries()) {
    if (period % 4 === 0) await yieldPointWork(run, period / periodCount, 'Testing time slices');
    for (let index = 0; index < grid.size; index++) if (!totals[index]) cells[index] = NaN;
    periods.push(analyzeLattice(grid, cells, diagonal));
  }
  if (!periods.some(period => period.scores.some(Number.isFinite)))
    throw new Error('No testable neighbors. Use a coarser grid or include more observations.');
  const format = (value: number) => (dateTime ? new Date(value).toISOString() : String(value));
  const result = gridResult(
    grid,
    run,
    'Emerging hot spots',
    'Hot minus cold periods',
    [
      time,
      format(start) + ' to ' + format(end),
      periodCount + ' equal periods',
      skipped + ' skipped',
      diagonal ? 'Queen adjacency and self' : 'Rook adjacency and self',
      'Ever-occupied cells, Gi* adjusted within each period at 5%',
      'Consecutive patterns use testable periods and require a testable final period',
      'Mann–Kendall at 5% from ≥8 valid periods, no autocorrelation adjustment'
    ].join(' · '),
    index => {
      const scores = periods.map(period => period.scores[index]);
      const states = scores.map((score, period) =>
        !Number.isFinite(score)
          ? NaN
          : compareWithThreshold(periods[period].adjusted[index], '<=', 0.05)
            ? Math.sign(score)
            : 0
      );
      const trend = getScoreTrend(scores);
      const valid = states.filter(Number.isFinite).length;
      const hot = states.filter(value => value > 0).length;
      const cold = states.filter(value => value < 0).length;
      return {
        'Hot minus cold periods': valid ? hot - cold : null,
        Pattern: !totals[index] ? 'Outside study' : describePattern(states, trend),
        Events: totals[index],
        'Tested periods': valid,
        'Hot periods': hot,
        'Cold periods': cold,
        'Trend z-score': finite(trend.score),
        'Trend p-value': finite(trend.probability),
        'Final Gi*': finite(scores[periodCount - 1])
      };
    },
    true
  );
  result.table = periods.map((period, index) => ({
    Period: index + 1,
    Start: format(boundaries[index]),
    End: format(boundaries[index + 1]),
    Events: counts[index].reduce((total, count) => total + (count || 0), 0),
    Tested: period.scores.filter(Number.isFinite).length,
    Hot: period.scores.filter(
      (score, cell) => score > 0 && compareWithThreshold(period.adjusted[cell], '<=', 0.05)
    ).length,
    Cold: period.scores.filter(
      (score, cell) => score < 0 && compareWithThreshold(period.adjusted[cell], '<=', 0.05)
    ).length
  }));
  return result;
}
