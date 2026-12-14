// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeMultipleTestingAdjustmentOnCPU,
  getMultipleTestingAdjustedPValues,
  GPU_LOCAL_MORAN_QUADRANT,
  GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {classifyHotSpot, classifySignificance, CLUSTER_LABELS} from '../../../statistics/colors';
import {createSum, getMoments} from '../../../statistics/numeric';
import type {MapDataset} from '../../session';
import {getPreservedFieldSummary} from '../gpu/gv-7-precision';
import {asNumber, getLocalPatternField} from '../statistics-input';
import type {ToolRun} from '../types';
import {createLocalCentering} from './cp-3-centering';
import {getPermutationProbability} from './cp-3-permutations';
import {
  getTwoSidedProbability,
  prepareSpatialInput,
  reportSpatialProgress,
  type SpatialInput
} from './cp-3-spatial-input';

function getMoranQuadrant(centered: number, lag: number) {
  const {HIGH_HIGH, HIGH_LOW, LOW_HIGH, LOW_LOW, NOT_SIGNIFICANT} = GPU_LOCAL_MORAN_QUADRANT;
  if (centered === 0 || lag === 0) return NOT_SIGNIFICANT;
  if (centered > 0) return lag > 0 ? HIGH_HIGH : HIGH_LOW;
  return lag > 0 ? LOW_HIGH : LOW_LOW;
}

function getMoranAnalyticProbability(
  {included, positions, moments}: SpatialInput,
  position: number,
  adjacent: readonly number[],
  focus: number,
  lag: number
) {
  const others = included.length - 1;
  if (focus === 0 || adjacent.length === others) return NaN;
  const spread = (others / adjacent.length - 1) / (others - 1);
  const otherMean = -focus / others;
  const otherVariance = (moments.sumSquares - focus ** 2) / others - otherMean ** 2;
  if (otherVariance > (moments.sumSquares / others) * 1e-12) {
    return getTwoSidedProbability((lag - otherMean) / Math.sqrt(otherVariance * spread));
  }
  // A dominant focal value can erase the variance of the other rows in the subtraction above.
  const donors = included.filter((_, index) => index !== position);
  const donorMoments = getMoments(donors);
  const donorLag = createSum();
  for (const neighbor of adjacent) donorLag.add(donorMoments.center(included[positions[neighbor]]));
  const score = donorLag.value() / adjacent.length / (donorMoments.deviation * Math.sqrt(spread));
  return getTwoSidedProbability(score);
}

function getPermutationWeight(originalDegree: number, activeDegree: number) {
  const originalWeight = Math.fround(1 / originalDegree);
  let activeWeight = 0;
  for (let slot = 0; slot < activeDegree; slot++) {
    activeWeight = Math.fround(activeWeight + originalWeight);
  }
  return Math.fround(originalWeight * Math.fround(1 / activeWeight));
}

export function runLocalSpatialTest(input: ToolRun, test: 'local' | 'hot' | 'rate'): MapDataset {
  const hot = test === 'hot';
  const spatial = prepareSpatialInput(input, test);
  const {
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
    moments
  } = spatial;
  const minimum = permutations ? 1 : 4;
  const metric = hot ? 'Gi* z-score' : 'Local Moran’s I';
  const method = permutations
    ? permutations + ' conditional permutations, seed 1'
    : 'analytic inference';
  const phase = permutations
    ? 'Testing ' + permutations + ' permutations'
    : 'Computing analytic probabilities';
  const scores = new Float64Array(features.length).fill(NaN);
  const rawProbabilities = new Float64Array(features.length).fill(NaN);
  const quadrants = new Uint8Array(features.length);
  const {length: populationSize} = population;
  const hasVariation = moments.sumSquares > 0;
  reportSpatialProgress(input, 0.4, phase);
  const centering = createLocalCentering(spatial);
  const focusedValues = hot
    ? included
    : Float64Array.from(included, (_, position) => centering.focus(position));
  const permutationValues = permutations
    ? Float32Array.from(focusedValues, value => (hot ? value / moments.scale : value))
    : undefined;
  const canPermute = hot ? moments.max > 0 : hasVariation;

  for (const [position, row] of population.entries()) {
    if (position !== 0 && position % 128 === 0) {
      reportSpatialProgress(input, 0.4 + 0.4 * (position / populationSize), phase);
    }
    const adjacent = activeNeighbors[position];
    const degree = degrees[row];
    if (permutations && degree > GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS) {
      throw new Error(
        metric +
          ' permutation test supports up to ' +
          GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS +
          ' active neighbors per row'
      );
    }
    const centeredSum = centering.neighborhood(position, adjacent, hot);
    const focus = focusedValues[position];

    if (hasVariation) {
      if (hot && degree >= minimum) {
        const spread = (populationSize * (1 + 1 / degree) - 4) / (populationSize - 1);
        if (spread > 0) scores[row] = centeredSum / (moments.deviation * Math.sqrt(spread));
      }
      if (!hot) {
        scores[row] =
          focus === 0 || centeredSum === 0
            ? 0
            : (focus * centeredSum * (populationSize - 1)) / moments.sumSquares;
        quadrants[row] = getMoranQuadrant(focus, centeredSum);
      }
    }
    if (permutationValues && canPermute) {
      rawProbabilities[row] = getPermutationProbability({
        row,
        position,
        neighbors: adjacent,
        positions,
        values: permutationValues,
        weight: getPermutationWeight(offsets[row + 1] - offsets[row], degree),
        permutations,
        hot
      });
    } else if (!permutations && degree >= minimum && hasVariation) {
      rawProbabilities[row] = hot
        ? getTwoSidedProbability(scores[row])
        : getMoranAnalyticProbability(spatial, position, adjacent, focus, centeredSum);
    }
  }

  reportSpatialProgress(input, 0.85, 'Classifying local patterns');
  const probabilities = Float32Array.from(rawProbabilities);
  const {adjustedPValues} = computeMultipleTestingAdjustmentOnCPU(
    probabilities,
    'benjamini-hochberg'
  );
  const {layer, values, signal} = input;
  const correction = String(values['correction'] ?? 'BH');
  const alpha = Number(values['alpha'] ?? 0.05);
  // The discrete permutation ratio is exact before its float32 conversion.
  const selected =
    correction === 'Bonferroni'
      ? Float32Array.from(
          getMultipleTestingAdjustedPValues(
            permutations ? rawProbabilities : probabilities,
            'bonferroni'
          )
        )
      : correction === 'BH'
        ? adjustedPValues
        : probabilities;
  const groups = new Map<string, number>();
  const patternField = getLocalPatternField(correction, alpha);
  const computed = features.map((feature, row) => {
    if ((row & 1023) === 0) signal.throwIfAborted();
    const score = asNumber(scores[row]);
    const classify = (probability: number, threshold: number) => {
      if (hot) return classifyHotSpot(score, probability, threshold);
      if (score === null) return 'Untested';
      const significance = classifySignificance(probability, threshold);
      return significance === 'Significant' ? CLUSTER_LABELS[quadrants[row]] : significance;
    };
    const label = classify(selected[row], alpha);
    groups.set(label, (groups.get(label) ?? 0) + 1);
    return {
      ...feature,
      properties: {
        ...feature.properties,
        [metric]: score,
        'Pattern (BH 5%)': classify(adjustedPValues[row], 0.05),
        [patternField]: label,
        'p-value': asNumber(probabilities[row]),
        'BH adjusted p': asNumber(adjustedPValues[row]),
        'Selected p': asNumber(selected[row]),
        Neighbors: degrees[row]
      }
    };
  });
  const untested = groups.get('Untested') ?? 0;
  const tested = features.length - untested;
  if (!tested) {
    throw new Error(
      'No testable areas. Check shared boundaries, variation among connected values, and the minimum of ' +
        minimum +
        ' valid neighbors per area.'
    );
  }
  const source =
    layer.name +
    ' · ' +
    criterion +
    ' adjacency, row-standardized. Two-sided ' +
    method +
    '. ' +
    patternField +
    '.';
  reportSpatialProgress(input, 1, 'Local patterns ready');
  return {
    name: rates ? 'Rate clusters · ' + values['cases'] : metric + ' · ' + field,
    source: rates ? rates.source + ' ' + source : source,
    features: computed,
    style: {field: metric, palette: 'Diverging', method: 'symmetric'},
    summary: [
      {label: 'Tested', value: tested},
      {label: 'Untested', value: untested},
      {label: 'Correction', value: correction},
      {label: 'Threshold', value: alpha},
      ...(rates?.summary ?? []).filter(
        item => item.label !== 'grid' && item.label !== 'float32Fields'
      ),
      ...(getPreservedFieldSummary(layer, ['p-value', 'BH adjusted p', 'Selected p']) ?? [])
    ],
    table: [...groups].map(([label, count]) => ({[patternField]: label, Areas: count}))
  };
}
