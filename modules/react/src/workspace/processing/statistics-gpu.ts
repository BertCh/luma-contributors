// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {acquireSharedDevice} from './gpu/device';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import type {Device} from '@luma.gl/core/api';
import {packMapPolygons} from '../../map/polygons';
import {CLUSTER_LABELS, classifyHotSpot, classifySignificance} from '../../statistics/colors';
import type {GlobalSpatialMeasure} from '../../statistics/global';
import type {PolygonDataset} from '../../statistics/types';
import type {MapFeature} from '../../map/features';
import type {MapDataset} from '../session';
import {
  asNumber,
  checkVariable,
  formatNumber,
  getCriterion,
  getLocalPatternField,
  getPermutations,
  getRateFields,
  packObservations
} from './statistics-input';
import type {ToolRun} from './types';

export type SpatialTest = 'local' | 'hot' | 'global' | 'rate';

export async function runSpatialTest(input: ToolRun, test: SpatialTest): Promise<MapDataset> {
  const {layer, rows, values, signal, progress, device: borrowedDevice} = input;
  signal.throwIfAborted();
  const features = rows.map(row => layer.features[row]);
  const field = test === 'rate' ? getRateFields(values)[3] : String(values['field']);
  const baseObservations = test === 'rate' ? undefined : packObservations(input, field);
  if (baseObservations) {
    const issue = checkVariable(
      baseObservations,
      test === 'global' ? 4 : 5,
      test === 'hot' && getPermutations(values, 999) > 0
    );
    if (issue) throw new Error(issue);
  }
  const data = packMapPolygons(features);
  signal.throwIfAborted();
  if (test !== 'rate') progress?.(0.1, 'Preparing polygon boundaries');
  const {device, release} = borrowedDevice
    ? {device: borrowedDevice, release() {}}
    : await acquireSharedDevice(signal);
  try {
    signal.throwIfAborted();
    const rates = test === 'rate' ? await calculateRatesOnWebGPU(input, device) : undefined;
    const outputFeatures = rates?.features ?? features;
    const observations =
      baseObservations ??
      Float32Array.from(outputFeatures, feature => Number(feature.properties[field] ?? NaN));
    if (rates) {
      const issue = checkVariable(observations, 5);
      if (issue)
        throw new Error('Smoothed rates have too little variation for a cluster test. ' + issue);
    }
    if (test === 'global')
      return await calculateGlobal(input, device, data, observations, features, field);
    const result = await calculateLocal(
      input,
      device,
      data,
      observations,
      outputFeatures,
      field,
      test
    );
    if (rates) {
      result.name = 'Rate clusters · ' + values['cases'];
      result.source = rates.source + ' ' + result.source;
      result.summary = [
        ...(result.summary ?? []),
        ...(rates.summary ?? []).filter(
          item => item.label !== 'float32Fields' && item.label !== 'grid'
        )
      ];
    }
    return result;
  } finally {
    release();
  }
}

async function calculateRatesOnWebGPU(input: ToolRun, device: Device) {
  const {signal, progress} = input;
  const {runRates} = await import('./gpu/gs-1-rates');
  signal.throwIfAborted();
  return runRates(
    {
      ...input,
      device,
      progress: progress && ((fraction, message) => progress(fraction * 0.35, message))
    },
    false
  );
}

async function calculateGlobal(
  input: ToolRun,
  device: Device,
  data: PolygonDataset,
  observations: Float32Array,
  features: readonly MapFeature[],
  field: string
): Promise<MapDataset> {
  const {signal, values, layer, progress} = input;
  const criterion = getCriterion(values);
  const {createGlobalSpatialStatisticsSession} = await import('../../statistics/global');
  signal.throwIfAborted();
  const session = await createGlobalSpatialStatisticsSession(device, data, criterion);
  try {
    signal.throwIfAborted();
    progress?.(0.5, 'Computing Moran and Geary statistics');
    const result = await session.run(observations);
    const summary = await result.readSummary();
    signal.throwIfAborted();
    const {moran, geary, count, islandCount} = summary;
    if (!(count >= 4 && Number.isFinite(moran.statistic) && Number.isFinite(geary.statistic)))
      throw new Error(
        'Include four or more connected observations with different values. Check shared boundaries.'
      );
    const measure = (label: string, test: GlobalSpatialMeasure) => ({
      Test: label,
      Statistic: test.statistic,
      Expected: test.expected,
      'Normal z': asNumber(test.zNormality),
      'Normal p': asNumber(test.pNormality),
      'Randomization z': asNumber(test.zRandomization),
      'Randomization p': asNumber(test.pRandomization)
    });
    return {
      name: 'Global association · ' + field,
      source:
        layer.name +
        ' · ' +
        criterion +
        ' adjacency. Row-standardized weights. Two-sided analytic tests exclude islands and missing values. Global Moran’s I ' +
        formatNumber(moran.statistic) +
        ', Geary’s C ' +
        formatNumber(geary.statistic) +
        '. The map shows ' +
        field +
        '.',
      style: {field},
      summary: [
        {label: 'Moran’s I', value: formatNumber(moran.statistic)},
        {label: 'Geary’s C', value: formatNumber(geary.statistic)},
        {label: 'Included', value: count},
        {label: 'Islands', value: islandCount},
        ...(getPreservedFieldSummary(layer, [
          'Global Moran’s I',
          'Global Geary’s C',
          'Global Moran p (randomization)',
          'Global Geary p (randomization)'
        ]) ?? [])
      ],
      table: [measure('Moran’s I', moran), measure('Geary’s C', geary)],
      features: features.map(feature => ({
        ...feature,
        properties: {
          ...feature.properties,
          'Global Moran’s I': moran.statistic,
          'Global Geary’s C': geary.statistic,
          'Global Moran p (randomization)': asNumber(moran.pRandomization),
          'Global Geary p (randomization)': asNumber(geary.pRandomization)
        }
      }))
    };
  } finally {
    session.destroy();
  }
}

function getBonferroniProbability(probability: number, tested: number, permutations: number) {
  // For fixed draws, the float32 readback still identifies the exact discrete numerator.
  const denominator = permutations + 1;
  const raw = permutations ? Math.round(probability * denominator) / denominator : probability;
  return Math.fround(Math.min(1, raw * tested));
}

async function calculateLocal(
  input: ToolRun,
  device: Device,
  data: PolygonDataset,
  observations: Float32Array,
  features: readonly MapFeature[],
  field: string,
  test: Exclude<SpatialTest, 'global'>
): Promise<MapDataset> {
  const {layer, values, signal, progress} = input;
  const hot = test === 'hot';
  const {createMoranSession, createHotSpotSession} = await import('../../statistics/gpu');
  signal.throwIfAborted();
  const criterion = getCriterion(values);
  const permutations = getPermutations(values, 999);
  const minimum = permutations ? 1 : 4;
  const create = hot ? createHotSpotSession : createMoranSession;
  const session = await create(device, data, criterion, permutations);
  try {
    signal.throwIfAborted();
    progress?.(
      0.4,
      permutations
        ? 'Testing ' + permutations + ' permutations'
        : 'Computing analytic probabilities'
    );
    const result = await session.run(observations);
    signal.throwIfAborted();
    const metric = hot ? 'Gi* z-score' : 'Local Moran’s I';
    const [scores, probabilities, adjusted, counts, quadrants] = await Promise.all(
      [
        'localI' in result ? result.localI : result.zScores,
        result.pValues,
        result.adjustedPValues,
        result.neighborCounts,
        ...('quadrants' in result ? [result.quadrants] : [])
      ].map(async buffer => {
        const bytes = await buffer.readAsync(0, features.length * 4);
        return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      })
    );
    signal.throwIfAborted();
    progress?.(0.85, 'Classifying local patterns');
    let readbackProbabilityCount = 0;
    const observationsByRow = features.map((feature, index) => {
      const offset = index * 4;
      const neighbors = counts.getUint32(offset, true);
      const observed = Number.isFinite(observations[index]);
      const score =
        observed && (!hot || neighbors >= minimum)
          ? asNumber(scores.getFloat32(offset, true))
          : null;
      const readProbability = (view: DataView) => {
        const probability = view.getFloat32(offset, true);
        return probability >= 0 && probability <= 1 ? probability : null;
      };
      const probability = observed && neighbors >= minimum ? readProbability(probabilities) : null;
      if (probability !== null) readbackProbabilityCount++;
      const corrected = probability !== null ? readProbability(adjusted) : null;
      const pattern = quadrants ? CLUSTER_LABELS[quadrants.getUint32(offset, true)] : undefined;
      return {feature, neighbors, score, probability, corrected, pattern};
    });
    // The probability family can include Gi* rows without a finite z-score.
    const probabilityFamilySize = result.testedRowCount ?? readbackProbabilityCount;
    const correction = String(values['correction'] ?? 'BH');
    const alpha = Number(values['alpha'] ?? 0.05);
    const groups = new Map<string, number>();
    const patternField = getLocalPatternField(correction, alpha);
    const computed = observationsByRow.map(
      ({feature, neighbors, score, probability, corrected, pattern}) => {
        const selected =
          correction === 'BH'
            ? corrected
            : probability !== null && correction === 'Bonferroni'
              ? getBonferroniProbability(probability, probabilityFamilySize, permutations)
              : probability;
        const classify = (probability: number | null, threshold: number) => {
          if (hot) return classifyHotSpot(score, probability, threshold);
          if (score === null) return 'Untested';
          const significance = classifySignificance(probability, threshold);
          return significance === 'Significant' ? (pattern ?? 'Untested') : significance;
        };
        const label = classify(selected, alpha);
        groups.set(label, (groups.get(label) ?? 0) + 1);
        return {
          ...feature,
          properties: {
            ...feature.properties,
            [metric]: score,
            'Pattern (BH 5%)': classify(corrected, 0.05),
            [patternField]: label,
            'p-value': probability,
            'BH adjusted p': corrected,
            'Selected p': selected,
            Neighbors: neighbors
          }
        };
      }
    );
    const untested = groups.get('Untested') ?? 0;
    const tested = features.length - untested;
    if (!tested)
      throw new Error(
        'No testable areas. Check shared boundaries, variation among connected values, and the minimum of ' +
          minimum +
          ' valid neighbors per area.'
      );
    const method = permutations
      ? permutations + ' conditional permutations, seed 1'
      : 'analytic inference';
    return {
      name: metric + ' · ' + field,
      source:
        layer.name +
        ' · ' +
        criterion +
        ' adjacency, row-standardized. Two-sided ' +
        method +
        '. ' +
        patternField +
        '.',
      features: computed,
      style: {field: metric, palette: 'Diverging', method: 'symmetric'},
      summary: [
        {label: 'Tested', value: tested},
        {label: 'Untested', value: untested},
        {label: 'Correction', value: correction},
        {label: 'Threshold', value: alpha},
        ...(getPreservedFieldSummary(layer, [
          ...(test === 'rate' ? getRateFields(values) : []),
          metric,
          'p-value',
          'BH adjusted p',
          'Selected p'
        ]) ?? [])
      ],
      table: [...groups].map(([label, count]) => ({[patternField]: label, Areas: count}))
    };
  } finally {
    session.destroy();
  }
}
