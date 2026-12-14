// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUWeightedOverlayParameterValues,
  GPUWeightedOverlay,
  type GPUWeightedOverlayLayerSettings
} from '@luma-contributors/analysis/raster-analysis';
import {getMomentScale} from '../../../statistics/numeric';
import type {MapDataset} from '../../session';
import {asNumber, getColumn} from '../statistics-input';
import type {ToolImplementation, ToolRun} from '../types';
import {bind, checkColumnCapacity, requireColumnDevice, runColumnGraph} from './column-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readFloat32Buffer} from './pack';

const CONTRIBUTOR = 'GPUWeightedOverlay';

export function packSuitability(input: ToolRun) {
  const {layer, rows, values} = input;
  const first = String(values['first']);
  const second = String(values['second']);
  const firstWeight = Number(values['firstWeight']);
  if (first === second) throw new Error('Choose two different criteria.');
  if (!Number.isFinite(firstWeight) || firstWeight < 0 || firstWeight > 100)
    throw new Error('First criterion weight must be between 0 and 100%.');
  if (layer.keys.includes('suitabilityScore'))
    throw new Error('This layer already has a suitabilityScore field. Select the original layer.');

  const columns = [getColumn(input, first), getColumn(input, second)];
  const names = [first, second];
  const weights = [firstWeight, 100 - firstWeight];
  const inverted = [Boolean(values['invertFirst']), Boolean(values['invertSecond'])];
  const minima = [Infinity, Infinity];
  const maxima = [-Infinity, -Infinity];
  const stack = new Float32Array(rows.length * 2).fill(NaN);
  const completeRows: number[] = [];
  for (const [index, row] of rows.entries()) {
    const firstValue = columns[0][row];
    const secondValue = columns[1][row];
    if (!Number.isFinite(firstValue) || !Number.isFinite(secondValue)) continue;
    completeRows.push(index);
    minima[0] = Math.min(minima[0], firstValue);
    minima[1] = Math.min(minima[1], secondValue);
    maxima[0] = Math.max(maxima[0], firstValue);
    maxima[1] = Math.max(maxima[1], secondValue);
  }
  if (!completeRows.length) throw new Error('No rows have values for both criteria.');

  const layers: GPUWeightedOverlayLayerSettings[] = columns.map((column, criterion) => {
    const minimum = minima[criterion];
    const maximum = maxima[criterion];
    const weight = weights[criterion];
    if (weight && minimum === maximum)
      throw new Error(`${names[criterion]} has no variation in complete rows.`);
    // Change input units before upload so close values at large offsets keep
    // their spacing. The contributor applies the ramp, inversion and weights.
    const scale = getMomentScale(minimum, maximum);
    const origin = minimum / scale;
    for (const index of completeRows) {
      stack[criterion * rows.length + index] = weight ? column[rows[index]] / scale - origin : 0;
    }
    return {
      weight,
      invert: inverted[criterion],
      inputMinimum: 0,
      inputMaximum: weight ? Math.fround(maximum / scale - origin) : 1
    };
  });

  const criteria = `${firstWeight}% ${first} ${inverted[0] ? '↓' : '↑'} + ${weights[1]}% ${second} ${inverted[1] ? '↓' : '↑'}`;
  return {
    stack,
    parameters: getGPUWeightedOverlayParameterValues({layers, noDataPolicy: 'propagate'}),
    completeCount: completeRows.length,
    criteria
  };
}

export function publishSuitability(
  {layer, rows}: ToolRun,
  {completeCount, criteria}: ReturnType<typeof packSuitability>,
  scores: ArrayLike<number>
): MapDataset {
  return {
    name: `Suitability · ${layer.name}`,
    source: `${layer.name} · ${rows.length.toLocaleString()} features · ${completeCount.toLocaleString()} complete pairs · ${criteria} · min–max · WebGPU (${CONTRIBUTOR})`,
    summary: getPreservedFieldSummary(layer, ['suitabilityScore']),
    style: {
      ...layer.style,
      field: 'suitabilityScore',
      palette: 'Viridis',
      reversed: false,
      method: 'equal'
    },
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {...feature.properties, suitabilityScore: asNumber(scores[index])}
      };
    })
  };
}

export default {
  contributors: [CONTRIBUTOR],
  difference:
    'WebGPU rounds the criteria and weights to float32, so suitability scores can differ slightly.',
  async run(input) {
    const device = requireColumnDevice(input);
    const count = input.rows.length;
    if (!count) throw new Error('Select at least one feature.');
    checkColumnCapacity(device, CONTRIBUTOR, count, 500_000, count * 8, count * 32);
    const packed = packSuitability(input);
    return runColumnGraph(input, 'atlas-suitability', async ({graph, storage, submit}) => {
      const scores = storage('suitability-scores', count);
      graph.add(
        new GPUWeightedOverlay({
          stack: bind(graph, storage('suitability-stack', packed.stack), 'float32'),
          parameters: bind(graph, storage('suitability-parameters', packed.parameters), 'float32'),
          cellCount: count,
          layerCount: 2,
          output: {score: bind(graph, scores, 'float32')}
        })
      );
      await submit();
      return publishSuitability(
        input,
        packed,
        await readFloat32Buffer(scores, input.signal, count)
      );
    });
  }
} satisfies ToolImplementation;
