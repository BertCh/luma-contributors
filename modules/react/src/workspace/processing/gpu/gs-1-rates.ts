// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {getGPUVectorBuffer, GPUGraph, GPUVector, gpuExpression} from '@luma.gl/graph/api';
import {
  GPUEmpiricalBayesRates,
  GPU_EMPIRICAL_BAYES_SUMMARY
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {formatNumber, getColumn, getRateFields} from '../statistics-input';
import type {ToolRun} from '../types';
import {bind, checkColumnCapacity, requireColumnDevice, runColumnGraph} from './column-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {checkStatusWord, packNumericColumn, readFloat32Buffer, readUint32Buffer} from './pack';

const RATE_SUMMARY = GPU_EMPIRICAL_BAYES_SUMMARY;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
const FLOAT32_COLUMN = {type: 'vector', format: 'float32'} as const;

function rejectRateRange() {
  throw new Error(
    'Rate inputs or outputs exceed the WebGPU float32 range. Change units or choose the CPU engine.'
  );
}

export function packRatePairs(input: ToolRun) {
  const {rows, values} = input;
  if (values['cases'] === values['population'])
    throw new Error('Choose different event and population fields.');
  const eventColumn = getColumn(input, values['cases']);
  const populationColumn = getColumn(input, values['population']);
  const selected = [];
  const resultIndices = new Int32Array(rows.length).fill(-1);
  let hasEvents = false;
  for (const [index, row] of rows.entries()) {
    const events = eventColumn[row];
    const population = populationColumn[row];
    if (!Number.isFinite(events) || !Number.isFinite(population)) continue;
    if (events < 0 || population < 0)
      throw new Error('Events and populations must be nonnegative.');
    if (population === 0) continue;
    if (
      Math.fround(population) < MINIMUM_NORMAL_FLOAT32 ||
      (events > 0 && Math.fround(events) < MINIMUM_NORMAL_FLOAT32)
    )
      rejectRateRange();
    hasEvents ||= events > 0;
    resultIndices[index] = selected.length;
    selected.push(row);
  }
  if (selected.length < 2)
    throw new Error('Include at least 2 complete pairs with positive population.');
  if (!hasEvents) throw new Error('Include at least one event in a populated area.');
  const packedInput = {...input, rows: selected};
  try {
    return {
      events: packNumericColumn(packedInput, values['cases']).values,
      populations: packNumericColumn(packedInput, values['population']).values,
      resultIndices
    };
  } catch (error) {
    if (error instanceof Error)
      throw new Error(error.message + ' Choose the CPU engine.', {cause: error});
    throw error;
  }
}

type RateReadback = {
  expected: Float32Array;
  risk: Float32Array;
  raw: Float32Array;
  smoothed: Float32Array;
  weight: Float32Array;
  count: number;
  pooled: number;
  prior: number;
};

export function publishRates(
  {layer, rows, values}: ToolRun,
  excess: boolean,
  resultIndices: Int32Array,
  {expected, risk, raw, smoothed, weight, count, pooled, prior}: RateReadback
) {
  const fields = getRateFields(values);
  const [expectedField, riskField, rawField, smoothedField, weightField] = fields;
  const scale = Number(values['scale'] ?? 1000);
  const scaledPooled = Math.fround(pooled * Math.fround(scale));
  if (!(scaledPooled > 0) || !Number.isFinite(scaledPooled)) rejectRateRange();
  const features = rows.map((row, index) => {
    const feature = layer.features[row];
    const resultIndex = resultIndices[index];
    const included = resultIndex >= 0;
    if (
      included &&
      (!Number.isFinite(expected[resultIndex]) ||
        !(expected[resultIndex] > 0) ||
        !Number.isFinite(risk[resultIndex]) ||
        !Number.isFinite(raw[resultIndex]) ||
        !Number.isFinite(smoothed[resultIndex]) ||
        !Number.isFinite(weight[resultIndex]))
    )
      rejectRateRange();
    return {
      ...feature,
      properties: {
        ...feature.properties,
        [expectedField]: included ? expected[resultIndex] : null,
        [riskField]: included ? risk[resultIndex] : null,
        [rawField]: included ? raw[resultIndex] : null,
        [smoothedField]: included ? smoothed[resultIndex] : null,
        [weightField]: included ? weight[resultIndex] : null
      }
    };
  });
  return {
    name: (excess ? 'Excess risk' : 'Smoothed rates') + ' · ' + values['cases'],
    source:
      layer.name +
      ' · ' +
      values['cases'] +
      ' / ' +
      values['population'] +
      '. Global empirical Bayes with a clamped prior. WebGPU (GPUEmpiricalBayesRates, gpuExpression).',
    features,
    style: {
      field: excess ? riskField : smoothedField,
      method: 'quantile',
      palette: 'Ember'
    } as const,
    summary: [
      {label: 'Valid pairs', value: count},
      {label: 'Excluded', value: rows.length - count},
      {label: 'Pooled per ' + scale, value: formatNumber(scaledPooled)},
      {label: 'Prior variance', value: formatNumber(prior)},
      ...(getPreservedFieldSummary(layer, fields) ?? [])
    ]
  };
}

/** The contributor supplies the pooled moments; the graph applies them to the remaining fields. */
export function createRateFieldProgram() {
  const program = new GPUGraph({id: 'atlas-rate-fields'});
  const scalar = {type: 'scalar', format: 'float32'} as const;
  program.addInput('populations', FLOAT32_COLUMN);
  program.addInput('rawRates', FLOAT32_COLUMN);
  program.addInput('smoothedRates', FLOAT32_COLUMN);
  program.addInput('pooled', scalar);
  program.addInput('prior', scalar);
  program.addInput('scale', scalar);
  program.add(gpuExpression, {output: 'expected', expression: 'populations * pooled'});
  program.add(gpuExpression, {
    output: 'weight',
    expression: 'select(prior > float32(0), prior / (prior + pooled / populations), float32(0))'
  });
  program.add(gpuExpression, {output: 'raw', expression: 'rawRates * scale'});
  program.add(gpuExpression, {output: 'smoothed', expression: 'smoothedRates * scale'});
  return program;
}

async function deriveRateFields(
  input: ToolRun,
  device: Device,
  length: number,
  populationBuffer: Buffer,
  rawBuffer: Buffer,
  smoothedBuffer: Buffer,
  pooled: number,
  prior: number,
  scale: number
) {
  const {signal, progress} = input;
  progress?.(0.8, 'Computing expected events and rate fields on WebGPU');
  signal.throwIfAborted();
  const wrappers: GPUVector[] = [];
  const borrow = (name: string, buffer: Buffer) => {
    const vector = new GPUVector({
      type: 'buffer',
      name,
      buffer,
      length,
      format: 'float32',
      ownsBuffer: false
    });
    wrappers.push(vector);
    return vector;
  };
  const compiled = createRateFieldProgram().compile(device, {
    outputs: {
      expected: FLOAT32_COLUMN,
      weight: FLOAT32_COLUMN,
      raw: FLOAT32_COLUMN,
      smoothed: FLOAT32_COLUMN
    }
  });
  try {
    const inputs = {
      pooled,
      prior,
      scale,
      populations: borrow('populations', populationBuffer),
      rawRates: borrow('rawRates', rawBuffer),
      smoothedRates: borrow('smoothedRates', smoothedBuffer)
    };
    signal.throwIfAborted();
    const output = await compiled.run({inputs});
    try {
      const [expected, weight, raw, smoothed] = await Promise.all(
        [output.expected, output.weight, output.raw, output.smoothed].map(vector =>
          readFloat32Buffer(getGPUVectorBuffer(vector), signal, length)
        )
      );
      return {expected, weight, raw, smoothed};
    } finally {
      Object.values(output).forEach(vector => vector.destroy());
    }
  } finally {
    compiled.destroy();
    wrappers.forEach(vector => vector.destroy());
  }
}

export async function runRates(input: ToolRun, excess: boolean) {
  const device = requireColumnDevice(input);
  const {rows, signal, values} = input;
  const scale = Math.fround(Number(values['scale'] ?? 1000));
  if (!(scale >= MINIMUM_NORMAL_FLOAT32) || !Number.isFinite(scale)) rejectRateRange();
  checkColumnCapacity(
    device,
    'Rate mapping',
    rows.length,
    250_000,
    rows.length * 4,
    rows.length * 128
  );
  const {events, populations, resultIndices} = packRatePairs(input);
  return runColumnGraph(
    input,
    excess ? 'atlas-excess-risk' : 'atlas-smoothed-rates',
    async ({graph, storage, submit}) => {
      const rawBuffer = storage('raw-rates', events.length);
      const smoothedBuffer = storage('smoothed-rates', events.length);
      const riskBuffer = storage('excess-risk', events.length);
      const summaryBuffer = storage('summary', RATE_SUMMARY.length);
      const invalidBuffer = storage('invalid', 1);
      const countBuffer = storage('count', 1);
      const populationBuffer = storage('populations', populations);
      graph.add(
        new GPUEmpiricalBayesRates({
          events: bind(graph, storage('events', events), 'float32'),
          populations: bind(graph, populationBuffer, 'float32'),
          clampPriorVariance: true,
          output: {
            rawRates: bind(graph, rawBuffer, 'float32'),
            smoothedRates: bind(graph, smoothedBuffer, 'float32'),
            excessRisk: bind(graph, riskBuffer, 'float32'),
            summary: bind(graph, summaryBuffer, 'float32'),
            includedCount: bind(graph, countBuffer, 'uint32'),
            status: {invalidCount: bind(graph, invalidBuffer, 'uint32')}
          }
        })
      );
      await submit();
      const [summary, invalid, counts, risk] = await Promise.all([
        readFloat32Buffer(summaryBuffer, signal, RATE_SUMMARY.length),
        readUint32Buffer(invalidBuffer, signal, 1),
        readUint32Buffer(countBuffer, signal, 1),
        readFloat32Buffer(riskBuffer, signal, events.length)
      ]);
      checkStatusWord(invalid, 'GPUEmpiricalBayesRates invalid rows');
      const count = counts[0];
      const pooled = summary[RATE_SUMMARY.pooledRate];
      const prior = summary[RATE_SUMMARY.clampedPriorVariance];
      if (
        count !== events.length ||
        !(pooled >= MINIMUM_NORMAL_FLOAT32) ||
        !Number.isFinite(pooled) ||
        !Number.isFinite(prior) ||
        !Number.isFinite(summary[RATE_SUMMARY.eventSum]) ||
        !Number.isFinite(summary[RATE_SUMMARY.populationSum]) ||
        !Number.isFinite(summary[RATE_SUMMARY.weightedRateVariance])
      )
        rejectRateRange();
      const fields = await deriveRateFields(
        input,
        device,
        events.length,
        populationBuffer,
        rawBuffer,
        smoothedBuffer,
        pooled,
        prior,
        scale
      );
      return publishRates(input, excess, resultIndices, {...fields, risk, count, pooled, prior});
    }
  );
}
