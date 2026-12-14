// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView
} from '@luma.gl/graph/api';
import {allocate, bind, submitMoranCommands} from '../../../statistics/commands';
import {getResultField} from '../../operations';
import type {MapDataset} from '../../session';
import type {ToolRun} from '../types';
import {asNumber, getColumn} from '../statistics-input';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readFloat32Buffer} from './pack';

export type ColumnGraph = {
  graph: GPUCommandGraph;
  storage: (name: string, data: number | Float32Array | Uint32Array) => Buffer;
  submit: () => Promise<void>;
  checkHostReadback?: (check: () => Promise<void>) => void;
};

export function requireColumnDevice({device, signal}: ToolRun): Device {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('This analysis requires a shared WebGPU device.');
  return device;
}

export function getColumnCapacityIssue(
  device: Device | undefined,
  operation: string,
  count: number,
  maximum: number,
  largestBinding: number,
  estimatedBytes: number,
  quantity = 'rows'
) {
  if (!Number.isSafeInteger(count) || count < 0 || count > maximum)
    return `${operation} exceeds the ${maximum.toLocaleString()} ${quantity} limit. Filter the input or choose the CPU engine.`;
  if (device) {
    const bindingLimit = Math.min(
      device.limits.maxBufferSize,
      device.limits.maxStorageBufferBindingSize
    );
    if (largestBinding > bindingLimit)
      return `${operation} exceeds the ${bindingLimit.toLocaleString()}-byte WebGPU storage binding limit. Filter the input or choose the CPU engine.`;
  }
  if (estimatedBytes > 128 * 1024 * 1024)
    return `${operation} exceeds the 128 MiB WebGPU working budget. Filter the input or choose the CPU engine.`;
  return undefined;
}

export function checkColumnCapacity(
  device: Device,
  operation: string,
  count: number,
  maximum: number,
  largestBinding: number,
  estimatedBytes: number,
  quantity = 'rows'
) {
  const issue = getColumnCapacityIssue(
    device,
    operation,
    count,
    maximum,
    largestBinding,
    estimatedBytes,
    quantity
  );
  if (issue) throw new Error(issue);
}

export async function runColumnGraph(
  input: ToolRun,
  id: string,
  execute: (context: ColumnGraph) => Promise<MapDataset>
) {
  const result = await withColumnGraph(input, id, execute);
  input.progress?.(1, 'WebGPU analysis complete');
  return result;
}

async function withColumnGraph<Result>(
  input: ToolRun,
  id: string,
  execute: (context: ColumnGraph) => Promise<Result>
) {
  const {signal, progress} = input;
  const device = requireColumnDevice(input);
  const graph = new GPUCommandGraph(device, {id});
  const owned: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    progress?.(0, 'Preparing WebGPU analysis');
    signal.throwIfAborted();
    const result = await execute({
      graph,
      storage: (name, data) => allocate(device, owned, name, data),
      async submit() {
        signal.throwIfAborted();
        progress?.(0.35, 'Compiling WebGPU analysis');
        signal.throwIfAborted();
        const executable = await graph.compileAsync();
        compiled = executable;
        if (device.isLost) throw new Error('WebGPU device lost during column analysis.');
        progress?.(0.65, 'Running WebGPU analysis');
        signal.throwIfAborted();
        submitMoranCommands(device, encoder => executable.encode(encoder, {parameters: undefined}));
      }
    });
    signal.throwIfAborted();
    return result;
  } finally {
    compiled?.destroy();
    graph.destroy();
    owned.forEach(buffer => buffer.destroy());
  }
}

export {bind};

export type ColumnView = GPUGraphDataView<'float32'>;
export type ColumnStage = (
  context: ColumnGraph,
  input: ToolRun,
  output: ColumnView,
  previous?: ColumnView
) => void;

export function readColumnObservation(column: readonly number[], row: number) {
  if (!Number.isInteger(row) || row < 0 || row >= column.length)
    throw new Error('Column analysis requires valid feature indices.');
  return column[row];
}

export function packColumnObservations(input: ToolRun) {
  const column = getColumn(input, input.values['field']);
  return Float64Array.from(input.rows, row => readColumnObservation(column, row));
}

/** Only the result columns outlive submission. All staging and graph scratch is temporary. */
export async function submitColumnStages(
  input: ToolRun,
  stages: readonly ColumnStage[] | (() => readonly ColumnStage[]),
  {publishToHost = false}: {publishToHost?: boolean} = {}
) {
  const {rows, signal, progress} = input;
  const device = requireColumnDevice(input);
  if (!rows.length) throw new Error('Select at least one feature.');
  // A partition window's largest single prefix buffer uses 44 bytes per row.
  // The rank plan has two windows plus sort scratch, lookups and result columns.
  checkColumnCapacity(
    device,
    'Column analysis',
    rows.length,
    250_000,
    rows.length * 44,
    rows.length * 384
  );
  const owned: Buffer[] = [];
  function destroy() {
    for (const buffer of owned.splice(0)) buffer.destroy();
  }
  try {
    await withColumnGraph(input, 'atlas-columns', async context => {
      const readbackChecks: (() => Promise<void>)[] = [];
      if (publishToHost) context.checkHostReadback = check => readbackChecks.push(check);
      let previous: ColumnView | undefined;
      const preparedStages = typeof stages === 'function' ? stages() : stages;
      for (const [index, addStage] of preparedStages.entries()) {
        const result = allocate(context.graph.device, owned, 'column-' + index, rows.length);
        const output = bind(context.graph, result, 'float32');
        addStage(context, input, output, previous);
        previous = output;
      }
      await context.submit();
      if (publishToHost) {
        signal.throwIfAborted();
        progress?.(0.8, 'Reading WebGPU columns');
        for (const check of readbackChecks) {
          signal.throwIfAborted();
          await check();
        }
      }
    });
    signal.throwIfAborted();
    if (input.device?.isLost) throw new Error('WebGPU device lost during column analysis.');
    if (!publishToHost) progress?.(1, 'WebGPU column buffers ready');
    signal.throwIfAborted();
    return {outputs: owned.slice(), destroy};
  } catch (error) {
    destroy();
    throw error;
  }
}

/** The toolbox maps its single published column only at the host presentation boundary. */
export async function runPublishedColumn(
  input: ToolRun,
  type: 'rank' | 'standardize',
  stage: ColumnStage,
  contributors?: string
) {
  checkColumnField(input, type);
  const result = await submitColumnStages(input, [stage], {publishToHost: true});
  try {
    const output = await readFloat32Buffer(result.outputs[0], input.signal, input.rows.length);
    if (!output.some(Number.isFinite))
      throw new Error('No defined results. Check missing values and variation.');
    const dataset = publishColumn(input, type, output, undefined, contributors);
    input.progress?.(1, 'WebGPU analysis complete');
    return dataset;
  } finally {
    result.destroy();
  }
}

const columnContributors = {
  rank: 'GPUPartitionWindows + GPUGather + GPURasterArithmetic',
  standardize: 'GPUVariableStandardization',
  lag: 'GPUNeighborSearch + GPUSpatialLag'
};

export function checkColumnField({layer, values}: ToolRun, type: keyof typeof columnContributors) {
  const sourceField = String(values['field']);
  const field = getResultField(
    type === 'lag'
      ? {type, field: sourceField, meters: Number(values['meters'])}
      : {type, field: sourceField}
  );
  if (layer.keys.includes(field)) throw new Error(`Field already exists: ${field}`);
  return field;
}

export function publishColumn(
  input: ToolRun,
  type: 'rank' | 'standardize' | 'lag',
  output: ArrayLike<number>,
  spatialWeights?: MapDataset['spatialWeights'],
  contributors = columnContributors[type]
): MapDataset {
  const {layer, rows} = input;
  const field = checkColumnField(input, type);
  return {
    name: field,
    source: `${layer.name} · ${rows.length.toLocaleString()} features · WebGPU (${contributors})`,
    // Rank values are exact half-integers, but the stored column still uses
    // float32 threshold comparisons, as in resident materialization.
    summary: getPreservedFieldSummary(layer, [field]),
    spatialWeights,
    style: {
      ...layer.style,
      field,
      ...(type === 'standardize' && {
        method: 'symmetric',
        palette: 'Diverging'
      })
    },
    features: rows.map((row, index) => {
      const feature = layer.features[row];
      return {
        ...feature,
        properties: {...feature.properties, [field]: asNumber(output[index])}
      };
    })
  };
}
