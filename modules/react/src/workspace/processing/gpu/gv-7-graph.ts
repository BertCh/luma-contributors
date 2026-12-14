// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {defineCommandPipeline, type CommandPipelineContext} from '../../../core/command-graph';
import {bind} from '../../../statistics/commands';
import type {MapFeature} from '../../../map/features';
import type {MapDataset} from '../../session';
import type {ToolRun} from '../types';
import {createWorkflowBudget} from '../workflow-model';

const MAXIMUM_ROWS = 250_000;
const MAXIMUM_WORKING_BYTES = 128 * 1024 * 1024;
const MAXIMUM_OUTPUT_CELLS = 8_000_000;

export function supportsRowCount(count: number) {
  return Number.isSafeInteger(count) && count >= 0 && count <= MAXIMUM_ROWS;
}

export function requireRowDevice({device, signal}: ToolRun) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error('This tool requires a shared WebGPU device.');
  return device;
}

export function checkRowCapacity(
  device: Pick<Device, 'limits'>,
  operation: string,
  count: number,
  largestBinding: number,
  workingBytes: number,
  quantity = 'rows'
) {
  if (!supportsRowCount(count))
    throw new Error(
      `${operation} exceeds the 250,000 ${quantity} limit. Filter the input or choose CPU.`
    );
  const maximumBinding = Math.min(
    device.limits.maxStorageBufferBindingSize,
    device.limits.maxBufferSize
  );
  if (largestBinding > maximumBinding)
    throw new Error(
      `${operation} exceeds the ${maximumBinding}-byte WebGPU storage binding limit. Choose CPU.`
    );
  if (workingBytes > MAXIMUM_WORKING_BYTES)
    throw new Error(
      `${operation} exceeds the 128 MiB WebGPU working budget. Filter the input or choose CPU.`
    );
}

export function checkResultCells(
  operation: string,
  count: number,
  maximumColumns: number,
  {
    countEmittedColumns,
    outputLimits
  }: {countEmittedColumns?: () => number; outputLimits?: ToolRun['outputLimits']} = {}
) {
  // Publication accounts for each row and both numeric and date projections.
  const cells = count * (1 + 2 * maximumColumns);
  const getExactCells = countEmittedColumns
    ? () => count * (1 + 2 * countEmittedColumns())
    : undefined;
  if (outputLimits) {
    createWorkflowBudget({
      ...outputLimits,
      cells: Math.min(outputLimits.cells ?? MAXIMUM_OUTPUT_CELLS, MAXIMUM_OUTPUT_CELLS)
    }).check(count, cells, getExactCells);
    return;
  }
  if (cells > MAXIMUM_OUTPUT_CELLS && (!getExactCells || getExactCells() > MAXIMUM_OUTPUT_CELLS))
    throw new Error(
      `${operation} exceeds the 8,000,000 output attribute cell limit. Filter the input.`
    );
}

export function addPropertyFields(fields: Set<string>, {properties}: MapFeature) {
  for (const name of Object.keys(properties)) fields.add(name);
}

export function getFeature(layer: ToolRun['layer'], row: number) {
  const feature = layer.features[row];
  if (!feature) throw new Error(`Unknown row: ${row}`);
  return feature;
}

export function countSelectedFields(
  layer: ToolRun['layer'],
  rows: ArrayLike<number>,
  fields = new Set<string>()
) {
  for (let index = 0; index < rows.length; index++)
    addPropertyFields(fields, getFeature(layer, rows[index]));
  return fields.size;
}

export function packRowIds(count: number) {
  return Uint32Array.from({length: count}, (_, row) => row);
}

export function bindRowBuffer<Format extends 'uint32' | 'float32'>(
  {device, graph, own}: CommandPipelineContext,
  id: string,
  format: Format,
  data: Uint32Array | Float32Array | number
) {
  const buffer = own(
    device.createBuffer({
      id,
      usage: Buffer.STORAGE | Buffer.COPY_SRC,
      ...(typeof data === 'number' ? {byteLength: data * 4} : {data})
    })
  );
  return {buffer, view: bind(graph, buffer, format)};
}

export function describeGPU(source: string, contributors: readonly string[]) {
  return `${source} · WebGPU (${contributors.join(' + ')})`;
}

export async function runRowGraph<Outputs extends object>(
  input: ToolRun,
  device: Device,
  id: string,
  build: (context: CommandPipelineContext) => Outputs,
  publish: (outputs: Readonly<Outputs>) => Promise<MapDataset>
) {
  const {signal, progress} = input;
  progress?.(0.2, 'Preparing WebGPU analysis');
  signal.throwIfAborted();
  const pipeline = defineCommandPipeline<void, void, Outputs>({
    id,
    build(context) {
      return {outputs: build(context), bind: () => ({parameters: undefined})};
    }
  });
  const session = await pipeline.create(device, undefined);
  try {
    progress?.(0.6, 'Running WebGPU analysis');
    signal.throwIfAborted();
    const {outputs} = session.run(undefined);
    progress?.(0.8, 'Reading WebGPU results');
    signal.throwIfAborted();
    const dataset = await publish(outputs);
    signal.throwIfAborted();
    progress?.(1, 'WebGPU analysis complete');
    return dataset;
  } finally {
    session.destroy();
  }
}
