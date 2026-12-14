// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {type CommandPipelineContext, defineCommandPipeline} from '../../../core/command-graph';
import {bind} from '../../../statistics/commands';
import type {MapLayer} from '../../session';
import type {ToolInput, ToolRun, ToolValues} from '../types';
import {createWorkflowBudget} from '../workflow-model';

const BYTE_BUDGET = 128 * 1024 ** 2;

export type PreflightInput = ToolInput & {values: ToolValues} & Partial<
    Pick<ToolRun, 'engine' | 'signal' | 'device'>
  >;

/** The dispatcher reuses normalized settings and can combine the run and device abort signals. */
export function createExecutionPreflight<Plan>(prepare: (input: PreflightInput) => Plan) {
  const prepared = new WeakMap<ToolValues, {input: PreflightInput; plan: Plan}>();
  return {
    supports(input: PreflightInput) {
      input.signal?.throwIfAborted();
      try {
        const plan = prepare(input);
        if (input.signal) prepared.set(input.values, {input, plan});
        return true;
      } catch (error) {
        if (input.signal) prepared.delete(input.values);
        input.signal?.throwIfAborted();
        if (input.engine === 'WebGPU') throw error;
        return false;
      }
    },
    take(input: ToolRun) {
      const saved = prepared.get(input.values);
      if (
        saved?.input.rows === input.rows &&
        saved.input.layer === input.layer &&
        saved.input.layers === input.layers
      ) {
        prepared.delete(input.values);
        return saved.plan;
      }
      return prepare(input);
    }
  };
}

export function checkOutputBudget(
  input: ToolRun,
  rowCount: number,
  addedFields: number,
  inherited?: {layer: MapLayer; rows?: readonly number[]}
) {
  if (!input.outputLimits) return;
  const budget = createWorkflowBudget(input.outputLimits);
  const countCells = (fields: number) => rowCount * (1 + 2 * (fields + addedFields));
  const layer = inherited?.layer;
  const rows = inherited?.rows;
  budget.check(
    rowCount,
    countCells(layer?.keys.length ?? 0),
    layer &&
      rows &&
      (() => {
        const fields = new Set<string>();
        for (const row of rows) {
          for (const key of Object.keys(layer.features[row].properties)) fields.add(key);
        }
        return countCells(fields.size);
      })
  );
}

export function requireGpu(input: ToolRun, operation: string) {
  input.signal.throwIfAborted();
  const {device} = input;
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(operation + ' requires a live WebGPU device. Choose CPU if unavailable.');
  return device;
}

export function checkCapacity(operation: string, dimension: string, count: number, limit: number) {
  if (!Number.isSafeInteger(count) || count < 0 || count > limit)
    throw new RangeError(
      `${operation} exceeds its ${limit.toLocaleString()} ${dimension} limit. Filter the input or choose CPU.`
    );
}

export function checkMemory(
  device: Device | undefined,
  operation: string,
  largestBinding: number,
  estimatedBytes: number
) {
  if (device?.type === 'webgpu')
    checkCapacity(
      operation,
      'bytes per GPU binding',
      largestBinding,
      Math.min(device.limits.maxBufferSize, device.limits.maxStorageBufferBindingSize)
    );
  checkCapacity(operation, 'estimated GPU bytes', estimatedBytes, BYTE_BUDGET);
}

const allRows = new WeakMap<MapLayer['features'], readonly number[]>();

export function getAllRows(input: ToolInput, layer: MapLayer): ToolInput {
  let rows = allRows.get(layer.features);
  if (!rows) {
    rows = layer.features.map((_, row) => row);
    allRows.set(layer.features, rows);
  }
  return {
    layer,
    kind: layer.kind,
    layers: input.layers,
    rows
  };
}

export function bindStorage<Format extends 'uint32' | 'float32' | 'float32x2'>(
  {graph, device, own}: CommandPipelineContext,
  id: string,
  format: Format,
  source: number | Uint32Array | Float32Array
) {
  const buffer = own(
    device.createBuffer({
      id,
      usage: Buffer.STORAGE | (typeof source === 'number' ? Buffer.COPY_SRC : Buffer.COPY_DST),
      ...(typeof source === 'number'
        ? {byteLength: source * (format === 'float32x2' ? 8 : 4)}
        : {data: source})
    })
  );
  return {buffer, view: bind(graph, buffer, format)};
}

export async function runGraph<Outputs extends object, Result>(
  input: ToolRun,
  device: Device,
  id: string,
  build: (context: CommandPipelineContext) => Outputs,
  read: (outputs: Readonly<Outputs>) => Promise<Result>
) {
  input.signal.throwIfAborted();
  const pipeline = defineCommandPipeline({
    id,
    build: context => {
      context.own(context.graph);
      return {outputs: build(context), bind: () => ({parameters: undefined})};
    }
  });
  const session = await pipeline.create(device, undefined);
  try {
    input.signal.throwIfAborted();
    const result = await read(session.run(undefined).outputs);
    input.signal.throwIfAborted();
    if (device.isLost) throw new Error(id + ' lost the WebGPU device during analysis.');
    return result;
  } finally {
    session.destroy();
  }
}
