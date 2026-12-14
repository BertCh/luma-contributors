// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView
} from '@luma.gl/graph/api';
import {allocate, submitMoranCommands} from '../../../statistics/commands';
import type {MapLayer} from '../../session';
import type {ToolRun} from '../types';
import {createWorkflowBudget, measureWorkflowOutput} from '../workflow-model';

export const MAXIMUM_MOTION_ROWS = 250_000;
const WORKING_BYTE_LIMIT = 128 * 1024 ** 2;

export function checkMotionOutput(
  outputLimits: ToolRun['outputLimits'],
  layer: MapLayer,
  count: number,
  keys: string[],
  getExactKeys?: () => string[]
) {
  if (!outputLimits || !count) return;
  const measure = (keys: string[]) =>
    measureWorkflowOutput({...layer, count, keys, table: undefined});
  const {rows, cells} = measure(keys);
  createWorkflowBudget(outputLimits).check(
    rows,
    cells,
    getExactKeys && (() => measure(getExactKeys()).cells)
  );
}

export function requireMotionDevice({device, signal}: ToolRun, tool: string) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(`${tool} requires a live shared WebGPU device.`);
  return device;
}

export function checkMotionCapacity(
  limits: Pick<Device['limits'], 'maxBufferSize' | 'maxStorageBufferBindingSize'>,
  operation: string,
  quantity: string,
  count: number,
  limit: number,
  largestBinding: number,
  workingBytes: number
) {
  if (!Number.isSafeInteger(count) || count < 0 || count > limit)
    throw new RangeError(
      `${operation} exceeds the ${limit} ${quantity} limit. Filter the input or choose the CPU engine.`
    );
  const bindingLimit = Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize);
  if (largestBinding > bindingLimit)
    throw new RangeError(
      `${operation} exceeds the ${bindingLimit}-byte WebGPU storage binding limit. Choose the CPU engine.`
    );
  if (workingBytes > WORKING_BYTE_LIMIT)
    throw new RangeError(
      `${operation} exceeds the 128 MiB WebGPU working budget. Filter the input or choose the CPU engine.`
    );
}

export type MotionGraph = {
  graph: GPUCommandGraph;
  storage: <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    data: number | Float32Array | Uint32Array
  ) => {view: GPUGraphDataView<Format>; buffer: Buffer};
  submit: () => Promise<void>;
};

export async function runMotionGraph<Result>(
  device: Device,
  signal: AbortSignal,
  name: string,
  run: (context: MotionGraph) => Promise<Result>
) {
  signal.throwIfAborted();
  const graph = new GPUCommandGraph(device, {id: name});
  const owned: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    return await run({
      graph,
      storage(id, format, data) {
        const words = format.endsWith('x2') ? 2 : 1;
        const length = typeof data === 'number' ? data : data.length / words;
        const buffer = allocate(
          device,
          owned,
          id,
          typeof data === 'number' ? Math.max(1, length * words) : data
        );
        const handle = graph.importBuffer(
          {id, byteLength: buffer.byteLength, usage: buffer.usage},
          buffer
        );
        return {view: graph.createDataView(handle, {format, length}), buffer};
      },
      async submit() {
        signal.throwIfAborted();
        compiled ??= await graph.compileAsync();
        const executable = compiled;
        signal.throwIfAborted();
        if (device.isLost) throw new Error('The shared WebGPU device was lost.');
        submitMoranCommands(device, encoder => executable.encode(encoder, {parameters: undefined}));
      }
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      try {
        graph.destroy();
      } finally {
        for (const buffer of owned) buffer.destroy();
      }
    }
  }
}
