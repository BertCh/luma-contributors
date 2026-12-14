// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView
} from '@luma.gl/graph/api';
import {getGPUGridIndexMaximumCellCount} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {allocate, submitMoranCommands} from '../../../statistics/commands';
import type {ToolRun} from '../types';

const GRAPH_BYTE_BUDGET = 64 * 1024 ** 2;

export function requirePointDevice({device, signal}: ToolRun, operation: string): Device {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(`${operation} requires a live shared WebGPU device.`);
  return device;
}

export function validatePointGraphCapacity(
  device: Device,
  operation: string,
  indexCells: number,
  largestBinding: number,
  estimatedBytes: number
) {
  const cellLimit = getGPUGridIndexMaximumCellCount(device);
  if (indexCells > cellLimit)
    throw new Error(
      `${operation} index grid exceeds the ${cellLimit} cell limit. Choose CPU or filter the selection.`
    );
  const bindingLimit = Math.min(
    device.limits.maxBufferSize,
    device.limits.maxStorageBufferBindingSize
  );
  if (largestBinding > bindingLimit)
    throw new Error(
      `${operation} exceeds the ${bindingLimit} byte storage binding limit. Choose CPU or filter the selection.`
    );
  if (estimatedBytes > GRAPH_BYTE_BUDGET)
    throw new Error(
      `${operation} exceeds the 64 MiB graph budget. Choose CPU or filter the selection.`
    );
}

const WORDS_PER_ROW = {float32: 1, float32x2: 2, float32x4: 4, uint32: 1} as const;

type PointGraph = {
  graph: GPUCommandGraph;
  storage: <Format extends keyof typeof WORDS_PER_ROW>(
    id: string,
    format: Format,
    data: number | Float32Array | Uint32Array
  ) => {buffer: ReturnType<typeof allocate>; view: GPUGraphDataView<Format>};
};

export async function runPointGraph<Outputs, Result>(
  device: Device,
  signal: AbortSignal,
  id: string,
  build: (context: PointGraph) => Outputs,
  read: (outputs: Outputs) => Promise<Result>
) {
  signal.throwIfAborted();
  const graph = new GPUCommandGraph(device, {id});
  const owned: ReturnType<typeof allocate>[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const outputs = build({
      graph,
      storage(name, format, data) {
        const buffer = allocate(device, owned, name, data);
        const {id: bufferId, byteLength, usage} = buffer;
        const resource = graph.importBuffer({id: bufferId, byteLength, usage}, buffer);
        const view = graph.createDataView(resource, {
          format,
          length: byteLength / (4 * WORDS_PER_ROW[format])
        });
        return {buffer, view};
      }
    });
    compiled = await graph.compileAsync();
    signal.throwIfAborted();
    if (device.isLost) throw new Error('The shared WebGPU device was lost.');
    const executable = compiled;
    submitMoranCommands(device, encoder => executable.encode(encoder, {parameters: undefined}));
    return await read(outputs);
  } finally {
    compiled?.destroy();
    graph.destroy();
    for (const buffer of owned) buffer.destroy();
  }
}
