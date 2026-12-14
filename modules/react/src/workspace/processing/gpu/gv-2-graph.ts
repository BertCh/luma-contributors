// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphBufferDescriptor,
  type GPUGraphDataView
} from '@luma.gl/graph/api';
import {orientation} from '../../../map/projection';
import {allocate, submitMoranCommands} from '../../../statistics/commands';
import type {ToolInput, ToolRun} from '../types';
import {checkGeometryCapacity, getFeatureRowIssue, samePlanarPosition} from './gv-2-limits';

export function getVectorDevice({device, signal}: ToolRun, operation: string) {
  signal.throwIfAborted();
  if (!device || device.type !== 'webgpu' || device.isLost)
    throw new Error(operation + ' requires a live shared WebGPU device.');
  return device;
}

export function getSelectedFeatures(input: ToolInput, emptyMessage: string) {
  if (!input.rows.length) throw new Error(emptyMessage);
  const issue = getFeatureRowIssue(input.rows.length);
  if (issue) throw new RangeError(issue);
  return input.rows.map(row => {
    const feature = input.layer.features[row];
    if (!feature) throw new Error('Unknown row: ' + row);
    return feature;
  });
}

export function getPlanarTurn(
  first: readonly number[],
  second: readonly number[],
  third: readonly number[]
) {
  return orientation([first[0], first[1]], [second[0], second[1]], [third[0], third[1]]);
}

export function hasNoncollinearVertices(vertices: readonly number[][]) {
  const first = vertices[0];
  if (vertices.length < 3) return false;
  const second = vertices.find(vertex => !samePlanarPosition(first, vertex));
  return (
    second !== undefined &&
    vertices.some(vertex => Math.abs(getPlanarTurn(first, second, vertex)) === 1)
  );
}

export type VectorGraphResources = {
  graph: GPUCommandGraph;
  storage: <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    data: number | Float32Array | Uint32Array
  ) => {buffer: Buffer; view: GPUGraphDataView<Format>};
  submit: () => Promise<void>;
};

class BudgetedVectorGraph extends GPUCommandGraph {
  transientBytes = 0;

  override createTransientBuffer(descriptor: GPUGraphBufferDescriptor) {
    const handle = super.createTransientBuffer(descriptor);
    this.transientBytes += handle.byteLength;
    return handle;
  }
}

export async function runVectorGraph<Result>(
  device: Device,
  signal: AbortSignal,
  id: string,
  execute: (resources: VectorGraphResources) => Promise<Result>,
  budgetOperation?: string
) {
  signal.throwIfAborted();
  const graph = budgetOperation
    ? new BudgetedVectorGraph(device, {id})
    : new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const result = await execute({
      graph,
      storage(name, format, data) {
        const buffer = allocate(device, buffers, id + '-' + name, data);
        const {id: bufferId, byteLength, usage} = buffer;
        const handle = graph.importBuffer({id: bufferId, byteLength, usage}, buffer);
        const width = format === 'float32x4' ? 16 : format === 'float32x2' ? 8 : 4;
        return {buffer, view: graph.createDataView(handle, {format, length: byteLength / width})};
      },
      async submit() {
        signal.throwIfAborted();
        if (budgetOperation && graph instanceof BudgetedVectorGraph) {
          const callerBytes = buffers.reduce((sum, buffer) => sum + buffer.byteLength, 0);
          const stagingBytes = buffers.reduce(
            (maximum, buffer) => Math.max(maximum, buffer.byteLength),
            0
          );
          // Summing the logical transients bounds the physical allocations regardless of reuse.
          checkGeometryCapacity(
            budgetOperation,
            device.limits,
            stagingBytes,
            callerBytes + stagingBytes + graph.transientBytes
          );
        }
        compiled = await graph.compileAsync();
        signal.throwIfAborted();
        const commands = compiled;
        submitMoranCommands(device, encoder => commands.encode(encoder, {parameters: undefined}));
      }
    });
    signal.throwIfAborted();
    if (device.isLost) throw new Error('The shared WebGPU device was lost during ' + id + '.');
    return result;
  } finally {
    try {
      compiled?.destroy();
    } finally {
      try {
        graph.destroy();
      } finally {
        for (const buffer of buffers) buffer.destroy();
      }
    }
  }
}
