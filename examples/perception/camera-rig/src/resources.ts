// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';

const FORMAT_WORDS = {float32: 1, float32x2: 2, float32x3: 3, float32x4: 4, uint32: 1, sint32: 1};
type Format = keyof typeof FORMAT_WORDS;
export type Column<Kind extends Format = Format> = {
  buffer: Buffer;
  format: Kind;
  length: number;
};

export class RigResources {
  private readonly buffers: Buffer[] = [];
  private readonly compiled: CompiledGPUCommandGraph<undefined>[] = [];

  constructor(readonly device: Device) {}

  column<Kind extends Format>(
    id: string,
    format: Kind,
    length: number,
    initial?: Float32Array | Uint32Array
  ): Column<Kind> {
    const buffer = this.device.createBuffer({
      id,
      byteLength: 4 * FORMAT_WORDS[format] * length,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    this.buffers.push(buffer);
    if (initial) buffer.write(initial);
    return {buffer, format, length};
  }

  compile(graph: RigGraph): CompiledGPUCommandGraph<undefined> {
    const compiled = graph.compile();
    this.compiled.push(compiled);
    return compiled;
  }

  destroy(): void {
    for (const graph of this.compiled.splice(0).reverse()) graph.destroy();
    for (const buffer of this.buffers.splice(0).reverse()) buffer.destroy();
  }
}

export class RigGraph extends GPUCommandGraph<undefined> {
  private readonly handles = new Map<Buffer, GraphBufferHandle>();

  view<Kind extends Format>(
    column: Column<Kind>,
    length = column.length,
    firstRow = 0
  ): GraphDataView<Kind> {
    let handle = this.handles.get(column.buffer);
    if (!handle) {
      const {buffer} = column;
      handle = this.importBuffer(
        {id: `rig-buffer-${this.handles.size}`, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      this.handles.set(buffer, handle);
    }
    return this.createDataView(handle, {
      format: column.format,
      length,
      byteOffset: 4 * FORMAT_WORDS[column.format] * firstRow
    });
  }
}

type KernelBinding = readonly [string, GraphDataView, ('write' | 'atomic')?];

export function addRigKernel(
  graph: RigGraph,
  id: string,
  invocationCount: number,
  bindings: readonly KernelBinding[],
  declarations: string,
  body: string
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: 'camera-rig-replay',
      invocationCount,
      declarations,
      body,
      bindings: bindings.map(([name, view, access]) => ({
        name,
        view,
        access: access ? 'read_write' : 'read',
        type:
          access === 'atomic'
            ? 'atomic<u32>'
            : view.format === 'uint32'
              ? 'u32'
              : view.format === 'sint32'
                ? 'i32'
                : 'f32'
      }))
    })
  );
}

export function submitRigGraph(device: Device, graph: CompiledGPUCommandGraph<undefined>): void {
  const encoder = device.createCommandEncoder({id: 'camera-rig'});
  try {
    graph.encode(encoder, {parameters: undefined});
    device.submit(encoder.finish());
  } finally {
    encoder.destroy();
  }
}

export function rasterBand<Kind extends 'float32' | 'uint32'>(
  id: string,
  values: GraphDataView<Kind>,
  validity?: GraphDataView<'uint32'>
) {
  return {id, format: values.format, storage: {kind: 'buffer' as const, values}, validity};
}

export async function readWords(column: Column): Promise<DataView> {
  const bytes = await column.buffer.readAsync();
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}
