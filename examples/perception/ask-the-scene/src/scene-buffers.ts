// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {WebGPUDevice} from '@luma.gl/core/webgpu';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';

const BYTES_PER_ROW = {
  uint32: 4,
  uint32x2: 8,
  uint32x3: 12,
  float32: 4,
  float32x2: 8,
  float32x3: 12,
  float32x4: 16
};
type SceneFormat = keyof typeof BYTES_PER_ROW;
type SceneArray = Float32Array | Uint32Array;

/** The scene, rather than the graph or deck.gl, owns every imported buffer. */
export class SceneBuffers {
  readonly graph: GPUCommandGraph;
  /** Revisions for grounding inputs supplied while declaring this query's graph. */
  readonly groundingInputRevisions = new Map<string, string>();
  private readonly buffers = new Map<GraphDataView, Buffer>();
  private readonly owned = new Set<{destroy(): void}>();

  constructor(
    readonly device: Device,
    id = 'ask-the-scene',
    graph?: GPUCommandGraph,
    /** Query-time snapshot of which scene rows have an observed identity. */
    readonly observedObjectRows?: readonly boolean[]
  ) {
    this.graph = graph ?? new GPUCommandGraph(device, {id});
  }

  own<Resource extends {destroy(): void}>(resource: Resource): Resource {
    this.owned.add(resource);
    return resource;
  }

  releaseExcept(views: readonly GraphDataView[]): void {
    const retained = new Set<{destroy(): void}>(views.map(view => this.buffer(view)));
    for (const resource of this.owned) {
      if (retained.has(resource)) continue;
      resource.destroy();
      this.owned.delete(resource);
    }
    for (const [view, buffer] of this.buffers) {
      if (!retained.has(buffer)) this.buffers.delete(view);
    }
  }

  view<Format extends SceneFormat>(
    name: string,
    format: Format,
    length: number,
    data?: SceneArray,
    extraUsage = 0
  ) {
    const buffer = this.device.createBuffer({
      id: name,
      byteLength: Math.max(1, length) * BYTES_PER_ROW[format],
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST | extraUsage
    });
    try {
      const resource = this.graph.importBuffer(
        {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const view = this.graph.createDataView(resource, {format, length});
      if (data) buffer.write(data);
      this.buffers.set(view, buffer);
      this.owned.add(buffer);
      return view;
    } catch (error) {
      buffer.destroy();
      throw error;
    }
  }

  borrow<Format extends SceneFormat>(
    owner: SceneBuffers,
    name: string,
    view: GraphDataView<Format>,
    length = view.length
  ): GraphDataView<Format> {
    const buffer = owner.buffer(view);
    const resource = this.graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const borrowed = this.graph.createDataView(resource, {
      format: view.format,
      length,
      byteOffset: view.byteOffset,
      byteStride: view.byteStride
    });
    this.buffers.set(borrowed, buffer);
    return borrowed;
  }

  transfer<Format extends SceneFormat>(
    owner: SceneBuffers,
    name: string,
    view: GraphDataView<Format>,
    length = view.length
  ): GraphDataView<Format> {
    const imported = this.borrow(owner, name, view, length);
    const buffer = owner.buffer(view);
    owner.owned.delete(buffer);
    this.owned.add(buffer);
    return imported;
  }

  prefix<Format extends SceneFormat>(
    view: GraphDataView<Format>,
    length: number
  ): GraphDataView<Format> {
    if (length === view.length) return view;
    const prefix = this.graph.createDataView(view.buffer, {
      format: view.format,
      length,
      byteOffset: view.byteOffset,
      byteStride: view.byteStride
    });
    this.buffers.set(prefix, this.buffer(view));
    return prefix;
  }

  status<const Name extends string>(
    prefix: string,
    ...names: Name[]
  ): Record<Name, GraphDataView<'uint32'>> {
    return Object.fromEntries(
      names.map(name => [name, this.view(`${prefix}-${name}`, 'uint32', 1)])
    ) as Record<Name, GraphDataView<'uint32'>>;
  }

  buffer(view: GraphDataView): Buffer {
    const buffer = this.buffers.get(view);
    if (!buffer) throw new Error('Ask the scene did not allocate this view.');
    return buffer;
  }

  async read(view: GraphDataView): Promise<ArrayBuffer> {
    if (view.length === 0) return new ArrayBuffer(0);
    const data = await this.buffer(view).readAsync(
      view.byteOffset,
      (view.length - 1) * view.byteStride + view.rowByteLength
    );
    return data.slice().buffer;
  }

  destroy(): void {
    for (const buffer of this.owned) buffer.destroy();
    this.owned.clear();
    this.buffers.clear();
    this.groundingInputRevisions.clear();
  }
}

export async function submitGraph(
  device: Device,
  compiled: CompiledGPUCommandGraph
): Promise<void> {
  const native = device instanceof WebGPUDevice ? device.handle : undefined;
  native?.pushErrorScope('validation');
  native?.pushErrorScope('out-of-memory');
  try {
    const encoder = device.createCommandEncoder();
    try {
      compiled.encode(encoder, {parameters: undefined});
      device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  } finally {
    if (native) {
      const memory = native.popErrorScope();
      const validation = native.popErrorScope();
      const error = (await memory) ?? (await validation);
      if (error) throw new Error(`WebGPU submission failed. ${error.message}`);
    }
  }
}
