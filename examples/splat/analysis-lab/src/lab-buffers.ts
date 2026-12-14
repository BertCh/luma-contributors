// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {LabSettings} from './lab-pipeline';

const FORMAT_COMPONENTS = {
  float32: 1,
  uint32: 1,
  float32x2: 2,
  float32x3: 3,
  float32x4: 4
} as const;
type LabFormat = keyof typeof FORMAT_COMPONENTS;
type LabArray = Float32Array | Uint32Array;

export type LabStatus = Record<string, GraphDataView<'uint32'>>;

export class LabBuffers {
  readonly graph: GPUCommandGraph;
  private readonly buffers = new Map<GraphDataView, Buffer>();
  private readonly updates: ((settings: LabSettings) => void)[] = [];

  constructor(private readonly device: Device) {
    this.graph = new GPUCommandGraph(device);
  }

  view<Format extends LabFormat>(format: Format, length: number, data?: LabArray) {
    const buffer = this.device.createBuffer({
      byteLength: length * FORMAT_COMPONENTS[format] * 4,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    const resource = this.graph.importBuffer(
      {id: `column-${this.buffers.size}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = this.graph.createDataView(resource, {format, length});
    this.buffers.set(view, buffer);
    if (data) buffer.write(data);
    return view;
  }

  status<const Name extends string>(...names: Name[]): Record<Name, GraphDataView<'uint32'>> {
    return Object.fromEntries(names.map(name => [name, this.view('uint32', 1)])) as Record<
      Name,
      GraphDataView<'uint32'>
    >;
  }

  buffer(view: GraphDataView): Buffer {
    const buffer = this.buffers.get(view);
    if (!buffer) throw new Error('The lab does not own this view.');
    return buffer;
  }

  onFrame(update: (settings: LabSettings) => void): void {
    this.updates.push(update);
  }

  update(settings: LabSettings): void {
    for (const update of this.updates) update(settings);
  }

  destroy(): void {
    for (const buffer of this.buffers.values()) buffer.destroy();
  }
}

export function labParameter(
  buffers: LabBuffers,
  initial: LabSettings,
  pack: (settings: LabSettings) => Float32Array
) {
  const values = pack(initial);
  const view = buffers.view('float32', values.length, values);
  buffers.onFrame(settings => buffers.buffer(view).write(pack(settings)));
  return view;
}
