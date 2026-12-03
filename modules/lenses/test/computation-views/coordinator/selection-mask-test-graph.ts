// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUCrossfilterScalarFormat} from '@luma.gl/graph/gpu-crossfilter';

export function createSelectionMaskTestGraph(device: Device, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  function importValues<Format extends GPUCrossfilterScalarFormat>(
    name: string,
    data: Float32Array | Uint32Array | Int32Array,
    format: Format,
    firstRow = 0,
    length = data.length - firstRow
  ) {
    const buffer = device.createBuffer({
      id: `${id}-${name}`,
      data,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset: firstRow * 4})};
  }
  return {graph, importValues, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}
