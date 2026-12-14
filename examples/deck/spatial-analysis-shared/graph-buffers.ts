// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {Buffer, CommandBuffer, Device} from '@luma.gl/core/api';
import {GPUBufferCapture} from '@luma.gl/graph/api/diagnostics';
import {
  type CompiledGPUCommandGraph,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphBufferHandle as GraphBufferHandle,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGPUVectorFormatInfo, type GPUVectorFormat} from '@luma.gl/graph/api';

/**
 * Imports an application-owned buffer into a command graph and returns a typed view of it, using
 * only the public `GPUCommandGraph.importBuffer()` and `createDataView()` methods.
 *
 * @param graph Graph that receives the buffer.
 * @param id Debug id of the imported resource.
 * @param buffer Buffer owned by the application; the graph never destroys it.
 * @param format Fixed-width element format.
 * @param length Row count. Defaults to the number of whole rows the buffer can hold.
 */
export function importGraphBuffer<Format extends GPUVectorFormat, Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  buffer: Buffer,
  format: Format,
  length?: number
): GraphDataView<Format> {
  const rowByteLength = getGPUVectorFormatInfo(format).byteLength;
  const handle = graph.importBuffer(
    {id, byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  return graph.createDataView(handle, {
    format,
    length: length ?? Math.floor(buffer.byteLength / rowByteLength)
  });
}

/**
 * Imports each application-owned buffer once into this graph. Every request gets a precisely
 * typed, non-owning view over the same handle; view creation never reimports the resource.
 * Keep this importer with the graph whose handles it owns, including during graph rebuilds.
 */
export function createGraphBufferImporter<Parameters>(graph: GPUCommandGraph<Parameters>) {
  const handles = new Map<Buffer, GraphBufferHandle>();
  return <Format extends GPUVectorFormat>(
    buffer: Buffer,
    format: Format,
    length?: number
  ): GraphDataView<Format> => {
    let handle = handles.get(buffer);
    if (!handle) {
      handle = graph.importBuffer(
        {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      handles.set(buffer, handle);
    }
    return graph.createDataView(handle, {
      format,
      length: length ?? Math.floor(buffer.byteLength / getGPUVectorFormatInfo(format).byteLength)
    });
  };
}

type PackedGraphBufferFormat = 'uint32' | 'float32' | 'float32x2' | 'float32x3' | 'float32x4';
type PackedGraphBufferScalar<Format> = Format extends 'uint32' ? 'uint32' : 'float32';

/**
 * Creates packed inputs and readable destinations using a caller-owned buffer allocator.
 * Destinations read a row count and optional row offset, and return tightly packed scalar words.
 * The caller owns graph compilation, submission, cancellation and resource cleanup.
 */
export function createPackedGraphBuffers<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  createBuffer: (name: string, data: Float32Array | Uint32Array | number) => Buffer
) {
  const borrow = createGraphBufferImporter(graph);
  return {
    borrow,
    input<Format extends PackedGraphBufferFormat>(
      name: string,
      data: Float32Array | Uint32Array,
      format: Format
    ) {
      return borrow(createBuffer(name, data), format);
    },
    output<Format extends PackedGraphBufferFormat>(name: string, format: Format, length = 1) {
      const rowByteLength = getGPUVectorFormatInfo(format).byteLength;
      const scalarFormat = (
        format === 'uint32' ? 'uint32' : 'float32'
      ) as PackedGraphBufferScalar<Format>;
      const buffer = createBuffer(name, length * rowByteLength);
      const view = borrow(buffer, format, length);
      return {
        buffer,
        view,
        async read(rowCount = length, rowOffset = 0) {
          validateRequirement(
            buffer.id,
            Number.isSafeInteger(rowOffset) &&
              Number.isSafeInteger(rowCount) &&
              rowOffset >= 0 &&
              rowCount >= 0 &&
              rowCount <= length - rowOffset,
            `read rows must fit the ${length}-row view (offset ${rowOffset}, count ${rowCount})`
          );
          return readPackedBuffer(
            buffer,
            rowOffset * rowByteLength,
            scalarFormat,
            rowCount * (rowByteLength / Float32Array.BYTES_PER_ELEMENT)
          );
        }
      };
    }
  };
}

/** Encodes a compiled graph that takes no per-frame parameters and submits it to the device queue. */
export function submitGraph(device: Device, compiled: CompiledGPUCommandGraph<undefined>): void {
  const commandEncoder = device.createCommandEncoder({id: `${compiled.id}-encoder`});
  let commandBuffer: CommandBuffer;
  try {
    compiled.encode(commandEncoder, {parameters: undefined});
    commandBuffer = commandEncoder.finish();
  } catch (error) {
    commandEncoder.destroy();
    throw error;
  }
  device.submit(commandBuffer);
}

/**
 * Publishes a view into an application-owned sink with an ordinary copy node. The graph orders the
 * copy after earlier writers through the declared `copy-source` use, so the observed result is
 * the value at this point of the authored sequence. Copies the byte prefix that fits both views.
 *
 * @param graph Graph that receives the copy node.
 * @param source Packed view to observe; its backing buffer needs `Buffer.COPY_SRC`.
 * @param sink Packed destination view of the same format; its buffer needs `Buffer.COPY_DST`.
 * @param options Node id and the node the copy follows.
 */
export function addGraphCopy<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  source: GraphDataView,
  sink: GraphDataView,
  options: {id: string; afterNode?: string}
): void {
  const length = Math.min(source.length, sink.length);
  const dependency = options.afterNode === undefined ? {} : {dependsOn: [options.afterNode]};
  if (
    length > 0 &&
    source.buffer !== sink.buffer &&
    !sink.buffer.transient &&
    source.format === sink.format &&
    source.rowByteLength === sink.rowByteLength &&
    source.rowByteLength > 0 &&
    source.byteStride === source.rowByteLength &&
    sink.byteStride === sink.rowByteLength &&
    source.byteOffset % 4 === 0 &&
    sink.byteOffset % 4 === 0 &&
    source.rowByteLength % 4 === 0
  ) {
    const prefix = (view: GraphDataView) =>
      view.length === length
        ? view
        : graph.createDataView(view.buffer, {
            format: view.format,
            length,
            byteOffset: view.byteOffset,
            rowByteLength: view.rowByteLength
          });
    let capture: GPUCommandNode<Parameters> | undefined;
    try {
      [capture] = new GPUBufferCapture({
        id: options.id,
        source: prefix(source),
        output: prefix(sink)
      }).getCommandNodes(graph);
    } catch {
      // The original copy path still reports graph ownership errors through addCopyPass().
    }
    if (capture) {
      graph.add({...capture, ...dependency});
      return;
    }
  }

  // Keep the original byte copy and graph validation for views outside the capture contract.
  graph.addCopyPass({
    id: options.id,
    ...dependency,
    resources: [
      {buffer: source, usage: 'copy-source'},
      {buffer: sink, usage: 'copy-destination'}
    ],
    compile: () => ({
      encode: ({commandEncoder, getBuffer}) => {
        commandEncoder.copyBufferToBuffer({
          sourceBuffer: getBuffer(source),
          sourceOffset: source.byteOffset,
          destinationBuffer: getBuffer(sink),
          destinationOffset: sink.byteOffset,
          size: Math.min(source.length * source.rowByteLength, sink.length * sink.rowByteLength)
        });
      }
    })
  });
}
