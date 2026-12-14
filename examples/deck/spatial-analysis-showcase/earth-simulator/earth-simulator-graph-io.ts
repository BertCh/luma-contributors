// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createGraphBufferImporter} from '../../spatial-analysis-shared/graph-buffers';
import type {SpatialAnalysisResources} from '../../spatial-analysis-shared/resources';

const WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;

/** The showcase owns all imported buffers. Reimport across graphs without a transfer. */
export function createEarthSimulatorGraphIO(
  graph: GPUCommandGraph<undefined>,
  resources: SpatialAnalysisResources
) {
  const borrow = createGraphBufferImporter(graph);

  function allocateFloat(name: string, source: number | Float32Array) {
    const length = typeof source === 'number' ? source : source.length;
    const buffer = resources.createBuffer(
      name,
      typeof source === 'number' ? source * WORD_BYTES : source
    );
    return {
      buffer,
      view: borrow(buffer, 'float32', length),
      async read() {
        const bytes = await buffer.readAsync(0, length * WORD_BYTES);
        return new Float32Array(bytes.buffer, bytes.byteOffset, length);
      }
    };
  }

  function allocateWord(name: string, length: number) {
    const buffer = resources.createBuffer(name, length * WORD_BYTES);
    return {
      buffer,
      view: borrow(buffer, 'uint32', length),
      async read() {
        const bytes = await buffer.readAsync(0, length * WORD_BYTES);
        return new Uint32Array(bytes.buffer, bytes.byteOffset, length);
      }
    };
  }

  function allocateScalars<Key extends string, Format extends 'float32' | 'uint32'>(
    prefix: string,
    names: readonly Key[],
    format: Format,
    allocate: (
      name: string,
      length: number
    ) => {
      buffer: Buffer;
      view: GraphDataView<Format>;
      read: () => Promise<ArrayLike<number>>;
    }
  ) {
    const views = {} as Record<Key, GraphDataView<Format>>;
    const buffers = {} as Record<Key, Buffer>;
    const readers = {} as Record<Key, () => Promise<ArrayLike<number>>>;
    for (const name of names) {
      const allocation = allocate(`${prefix}-${name}`, 1);
      views[name] = allocation.view;
      buffers[name] = allocation.buffer;
      readers[name] = allocation.read;
    }
    async function read<KeySubset extends Key>(selected: readonly KeySubset[]) {
      const entries = await Promise.all(
        selected.map(async name => [name, (await readers[name]())[0]] as const)
      );
      return Object.fromEntries(entries) as Record<KeySubset, number>;
    }
    return {views, buffers, read: () => read(names), readSelected: read};
  }

  return {
    allocateFloat,
    allocateWord,
    borrow,
    borrowFloatSlice(buffer: Buffer, elementOffset: number, length: number) {
      return graph.createDataView(borrow(buffer, 'float32').buffer, {
        format: 'float32',
        byteOffset: elementOffset * WORD_BYTES,
        length
      });
    },
    allocateFloatScalars: <Key extends string>(prefix: string, names: readonly Key[]) =>
      allocateScalars(prefix, names, 'float32', allocateFloat),
    allocateWordScalars: <Key extends string>(prefix: string, names: readonly Key[]) =>
      allocateScalars(prefix, names, 'uint32', allocateWord)
  };
}
