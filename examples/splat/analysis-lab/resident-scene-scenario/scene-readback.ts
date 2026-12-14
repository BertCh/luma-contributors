// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core/api';
import {type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {LabBuffers} from '../src/lab-buffers';

export type SceneScalarView = GraphDataView<'float32'> | GraphDataView<'uint32'>;
const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;

export type ResidentSceneReadbackWord = {
  readonly name: string;
  readonly byteOffset: number;
  readonly format: 'float32' | 'uint32';
};

export type ResidentSceneReadback = {
  readonly transfer: {
    readonly phase: 'after-analysis';
    readonly byteLength: number;
    readonly words: readonly ResidentSceneReadbackWord[];
  };
  readonly values: Readonly<Record<string, number>>;
};

/** A fixed list of scalar copies to one GPU buffer. No status gates a CPU submission. */
export function addSceneReadback(
  buffers: LabBuffers,
  columns: Readonly<Record<string, SceneScalarView>>
) {
  const entries = Object.entries(columns);
  const words = entries.map(([name, view], index) => ({
    name,
    byteOffset: index * WORD_BYTE_LENGTH,
    format: view.format
  }));
  const byteLength = entries.length * WORD_BYTE_LENGTH;
  const graph = buffers.graph;
  const usage = Buffer.MAP_READ | Buffer.COPY_DST;
  const buffer = graph.device.createBuffer({id: 'scene-final-report', byteLength, usage});
  try {
    const destination = graph.importBuffer({id: buffer.id, byteLength, usage}, buffer);
    graph.add({
      type: 'copy',
      id: 'scene-pack-final-report',
      resources: [
        ...entries.map(([, source]) => ({buffer: source, usage: 'copy-source' as const})),
        {buffer: destination, usage: 'copy-destination'}
      ],
      workload: {
        operation: 'resident-scene-scenario',
        commandCount: entries.length,
        maximumInvocationCount: 0,
        readByteLength: byteLength,
        writeByteLength: byteLength
      },
      compile: () => ({
        encode: ({commandEncoder, getBuffer}) => {
          for (const [index, [, source]] of entries.entries()) {
            commandEncoder.copyBufferToBuffer({
              sourceBuffer: getBuffer(source),
              sourceOffset: source.byteOffset,
              destinationBuffer: getBuffer(destination),
              destinationOffset: words[index].byteOffset,
              size: WORD_BYTE_LENGTH
            });
          }
        }
      })
    } satisfies GPUCommandGraphCopyNode<void>);
  } catch (error) {
    buffer.destroy();
    throw error;
  }

  return {
    async read(): Promise<ResidentSceneReadback> {
      const bytes = await buffer.readAsync(0, byteLength);
      const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const values = Object.fromEntries(
        words.map(({name, byteOffset, format}) => [
          name,
          format === 'float32'
            ? view.getFloat32(byteOffset, true)
            : view.getUint32(byteOffset, true)
        ])
      );
      return {transfer: {phase: 'after-analysis', byteLength, words}, values};
    },
    destroy: () => buffer.destroy()
  };
}
