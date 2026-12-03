// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  importGraphBuffer,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainDepressionFillPage} from './gpu-terrain-depression-fill-page';
import {
  INVALID_SPILL_KEY,
  type LocalDepressionFill,
  type TerrainDepressionTileOutput
} from './terrain-depression-page';

const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;

/** GPU submission and readback belong to the host pager. A single graph is replayed for all pages. */
export function createDepressionPageGPU(
  device: Device,
  id: string,
  maximumCellCount: number,
  maximumPerimeterCount: number
): {
  finish(
    local: LocalDepressionFill,
    spillLevels: Uint32Array
  ): Promise<TerrainDepressionTileOutput>;
  destroy(): void;
} {
  const byteLength = WORD_BYTE_LENGTH * maximumCellCount;
  const levelCount = maximumPerimeterCount + 2; // Token, outlet level and perimeter levels.
  const levelByteLength = WORD_BYTE_LENGTH * levelCount;
  const readbackByteLength = WORD_BYTE_LENGTH + 2 * byteLength;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'tileSize scratch',
    byteLength,
    'reduce tileSize'
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    'tileSize spill levels',
    levelByteLength,
    'reduce tileSize'
  );
  validateMaximumCount(
    id,
    'tileSize scratch byte length',
    Math.max(readbackByteLength, levelByteLength),
    device.limits.maxBufferSize
  );
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph<undefined> | undefined;
  const destroy = () => {
    const errors: unknown[] = [];
    for (const resource of [compiled, ...buffers]) {
      try {
        resource?.destroy();
      } catch (error) {
        errors.push(error);
      }
    }
    if (errors.length) throw new AggregateError(errors, `${id} GPU page cleanup failed`);
  };
  try {
    const createBuffer = (name: string, count: number, usage: number) => {
      const buffer = device.createBuffer({
        id: `${id}-${name}`,
        byteLength: count * WORD_BYTE_LENGTH,
        usage
      });
      buffers.push(buffer);
      return buffer;
    };
    const upload = Buffer.STORAGE | Buffer.COPY_DST;
    const download = Buffer.STORAGE | Buffer.COPY_SRC;
    const keys = createBuffer('keys', maximumCellCount, upload);
    const labels = createBuffer('labels', maximumCellCount, upload);
    const spillLevels = createBuffer('spill-levels', levelCount, upload);
    const filled = createBuffer('filled', maximumCellCount, download);
    const validity = createBuffer('validity', maximumCellCount, download);
    const completion = createBuffer('completion', 1, download);
    const readback = createBuffer(
      'readback',
      1 + 2 * maximumCellCount,
      Buffer.MAP_READ | Buffer.COPY_DST
    );
    const graph = new GPUCommandGraph<undefined>(device, {id});
    graph.add(
      new GPUTerrainDepressionFillPage({
        id,
        keys: importGraphBuffer(graph, 'keys', keys, 'uint32'),
        labels: importGraphBuffer(graph, 'labels', labels, 'uint32'),
        spillLevels: importGraphBuffer(graph, 'spill-levels', spillLevels, 'uint32'),
        completion: importGraphBuffer(graph, 'completion', completion, 'uint32'),
        output: {
          id: 'filled-elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: importGraphBuffer(graph, 'filled', filled, 'float32')},
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32')
        }
      })
    );
    const pageGraph = graph.compile();
    compiled = pageGraph;
    const paddedLabels = new Uint32Array(maximumCellCount);
    const packedLevels = new Uint32Array(levelCount);
    let pageNumber = 0;
    return {
      async finish(local, levels) {
        // The perimeter-count cap bounds the number of pages, so this token cannot wrap.
        const token = ++pageNumber;
        // The clipped page is packed at the front; padded invocations have no live label.
        paddedLabels.set(local.labels);
        paddedLabels.fill(INVALID_SPILL_KEY, local.labels.length);
        packedLevels[0] = token;
        packedLevels.set(levels, 1);
        keys.write(local.keys);
        labels.write(paddedLabels);
        spillLevels.write(packedLevels.subarray(0, levels.length + 1));
        const encoder = device.createCommandEncoder({id: `${id}-page`});
        const pageByteLength = local.keys.byteLength;
        try {
          pageGraph.encode(encoder, {parameters: undefined});
          // Copy evidence and data in the publication submission. A skipped submission leaves
          // the previous token in staging, even when the next map completes successfully.
          encoder.copyBufferToBuffer({
            sourceBuffer: completion,
            destinationBuffer: readback,
            size: WORD_BYTE_LENGTH
          });
          encoder.copyBufferToBuffer({
            sourceBuffer: filled,
            destinationBuffer: readback,
            destinationOffset: WORD_BYTE_LENGTH,
            size: pageByteLength
          });
          encoder.copyBufferToBuffer({
            sourceBuffer: validity,
            destinationBuffer: readback,
            destinationOffset: WORD_BYTE_LENGTH + pageByteLength,
            size: pageByteLength
          });
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
        const bytes = await readback.readAsync(0, WORD_BYTE_LENGTH + 2 * pageByteLength);
        const completionWord = new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0];
        validateRequirement(
          id,
          completionWord === token,
          `GPU publication did not complete for page ${token}`
        );
        return {
          filledElevation: new Float32Array(
            bytes.buffer,
            bytes.byteOffset + WORD_BYTE_LENGTH,
            local.keys.length
          ),
          validity: new Uint32Array(
            bytes.buffer,
            bytes.byteOffset + WORD_BYTE_LENGTH + pageByteLength,
            local.keys.length
          )
        };
      },
      destroy
    };
  } catch (error) {
    try {
      destroy();
    } catch (cleanupError) {
      throw new AggregateError([error, cleanupError], `${id} GPU page setup and cleanup failed`);
    }
    throw error;
  }
}
