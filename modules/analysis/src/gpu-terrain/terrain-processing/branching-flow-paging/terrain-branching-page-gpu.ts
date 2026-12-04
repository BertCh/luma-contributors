// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  importGraphBuffer,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {TerrainDepressionTile} from '../../paged-depression-fill/terrain-depression-page';
import {
  createTerrainBranchingFlowNodes,
  TERRAIN_BRANCHING_PAGE_STATE
} from '../gpu-terrain-branching-flow';
import type {TerrainBranchingBoundary} from './terrain-branching-boundary';
import type {
  TerrainBranchingFlowTileInput,
  TerrainBranchingFlowTileOutput
} from './terrain-paged-branching-flow-parameters';

const WORD_BYTE_LENGTH = Uint32Array.BYTES_PER_ELEMENT;

/** Owns one replayable resident graph and its staging buffers for the duration of a run. */
export function createTerrainBranchingPageGPU(
  device: Device,
  id: string,
  grid: GPURasterMetadata,
  tileSize: number
): {
  solve(
    tile: TerrainDepressionTile,
    input: TerrainBranchingFlowTileInput,
    boundary: TerrainBranchingBoundary
  ): Promise<TerrainBranchingFlowTileOutput>;
  destroy(): void;
} {
  const maximumWidth = Math.min(tileSize, grid.width);
  const maximumHeight = Math.min(tileSize, grid.height);
  const paddedWidth = maximumWidth + 2;
  const paddedHeight = maximumHeight + 2;
  const paddedCount = paddedWidth * paddedHeight;
  const wordPlaneByteLength = paddedCount * WORD_BYTE_LENGTH;
  const readbackByteLength = WORD_BYTE_LENGTH + 2 * wordPlaneByteLength;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'tileSize fractions',
    wordPlaneByteLength * 8,
    'reduce tileSize'
  );
  validateMaximumCount(
    id,
    'tileSize buffer byte length',
    Math.max(readbackByteLength, wordPlaneByteLength * 8),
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
    const createBuffer = (name: string, byteLength: number, usage: number) => {
      const buffer = device.createBuffer({id: `${id}-page-io-${name}`, byteLength, usage});
      buffers.push(buffer);
      return buffer;
    };
    const upload = Buffer.STORAGE | Buffer.COPY_DST;
    const download = Buffer.STORAGE | Buffer.COPY_SRC;
    const fractions = createBuffer('fractions', wordPlaneByteLength * 8, upload);
    const values = createBuffer('values', wordPlaneByteLength, upload);
    const validity = createBuffer('validity', wordPlaneByteLength, upload);
    const state = createBuffer('fixed-page-state', wordPlaneByteLength, upload);
    const token = createBuffer('page-token', WORD_BYTE_LENGTH, upload);
    const completion = createBuffer('completion', WORD_BYTE_LENGTH, download);
    const outputValues = createBuffer('output-values', wordPlaneByteLength, download);
    const outputStatus = createBuffer('output-status', wordPlaneByteLength, download);
    const unresolvedCount = createBuffer('unresolved-count', WORD_BYTE_LENGTH, Buffer.STORAGE);
    const readback = createBuffer(
      'readback',
      readbackByteLength,
      Buffer.MAP_READ | Buffer.COPY_DST
    );

    const graph = new GPUCommandGraph<undefined>(device, {id});
    // Each sweep settles at least one of the remaining reachable owned cells, even in the
    // least favorable order. One sweep per owned cell gives a full local fixpoint.
    const page = createTerrainBranchingFlowNodes(
      graph,
      {
        id: `${id}-solver`,
        grid: {...grid, width: paddedWidth, height: paddedHeight},
        mode: 'transport',
        maximumIterations: maximumWidth * maximumHeight,
        fractions: importGraphBuffer(graph, fractions.id, fractions, 'float32'),
        values: importGraphBuffer(graph, values.id, values, 'float32'),
        validity: importGraphBuffer(graph, validity.id, validity, 'uint32'),
        output: {
          values: importGraphBuffer(graph, outputValues.id, outputValues, 'float32'),
          status: importGraphBuffer(graph, outputStatus.id, outputStatus, 'uint32'),
          unresolvedCount: importGraphBuffer(graph, unresolvedCount.id, unresolvedCount, 'uint32')
        }
      },
      {
        state: importGraphBuffer(graph, state.id, state, 'uint32'),
        token: importGraphBuffer(graph, token.id, token, 'uint32'),
        completion: importGraphBuffer(graph, completion.id, completion, 'uint32')
      }
    );
    for (const node of page.nodes) graph.add(node);
    const pageGraph = graph.compile();
    compiled = pageGraph;

    const packedFractions = new Float32Array(paddedCount * 8);
    const packedValues = new Float32Array(paddedCount);
    const packedValidity = new Uint32Array(paddedCount);
    const packedState = new Uint32Array(paddedCount);
    const packedStateValues = new Float32Array(packedState.buffer);
    const tokenWord = new Uint32Array(1);
    return {
      async solve(tile, input, boundary) {
        packedState.fill(TERRAIN_BRANCHING_PAGE_STATE.outside);
        packedFractions.fill(0);
        packedValidity.fill(1);
        for (let row = 0; row < tile.height; row++) {
          const source = row * tile.width;
          const destination = (row + 1) * paddedWidth + 1;
          packedState.fill(
            TERRAIN_BRANCHING_PAGE_STATE.owned,
            destination,
            destination + tile.width
          );
          packedValues.set(input.values.subarray(source, source + tile.width), destination);
          packedFractions.set(
            input.fractions.subarray(source * 8, (source + tile.width) * 8),
            destination * 8
          );
          if (input.validity) {
            packedValidity.set(input.validity.subarray(source, source + tile.width), destination);
          }
        }
        boundary.packHalo(tile, paddedWidth, packedFractions, packedState, packedStateValues);
        fractions.write(packedFractions);
        values.write(packedValues);
        validity.write(packedValidity);
        state.write(packedState);
        // At most (1024 + 1) sweeps over at most 1,048,576 tiles, so the token never wraps.
        tokenWord[0]++;
        token.write(tokenWord);
        const encoder = device.createCommandEncoder({id: `${id}-page`});
        try {
          pageGraph.encode(encoder, {parameters: undefined});
          for (const [sourceBuffer, destinationOffset, size] of [
            [completion, 0, WORD_BYTE_LENGTH],
            [outputValues, WORD_BYTE_LENGTH, wordPlaneByteLength],
            [outputStatus, WORD_BYTE_LENGTH + wordPlaneByteLength, wordPlaneByteLength]
          ] as const) {
            encoder.copyBufferToBuffer({
              sourceBuffer,
              destinationBuffer: readback,
              destinationOffset,
              size
            });
          }
          device.submit(encoder.finish());
        } finally {
          encoder.destroy();
        }
        const bytes = await readback.readAsync(0, readbackByteLength);
        const words = new Uint32Array(bytes.buffer, bytes.byteOffset, 1 + 2 * paddedCount);
        validateRequirement(
          id,
          words[0] === tokenWord[0],
          `GPU publication did not complete for page submission ${tokenWord[0]}`
        );
        const paddedValues = new Float32Array(
          bytes.buffer,
          bytes.byteOffset + WORD_BYTE_LENGTH,
          paddedCount
        );
        const pageValues = new Float32Array(tile.width * tile.height);
        const pageStatus = new Uint32Array(pageValues.length);
        for (let row = 0; row < tile.height; row++) {
          const source = (row + 1) * paddedWidth + 1;
          const destination = row * tile.width;
          pageValues.set(paddedValues.subarray(source, source + tile.width), destination);
          pageStatus.set(
            words.subarray(1 + paddedCount + source, 1 + paddedCount + source + tile.width),
            destination
          );
        }
        return {values: pageValues, status: pageStatus};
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
