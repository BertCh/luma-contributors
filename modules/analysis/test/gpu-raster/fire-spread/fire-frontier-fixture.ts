// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterFireSpread,
  type GPURasterFireSpreadProps
} from '../../../src/raster-analysis/fire-spread/gpu-raster-fire-spread';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

export type FireWorldBuffers = {
  parameters: Buffer;
  ignitionMask: Buffer;
  output: {
    arrivalTime: Buffer;
    spreadDirection: Buffer;
    status: {
      iterationCount: Buffer;
      converged: Buffer;
      iterationLimitReached: Buffer;
      candidateOverflow: Buffer;
    };
  };
};

export function declareFireWorld(
  graph: GPUCommandGraph,
  options: Pick<
    GPURasterFireSpreadProps,
    'grid' | 'stencil' | 'maximumIterations' | 'dispatchMode' | 'frontierCapacity'
  >,
  buffers: FireWorldBuffers,
  shared: {headRate: Buffer; headRateValidity: Buffer; barrierMask?: Buffer}
) {
  const cellCount = options.grid.width * options.grid.height;
  const {output} = buffers;
  const status = output.status;
  return new GPURasterFireSpread({
    ...options,
    id: 'fire',
    headRate: {
      id: 'rate',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'rate', shared.headRate, 'float32', cellCount)
      },
      validity: importGraphBuffer(
        graph,
        'rate-validity',
        shared.headRateValidity,
        'uint32',
        cellCount
      )
    },
    parameters: importGraphBuffer(graph, 'parameters', buffers.parameters, 'float32', 6),
    ignitionMask: importGraphBuffer(graph, 'ignition', buffers.ignitionMask, 'uint32', cellCount),
    barrierMask:
      shared.barrierMask &&
      importGraphBuffer(graph, 'barriers', shared.barrierMask, 'uint32', cellCount),
    output: {
      arrivalTime: importGraphBuffer(graph, 'arrival', output.arrivalTime, 'float32', cellCount),
      spreadDirection: importGraphBuffer(
        graph,
        'direction',
        output.spreadDirection,
        'float32x2',
        cellCount
      ),
      status: {
        iterationCount: importGraphBuffer(graph, 'iterations', status.iterationCount, 'uint32', 1),
        converged: importGraphBuffer(graph, 'converged', status.converged, 'uint32', 1),
        iterationLimitReached: importGraphBuffer(
          graph,
          'limit',
          status.iterationLimitReached,
          'uint32',
          1
        ),
        candidateOverflow: importGraphBuffer(graph, 'loss', status.candidateOverflow, 'uint32', 1)
      }
    }
  });
}

export function createFireTestBuffers(device: Device) {
  const owned: Buffer[] = [];
  return {
    allocate: (length: number) => {
      const buffer = createOutputBuffer(device, length);
      owned.push(buffer);
      return buffer;
    },
    upload: (values: Float32Array | Uint32Array) => {
      const buffer = createInputBuffer(device, values);
      owned.push(buffer);
      return buffer;
    },
    destroy: () => {
      for (const buffer of owned.splice(0).reverse()) buffer.destroy();
    }
  };
}

export function allocateFireOutput(allocate: (length: number) => Buffer, cellCount: number) {
  return {
    arrivalTime: allocate(cellCount),
    spreadDirection: allocate(2 * cellCount),
    status: {
      iterationCount: allocate(1),
      converged: allocate(1),
      iterationLimitReached: allocate(1),
      candidateOverflow: allocate(1)
    }
  };
}

export async function readFireWorld(output: FireWorldBuffers['output']) {
  const [
    timeWords,
    directionWords,
    [iterationCount],
    [converged],
    [iterationLimitReached],
    [candidateOverflow]
  ] = await Promise.all([
    readUint32(output.arrivalTime),
    readUint32(output.spreadDirection),
    readUint32(output.status.iterationCount),
    readUint32(output.status.converged),
    readUint32(output.status.iterationLimitReached),
    readUint32(output.status.candidateOverflow)
  ]);
  return {
    timeWords,
    directionWords,
    iterationCount,
    converged,
    iterationLimitReached,
    candidateOverflow
  };
}

export function decodeFireWords(words: readonly number[]): number[] {
  return Array.from(new Float32Array(Uint32Array.from(words).buffer));
}

export async function runSeparateFireWorld(
  device: Device,
  props: Pick<
    GPURasterFireSpreadProps,
    'stencil' | 'maximumIterations' | 'dispatchMode' | 'frontierCapacity'
  > & {grid: GPURasterMetadata},
  input: Pick<FireWorldBuffers, 'ignitionMask' | 'parameters'>,
  shared: Parameters<typeof declareFireWorld>[3]
) {
  const buffers = createFireTestBuffers(device);
  const output = allocateFireOutput(buffers.allocate, props.grid.width * props.grid.height);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(declareFireWorld(graph, props, {...input, output}, shared));
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      return await readFireWorld(output);
    } finally {
      compiled.destroy();
    }
  } finally {
    buffers.destroy();
  }
}
