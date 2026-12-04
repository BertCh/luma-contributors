// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

type TrajectoryFormat = 'float32' | 'float32x2' | 'uint32' | 'uint32x2';

function createTrajectoryGraphFixture(device: Device) {
  const graph = new GPUCommandGraph<undefined>(device);
  const buffers: Buffer[] = [];

  function importBuffer<Format extends TrajectoryFormat>(
    buffer: Buffer,
    format: Format,
    length: number
  ) {
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, `buffer-${buffers.length}`, buffer, format, length)
    };
  }

  return {
    graph,
    input<Format extends TrajectoryFormat>(format: Format, values: Float32Array | Uint32Array) {
      const length = values.byteLength / getGPUVectorFormatInfo(format).byteLength;
      return importBuffer(createInputBuffer(device, values), format, length).view;
    },
    output<Format extends TrajectoryFormat>(format: Format, length: number) {
      const wordCount = (length * getGPUVectorFormatInfo(format).byteLength) / 4;
      return importBuffer(createOutputBuffer(device, wordCount), format, length);
    },
    async run<Result>(read: () => Promise<Result>): Promise<Result> {
      const compiled = graph.compile();
      try {
        submitGraph(device, compiled, undefined);
        return await read();
      } finally {
        compiled.destroy();
      }
    },
    dispose() {
      while (buffers.length) buffers.pop()!.destroy();
    }
  };
}

/** Includes graph declaration and compilation in the lifetime of caller-owned buffers. */
export async function withTrajectoryGraphFixture<Result>(
  device: Device,
  test: (
    fixture: Omit<ReturnType<typeof createTrajectoryGraphFixture>, 'dispose'>
  ) => Promise<Result>
): Promise<Result> {
  const fixture = createTrajectoryGraphFixture(device);
  try {
    return await test(fixture);
  } finally {
    fixture.dispose();
  }
}
