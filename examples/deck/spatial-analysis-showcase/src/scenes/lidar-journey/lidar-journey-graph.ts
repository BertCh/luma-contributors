// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';

type JourneyFormat = 'uint32' | 'float32' | 'float32x2' | 'float32x3' | 'float32x4';
type ScalarFormat<Format> = Format extends 'uint32' ? 'uint32' : 'float32';

export function createLidarJourneyGraph(device: Device, id: string, signal?: AbortSignal) {
  const resources = new SpatialAnalysisResources(device, id);
  const graph = new GPUCommandGraph<void>(device, {id});
  const borrow = createGraphBufferImporter(graph);

  return {
    graph,
    upload<Format extends JourneyFormat>(
      name: string,
      format: Format,
      data: Float32Array | Uint32Array
    ) {
      return borrow(resources.createBuffer(name, data), format);
    },
    destination<Format extends JourneyFormat>(name: string, format: Format, length = 1) {
      const wordsPerRow = getGPUVectorFormatInfo(format).byteLength / 4;
      const scalarFormat = (format === 'uint32' ? 'uint32' : 'float32') as ScalarFormat<Format>;
      const buffer = resources.createBuffer(name, length * wordsPerRow * 4);
      return {
        view: borrow(buffer, format, length),
        read: (rowCount = length) =>
          readPackedBuffer(buffer, 0, scalarFormat, rowCount * wordsPerRow)
      };
    },
    async submit() {
      signal?.throwIfAborted();
      const compiled = resources.track(await graph.compileAsync());
      signal?.throwIfAborted();
      submitGraph(device, compiled);
    },
    destroy: () => resources.destroy()
  };
}
