// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import type {SpatialAnalysisResources} from '../../engine/resources';
import {FLOOD_JOURNEY_ID} from './flood-journey-data';

type ScalarFormat = 'float32' | 'uint32';

export function createFloodJourneyGraph(
  resources: SpatialAnalysisResources,
  name: string,
  signal?: AbortSignal
) {
  const graph = new GPUCommandGraph<undefined>(resources.device, {
    id: `${FLOOD_JOURNEY_ID}-${name}`
  });
  const borrow = createGraphBufferImporter(graph);
  const createBuffer = (column: string, data: Float32Array | Uint32Array | number) =>
    resources.createBuffer(`${name}-${column}`, data);
  return {
    graph,
    createBuffer,
    borrow,
    input<Format extends ScalarFormat | 'float32x2'>(
      column: string,
      data: Float32Array | Uint32Array,
      format: Format
    ) {
      return borrow(createBuffer(column, data), format);
    },
    output<Format extends ScalarFormat>(column: string, format: Format, length = 1) {
      const buffer = createBuffer(column, length * 4);
      return {
        buffer,
        view: borrow(buffer, format, length),
        read: (count = length, offset = 0) => readPackedBuffer(buffer, offset * 4, format, count)
      };
    },
    async compile() {
      signal?.throwIfAborted();
      const compiled = resources.track(await graph.compileAsync());
      return () => {
        signal?.throwIfAborted();
        submitGraph(resources.device, compiled);
      };
    }
  };
}

export type FloodJourneyGraph = ReturnType<typeof createFloodJourneyGraph>;
