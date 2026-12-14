// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {GPURasterEmbeddingSimilarity} from '../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity';
import {GPURasterEVI} from '../../src/raster-analysis/spectral-indices/gpu-raster-evi';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

const producers: [string, (graph: GPUCommandGraph) => GPUCommandNodeProducer][] = [
  [
    'embedding similarity',
    graph =>
      new GPURasterEmbeddingSimilarity({
        pixelCount: 1,
        dimensions: 1,
        queryCount: 2,
        vectors: createTransientView(graph, 'vectors', 'float32', 1),
        queries: createTransientView(graph, 'queries', 'float32', 2),
        output: {maximum: createTransientView(graph, 'maximum', 'float32', 1)}
      })
  ],
  [
    'EVI composed from upstream band math',
    graph => {
      const createBand = (id: string): GPURasterBufferBand<'float32'> => ({
        id,
        format: 'float32',
        storage: {kind: 'buffer', values: createTransientView(graph, id, 'float32', 1)}
      });
      return new GPURasterEVI({
        width: 1,
        height: 1,
        nearInfrared: createBand('near-infrared'),
        red: createBand('red'),
        blue: createBand('blue'),
        output: createTransientView(graph, 'output', 'float32', 1),
        outputValidity: createTransientView(graph, 'validity', 'uint32', 1)
      });
    }
  ]
];

it.each(producers)('attaches each command node exactly once for %s', (_name, createProducer) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const producer = createProducer(graph);
    const attachCompute = vi.spyOn(graph, 'addComputePass');
    const attachCopy = vi.spyOn(graph, 'addCopyPass');
    const attachRender = vi.spyOn(graph, 'addRenderPass');
    const getCommandNodes = producer.getCommandNodes.bind(producer);
    const declareNodes = vi.spyOn(producer, 'getCommandNodes').mockImplementation(target => {
      const nodes = getCommandNodes(target);
      expect(attachCompute).not.toHaveBeenCalled();
      expect(attachCopy).not.toHaveBeenCalled();
      expect(attachRender).not.toHaveBeenCalled();
      return nodes;
    });

    graph.add(producer);

    expect(declareNodes).toHaveBeenCalledTimes(1);
    expect(declareNodes).toHaveBeenCalledWith(graph);
    const result = declareNodes.mock.results[0];
    if (result.type !== 'return')
      throw new Error('Expected the contributor to return command nodes');
    const nodes = result.value;
    expect(nodes.length).toBeGreaterThan(0);
    expect(attachCompute.mock.calls.map(([node]) => node.id)).toEqual(
      nodes.filter(node => node.type === 'compute').map(node => node.id)
    );
    expect(attachCopy.mock.calls.map(([node]) => node.id)).toEqual(
      nodes.filter(node => node.type === 'copy').map(node => node.id)
    );
    expect(attachRender.mock.calls.map(([node]) => node.id)).toEqual(
      nodes.filter(node => node.type === 'render').map(node => node.id)
    );
  } finally {
    device.destroy();
  }
});
