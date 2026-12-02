// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {GPUTransferMask} from '../../src/computation-record/gpu-transfer-mask';
import {
  createGPUComputationRecord,
  describeGPUCommandGraph
} from '../../src/computation-record/index';
import {GPUDatumGridTransform} from '../../src/geospatial-analysis/datum-grid-transform/gpu-datum-grid-transform';
import {GPUPointBuffer} from '../../src/geospatial-analysis/point-buffer/gpu-point-buffer';
import {
  createNullWebGPUDevice,
  createVectorView
} from '../../src/testing/gpu-contributor-test-utils';

function createChunkedView<Format extends 'float32x2' | 'float32x3' | 'uint32'>(
  graph: GPUCommandGraph,
  name: string,
  format: Format,
  rowsPerPoint = 1
) {
  return createVectorView(
    name,
    format,
    [1, 2].map((length, index) =>
      createTransientView(graph, `${name}-${index}`, format, length * rowsPerPoint)
    )
  );
}

const POINT_BUFFER_BINDINGS = ['chunkParameters', 'pointValues', 'settings', 'offsetValues'];
const DATUM_GRID_BINDINGS = [
  'chunkParameters',
  'positions',
  'positionsLow',
  'outputLow',
  'samples',
  'validity',
  'output',
  'status'
];

const CONTRIBUTORS = [
  {
    name: 'chunked point buffer',
    createContributor: (graph: GPUCommandGraph) =>
      new GPUPointBuffer({
        id: 'point-buffer',
        spatialContext: {coordinateSpace: 'planar', metric: 'native'},
        points: createChunkedView(graph, 'points', 'float32x2'),
        offsets: createChunkedView(graph, 'ring-offsets', 'float32x2', 4),
        verticesPerRing: 4,
        parameters: createTransientView(graph, 'parameters', 'float32', 2)
      }),
    expectedBindingNames: [POINT_BUFFER_BINDINGS, POINT_BUFFER_BINDINGS]
  },
  {
    name: 'chunked datum grid',
    createContributor: (graph: GPUCommandGraph) =>
      new GPUDatumGridTransform({
        id: 'datum-grid',
        positions: createChunkedView(graph, 'positions', 'float32x3'),
        positionsLow: createChunkedView(graph, 'positions-low', 'float32x3'),
        samples: createTransientView(graph, 'samples', 'float32x3', 4),
        mask: createTransientView(graph, 'mask', 'uint32', 4),
        grids: [{width: 2, height: 2, sampleOffset: 0, origin: [0, 0], spacing: [1, 1]}],
        operation: 'combined',
        sourceVerticalReference: 'source',
        targetVerticalReference: 'target',
        output: {
          positions: createChunkedView(graph, 'output', 'float32x3'),
          positionsLow: createChunkedView(graph, 'output-low', 'float32x3'),
          status: createChunkedView(graph, 'status', 'uint32')
        }
      }),
    expectedBindingNames: [DATUM_GRID_BINDINGS, DATUM_GRID_BINDINGS]
  },
  ...(['index', 'csr'] as const).map(layout => ({
    name: `${layout} transfer mask`,
    createContributor: (graph: GPUCommandGraph) =>
      new GPUTransferMask({
        id: 'transfer-mask',
        source: createTransientView(graph, 'source', 'uint32', 2),
        target: createTransientView(graph, 'target', 'uint32', 3),
        relation:
          layout === 'index'
            ? {layout, targets: createTransientView(graph, 'targets', 'uint32', 2)}
            : {
                layout,
                offsets: createTransientView(graph, 'offsets', 'uint32', 3),
                neighbors: createTransientView(graph, 'neighbors', 'uint32', 4)
              }
      }),
    expectedBindingNames: [
      ['targetMask'],
      ['sourceMask', ...(layout === 'index' ? ['targets'] : ['offsets', 'neighbors']), 'targetMask']
    ]
  }))
];

it.each(CONTRIBUTORS)('publishes and records direct kernels for $name', ({
  createContributor,
  expectedBindingNames
}) => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  const createPipeline = vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: () => {}
  } as ComputePipeline);

  try {
    const graph = new GPUCommandGraph(device, {id: 'direct-kernels'});
    graph.add(createContributor(graph).getCommandNodes(graph));
    const compiled = graph.compile({kernelMetadata: 'source'});
    try {
      const computeNodes = compiled.preflight.nodes.filter(node => node.type === 'compute');
      expect(computeNodes).toHaveLength(expectedBindingNames.length);
      expect(createPipeline).toHaveBeenCalledTimes(computeNodes.length);

      const record = createGPUComputationRecord({
        id: 'direct-kernels',
        adapter: {backend: 'webgpu'},
        domains: [],
        graphs: [describeGPUCommandGraph(compiled, {sourceText: true})]
      });
      for (const [index, {id, kernel}] of computeNodes.entries()) {
        const [pipeline] = createPipeline.mock.calls[index];
        expect(kernel).toEqual({
          entryPoint: 'main',
          workgroupSize: [256, 1, 1],
          bindings: pipeline.shaderLayout?.bindings,
          source: pipeline.shader.source
        });
        expect(kernel?.bindings.map(binding => binding.name)).toEqual(expectedBindingNames[index]);
        expect(kernel?.source).toContain('fn main');
        // Each binding's layout type matches the access its WGSL declaration states.
        for (const binding of kernel?.bindings ?? []) {
          const access = new RegExp(`var<storage, (read|read_write)> ${binding.name}:`).exec(
            kernel?.source ?? ''
          )?.[1];
          expect(binding.type, `${id} ${binding.name}`).toBe(
            access === 'read' ? 'read-only-storage' : 'storage'
          );
        }

        const node = record.graphs[0].nodes.find(node => node.id === id);
        const source = record.refs.sources.find(source => source.id === node?.source);
        expect(node?.workgroupSize).toEqual([256, 1, 1]);
        expect(node?.declaredBindings).toEqual(kernel?.bindings);
        expect(node?.entryPoint ?? source?.entryPoint).toBe('main');
        expect(source?.text).toBe(kernel?.source);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});
