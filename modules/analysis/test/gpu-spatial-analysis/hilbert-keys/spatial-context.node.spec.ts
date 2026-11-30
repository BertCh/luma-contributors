// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {ComputePipeline} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import {GPUHilbertKeys} from '../../../src/gpu-spatial-analysis/hilbert-keys/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

const LONGITUDE_LATITUDE: GPUSpatialContext = {
  coordinateSpace: 'longitude-latitude',
  metric: 'great-circle',
  units: 'meters'
};
const LOCAL_FRAME: GPUSpatialContext = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'native',
  frame: {id: 'test-frame', kind: 'local-azimuthal-equidistant', origin: [10, 50]}
};

let serial = 0;
function view<
  Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32' | 'uint32x3'
>(graph: GPUCommandGraph, format: Format, length: number) {
  return createTransientView(graph, `view-${serial++}`, format, length);
}

it('GPUHilbertKeys accepts planar and plain longitude/latitude only', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'hilbert-keys'});
  const create = (spatialContext?: GPUSpatialContext) =>
    new GPUHilbertKeys({
      spatialContext,
      positions: view(graph, 'float32x2', 8),
      output: {keys: view(graph, 'uint32', 8)}
    });
  const plain: GPUSpatialContext = {coordinateSpace: 'longitude-latitude', metric: 'none'};
  expect(() => create(LONGITUDE_LATITUDE)).toThrow(/does not support the great-circle metric/);
  expect(create().spatialContext.coordinateSpace).toBe('planar');
  expect(create(plain).spatialContext.coordinateSpace).toBe('longitude-latitude');
  expect(create(LOCAL_FRAME).spatialContext.frame?.id).toBe('test-frame');
});

it('GPUHilbertKeys admits a caller read between the singleton sort and publication', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  const createPipeline = vi
    .spyOn(device, 'createComputePipeline')
    .mockImplementation(({id}) => ({id, destroy() {}}) as ComputePipeline);
  const graph = new GPUCommandGraph(device);
  const destination = view(graph, 'uint32', 65);
  const callerView = graph.createDataView(destination.buffer, {format: 'uint32', length: 1});
  const sortedRows = graph.createDataView(destination.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  try {
    graph.addComputePass({
      id: 'caller',
      dependsOn: ['h-sort-copy-pair'],
      resources: [{buffer: callerView, usage: 'storage-read'}],
      compile: () => ({encode: () => {}})
    });
    graph.add(
      new GPUHilbertKeys({
        id: 'h',
        positions: view(graph, 'float32x2', 1),
        bounds: view(graph, 'float32', 4),
        output: {keys: view(graph, 'uint32', 1), sortedRows}
      })
    );
    const compiled = graph.compile();
    try {
      expect(compiled.preflight.nodes.map(node => node.id)).toEqual([
        'h-keys',
        'h-sort-copy-pair',
        'caller',
        'h-publish-rows'
      ]);
    } finally {
      compiled.destroy();
    }
  } finally {
    createPipeline.mockRestore();
    device.destroy();
  }
});

it.each([
  1, 513
])('GPUHilbertKeys publishes both columns separately across layouts at %i rows', rowCount => {
  const device = createNullWebGPUDevice();
  try {
    const getPublications = (layout: 'separate' | 'adjacent' | 'shared-input') => {
      const graph = new GPUCommandGraph(device);
      const packed = view(graph, 'uint32', 2 * rowCount + 1);
      const first = graph.createDataView(packed.buffer, {format: 'uint32', length: rowCount});
      const second = graph.createDataView(packed.buffer, {
        format: 'uint32',
        length: rowCount,
        byteOffset: (rowCount + 1) * 4
      });
      const nodes = new GPUHilbertKeys({
        positions: view(graph, 'float32x2', rowCount),
        bounds: view(graph, 'float32', 4),
        output: {
          keys: layout === 'shared-input' ? first : view(graph, 'uint32', rowCount),
          sortedRows: layout === 'separate' ? view(graph, 'uint32', rowCount) : second,
          sortedKeys: layout === 'adjacent' ? first : view(graph, 'uint32', rowCount)
        }
      }).getCommandNodes(graph);
      return nodes.filter(node => node.id.includes('-publish-')).map(node => node.id);
    };

    const expected = ['hilbert-keys-publish-rows', 'hilbert-keys-publish-keys'];
    expect(getPublications('separate')).toEqual(expected);
    expect(getPublications('adjacent')).toEqual(expected);
    expect(getPublications('shared-input')).toEqual(expected);
  } finally {
    device.destroy();
  }
});
