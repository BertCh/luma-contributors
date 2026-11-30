// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import {
  GPUPointCloudVoxelMerge,
  getPointCloudAttributeComponents,
  type PointCloudAttributeFormat
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  flattenPointCloudAttribute,
  readPointCloudAttribute,
  writePointCloudAttribute
} from '../../src/pointcloud-analysis/operations/pointcloud-attribute';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

it('reports point-cloud components for packed formats and a JavaScript vertex-list format', () => {
  const commonJS: typeof import('@luma.gl/graph/gpu-data') = createRequire(import.meta.url)(
    '@luma.gl/graph/gpu-data'
  );
  for (const [format, components] of [
    ['float32', 1],
    ['float32x2', 2],
    ['float32x3', 3],
    ['float32x4', 4]
  ] as const) {
    expect(getPointCloudAttributeComponents(format)).toBe(components);
    expect(getGPUVectorFormatInfo(format).components).toBe(components);
    expect(commonJS.getGPUVectorFormatInfo(format).components).toBe(components);
  }
  const vertexList = 'vertex-list<float32x3>' as unknown as PointCloudAttributeFormat;
  expect(getPointCloudAttributeComponents(vertexList)).toBe(3);
  expect(getPointCloudAttributeComponents('bogusx4' as PointCloudAttributeFormat)).toBe(4);
});

it('flattens packed point-cloud rows at their byte offset and rejects a padded stride', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {buffer} = createTransientView(graph, 'attribute', 'float32', 10);
    const packed = graph.createDataView(buffer, {format: 'float32x3', length: 2, byteOffset: 4});
    const padded = graph.createDataView(buffer, {
      format: 'float32x3',
      length: 2,
      byteOffset: 4,
      byteStride: 16
    });
    const flattened = flattenPointCloudAttribute(graph, packed);
    expect(flattened).toMatchObject({format: 'float32', length: 6, byteOffset: 4});
    expect(flattened.buffer).toBe(buffer);
    expect(() => flattenPointCloudAttribute(graph, padded)).toThrow(
      'pointcloud-attribute attribute views must be tightly packed'
    );
  } finally {
    device.destroy();
  }
});

it('preserves JavaScript flattening of a vertex-list view with an explicit scalar stride', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const {buffer} = createTransientView(graph, 'attribute', 'float32', 10);
    const view = graph.createDataView(buffer, {
      format: 'vertex-list<float32x3>',
      length: 2,
      byteOffset: 4,
      rowByteLength: 4,
      byteStride: 4
    });
    const flattened = flattenPointCloudAttribute(
      graph,
      view as unknown as GraphDataView<PointCloudAttributeFormat>
    );
    expect(flattened).toMatchObject({format: 'float32', length: 2, byteOffset: 4});
    expect(flattened.buffer).toBe(buffer);
    const vectorStride = graph.createDataView(buffer, {
      format: 'vertex-list<float32x3>',
      length: 2,
      byteOffset: 4,
      rowByteLength: 12,
      byteStride: 12
    });
    expect(() =>
      flattenPointCloudAttribute(
        graph,
        vectorStride as unknown as GraphDataView<PointCloudAttributeFormat>
      )
    ).toThrow('pointcloud-attribute attribute views must be tightly packed');
  } finally {
    device.destroy();
  }
});

it('declares a voxel merge without attribute means', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const makeColumns = (id: string) => ({
      counts: createTransientView(graph, `${id}-counts`, 'uint32', 1),
      centroids: createTransientView(graph, `${id}-centroids`, 'float32x3', 1),
      representatives: createTransientView(graph, `${id}-representatives`, 'uint32', 1)
    });
    const nodes = new GPUPointCloudVoxelMerge({
      partitionPolicy: 'disjoint-owned-rows',
      parts: [{...makeColumns('input'), sourceRowOffset: 0}],
      output: {...makeColumns('output'), status: createTransientView(graph, 'status', 'uint32', 1)}
    }).getCommandNodes(graph);
    expect(nodes.map(node => node.id)).not.toContain('gpu-pointcloud-voxel-merge-attribute-clear');
    expect(nodes.length).toBeGreaterThan(1);
  } finally {
    device.destroy();
  }
});

// DPC-107: compound row and value expressions keep their meaning. Row `index + 1u` of a
// three-component attribute starts at word `(index + 1u) * 3u`; `index + 1u * 3u` would address
// `index + 3u`. The first component of `value + bias` is `(value + bias).x`, not `value + bias.x`.
it('readPointCloudAttribute and writePointCloudAttribute parenthesise compound arguments', () => {
  expect(readPointCloudAttribute('Values', 'index + 1u', 3)).toBe(
    'vec3f(readValues((index + 1u) * 3u + 0u), readValues((index + 1u) * 3u + 1u), readValues((index + 1u) * 3u + 2u))'
  );
  expect(readPointCloudAttribute('Values', 'index + 1u', 1)).toBe(
    'readValues((index + 1u) * 1u + 0u)'
  );
  expect(writePointCloudAttribute('Out', 'index + 1u', 'value + bias', 2)).toBe(
    'writeOut((index + 1u) * 2u + 0u, (value + bias).x);\nwriteOut((index + 1u) * 2u + 1u, (value + bias).y);'
  );
  expect(writePointCloudAttribute('Out', 'row', 'a * b', 1)).toBe(
    'writeOut(row * 1u + 0u, (a * b));'
  );
});

it('readPointCloudAttribute and writePointCloudAttribute leave plain identifiers unchanged', () => {
  // The text GPUPointCloudVoxelMerge emits today stays byte-identical.
  expect(readPointCloudAttribute('FirstMeans', 'index', 2)).toBe(
    'vec2f(readFirstMeans(index * 2u + 0u), readFirstMeans(index * 2u + 1u))'
  );
  expect(writePointCloudAttribute('NextAttributeMean', 'index', 'mean', 2)).toBe(
    'writeNextAttributeMean(index * 2u + 0u, mean.x);\nwriteNextAttributeMean(index * 2u + 1u, mean.y);'
  );
});
