// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice, createVectorView} from '../../utils/gpu-contributor-test-utils';
import {
  GPUPointCloudNeighborhoods,
  GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods';
import {
  GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE,
  GPUPointCloudVoxelMerge
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-voxel-merge';
import {
  getGPUPointCloudVoxelCentroidsParameterValues,
  GPUPointCloudVoxelCentroids,
  type GPUPointCloudVoxelCentroidsProps
} from '../../../src/pointcloud-analysis/voxel-centroids/index';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  referenceNeighborhoods,
  referenceVoxelCentroids,
  VOXEL_FIXTURE_GRID_SIZE,
  VOXEL_FIXTURE_MASK,
  VOXEL_FIXTURE_PARAMETERS,
  VOXEL_FIXTURE_POSITIONS
} from './pointcloud-capabilities-oracle';

function createViews() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextView = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x3'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `caller-${nextView++}`, format, length);
  return {graph, view};
}

function createVoxelProps(pointCount = 15) {
  const {graph, view} = createViews();
  const props = {
    positions: view('float32x3', pointCount),
    mask: view('uint32', pointCount),
    parameters: view('float32', 4),
    gridSize: [3, 2, 2] as [number, number, number],
    output: {
      counts: view('uint32', 12),
      centroids: view('float32x3', 12),
      representatives: view('uint32', 12),
      status: {complete: view('uint32', 1)}
    }
  };
  return {graph, view, props};
}

it('voxel CPU reference covers interior faces, holes and an unequal-size block mean', () => {
  const result = referenceVoxelCentroids(
    VOXEL_FIXTURE_POSITIONS,
    VOXEL_FIXTURE_GRID_SIZE,
    VOXEL_FIXTURE_PARAMETERS,
    VOXEL_FIXTURE_MASK
  );
  expect(result.complete).toBe(1);
  expect(result.counts).toEqual([1, 5, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1]);
  expect(result.representatives).toEqual([
    1, 0, 0xffffffff, 10, 0xffffffff, 0xffffffff, 11, 0xffffffff, 13, 0xffffffff, 0xffffffff, 2
  ]);
  expect(result.centroids.slice(0, 9)).toEqual([
    -2,
    -1,
    -4,
    Math.fround(0.65),
    Math.fround(-0.2),
    -3,
    0,
    0,
    0
  ]);
});

it('voxel grid packer validates the values it will actually upload', () => {
  const pack = getGPUPointCloudVoxelCentroidsParameterValues;
  expect(pack({voxelSize: 2})).toEqual(Float32Array.of(0, 0, 0, 2));
  expect(pack({origin: [-2, -1, -4], voxelSize: 2})).toEqual(VOXEL_FIXTURE_PARAMETERS);
  const invalidOrigin = [0, 0] as unknown as [number, number, number];
  expect(() => pack({origin: invalidOrigin, voxelSize: 1})).toThrow(
    /^gpu-pointcloud-voxel-centroids origin must have exactly three coordinates/
  );
  expect(() => pack({origin: [0, 1e40, 0], voxelSize: 1})).toThrow(
    /^gpu-pointcloud-voxel-centroids origin coordinates must be finite in float32/
  );
  for (const voxelSize of [0, -1, 2 ** -127, 1e40, NaN]) {
    expect(() => pack({voxelSize})).toThrow(
      /^gpu-pointcloud-voxel-centroids voxelSize must be a positive normal finite float32/
    );
  }
});

it('voxel construction refuses malformed views, shape, unsupported status, and aliasing', () => {
  const {props, view} = createVoxelProps();
  const refuse = (overrides: Partial<GPUPointCloudVoxelCentroidsProps>, message: string) => {
    expect(() => new GPUPointCloudVoxelCentroids({...props, ...overrides})).toThrow(
      `gpu-pointcloud-voxel-centroids ${message}`
    );
  };
  refuse({gridSize: undefined}, 'gridSize must have exactly three dimensions');
  refuse({gridSize: [3, 0, 2]}, 'gridSize[1] must be an integer in [1, 16777216]');
  refuse({gridSize: [65536, 65536, 1]}, 'gridSize voxel count must be at most 4294967294');
  refuse({parameters: view('float32', 3)}, 'parameters must have 4 rows');
  refuse({mask: view('uint32', 14)}, 'mask must have 15 rows');
  refuse(
    {positions: view('uint32', 15) as unknown as typeof props.positions},
    'positions must have format float32x3'
  );
  refuse(
    {positions: view('float32x3', 16777217)},
    'positions.length must be an integer in [0, 16777216]'
  );
  refuse({output: undefined}, 'output must be given');
  refuse({output: {...props.output, status: undefined!}}, 'output.status must be given');
  refuse(
    {output: {...props.output, counts: view('uint32', 11)}},
    'output.counts must have 12 rows'
  );
  refuse(
    {output: {...props.output, centroids: view('float32x3', 11)}},
    'output.centroids must have 12 rows'
  );
  refuse(
    {output: {...props.output, representatives: view('uint32', 11)}},
    'output.representatives must have 12 rows'
  );
  refuse(
    {output: {...props.output, status: {complete: view('uint32', 2)}}},
    'output.status.complete must have 1 rows'
  );
  expect(
    () =>
      new GPUPointCloudVoxelCentroids({
        ...props,
        output: {...props.output, representatives: props.output.counts}
      })
  ).toThrow(/^gpu-pointcloud-voxel-centroids .*output\.(counts|representatives)/);
  const unsupportedStatus = {...props.output.status, overflow: view('uint32', 1)};
  refuse({output: {...props.output, status: unsupportedStatus}}, 'output.status.overflow');
  refuse(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    'does not support longitude-latitude'
  );
  const geographicFrame = {id: 'degrees', kind: 'crs', crs: 'EPSG:4326'} as const;
  refuse(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none', frame: geographicFrame}},
    'does not support the none metric'
  );
  refuse(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native', frame: geographicFrame}},
    'frame units'
  );
});

it.each([
  0, 15, 513
])('voxel graph is bounded and captures views and grid shape for %i rows', pointCount => {
  const {graph, props, view} = createVoxelProps(pointCount);
  recordWGSLKernelNodes(graph);
  const complete = props.output.status.complete;
  const contributor = new GPUPointCloudVoxelCentroids({...props, id: 'capture'});
  props.gridSize[0] = 99;
  props.output.status.complete = view('uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(contributor.props.output.status.complete).toBe(complete);
  expect(contributor.props.gridSize).toEqual([3, 2, 2]);
  expect(getWGSLKernelNodeRecord(graph, 'capture-grid-status')?.body).toContain(
    'writeComplete(0u, u32(validVoxelGrid()));'
  );
  if (pointCount === 0) {
    expect(nodes.map(node => node.id)).toEqual(['capture-grid-status', 'capture-empty']);
  } else {
    expect(getWGSLKernelNodeRecord(graph, 'capture-bin')?.source).toContain('vec3u(3u, 2u, 2u)');
    expect(getWGSLKernelNodeRecord(graph, 'capture-tree-level-1')?.source).toContain(
      `writeMeanTree(${pointCount}u + index`
    );
    expect(getWGSLKernelNodeRecord(graph, 'capture-publish')?.source).toContain('begin /= 2u');
  }
});

it.each([
  false,
  true
])('keeps a packed one-word part certificate with chunked fields %s', chunked => {
  const {graph, props, view} = createVoxelProps();
  const primary = props.output;
  const output = {
    counts: view('uint32', 12),
    centroids: view('float32x3', 12),
    representatives: view('uint32', 12),
    status: view('uint32', 12)
  };
  const options = {
    partitionPolicy: 'disjoint-owned-rows' as const,
    output,
    parts: [
      {
        ...primary,
        counts: chunked
          ? createVectorView('part-counts', 'uint32', [primary.counts])
          : primary.counts,
        sourceRowOffset: 0
      }
    ]
  };
  const merge = new GPUPointCloudVoxelMerge(options);
  primary.status.complete = view('uint32', 2);
  expect(merge.props.parts[0].status?.complete?.length).toBe(1);
  const nodes = merge.getCommandNodes(graph);
  expect(nodes.some(node => node.id.endsWith('-part-completeness-0-chunk-0'))).toBe(true);
  expect(nodes.length).toBeLessThanOrEqual(merge.estimatedCommandNodeCount);
  expect(GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE).toBe(4);
  expect(() => new GPUPointCloudVoxelMerge(options)).toThrow(
    'gpu-pointcloud-voxel-merge parts[0].status.complete must have 1 rows'
  );
});

it('wide capacity is opt-in, bounded, and still infers only a whole packed stride', () => {
  const {view} = createViews();
  const options = (capacity: number) => ({
    positions: view('float32x3', 4),
    queryRows: view('uint32', 2),
    radius: 1,
    output: {
      indices: view('uint32', capacity * 2),
      squaredDistances: view('float32', capacity * 2),
      counts: view('uint32', 2),
      status: view('uint32', 2)
    }
  });
  expect(() => new GPUPointCloudNeighborhoods({...options(65), capacity: 65})).toThrow(
    'gpu-pointcloud-neighborhoods capacity must be an integer in [1, 64]'
  );
  expect(() => new GPUPointCloudNeighborhoods({...options(65), strategy: 'cooperative'})).toThrow(
    'gpu-pointcloud-neighborhoods capacity inferred from 130 slots / 2 query rows must be an integer in [1, 64]'
  );
  const wideOptions = (capacity: number) => ({
    ...options(capacity),
    strategy: 'cooperative-wide' as const
  });
  for (const capacity of [0, 257, 65.5]) {
    expect(() => new GPUPointCloudNeighborhoods({...wideOptions(capacity), capacity})).toThrow(
      'gpu-pointcloud-neighborhoods capacity must be an integer in [1, 256]'
    );
  }
  expect(() => new GPUPointCloudNeighborhoods(wideOptions(65.5))).toThrow(
    'gpu-pointcloud-neighborhoods capacity inferred from 131 slots / 2 query rows must be an integer in [1, 256]'
  );
  const inferred = new GPUPointCloudNeighborhoods(wideOptions(65));
  expect(inferred.outputNeighbors.capacity).toBe(65);
  const maximum = GPU_POINT_CLOUD_MAXIMUM_WIDE_NEIGHBOR_CAPACITY;
  const contributor = new GPUPointCloudNeighborhoods({...wideOptions(maximum), capacity: maximum});
  expect(contributor.props.capacity).toBe(256);
  expect(
    () =>
      new GPUPointCloudNeighborhoods({
        ...wideOptions(maximum),
        capacity: maximum,
        queryRows: view('uint32', 2 ** 32 / maximum)
      })
  ).toThrow(
    'gpu-pointcloud-neighborhoods query count x capacity must be an integer in [0, 4294967295]'
  );
});

it('neighborhood oracle excludes self, includes exact-radius ties and reports all radius matches', () => {
  const positions = Float32Array.of(0, 0, 0, 2, 0, 0, -2, 0, 0, 0, 1, 0);
  expect(referenceNeighborhoods(positions, Uint32Array.of(0), 2, 2)).toEqual({
    indices: [3, 1],
    squaredDistances: [1, 4],
    counts: [3],
    status: [2]
  });
});

it('the exact voxel oracle excludes a float32-representable outer face', () => {
  const size = Math.fround(0.9);
  const outerFace = 3 * size - 2;
  expect(Math.fround(outerFace)).toBe(outerFace);
  const result = referenceVoxelCentroids(
    Float32Array.of(outerFace, 0, 0),
    [3, 1, 1],
    Float32Array.of(-2, 0, 0, size)
  );
  expect(result.counts).toEqual([0, 0, 0]);
  expect(result.complete).toBe(1);
});

it('the neighborhood oracle compares dyadic distances before rounding the stored words', () => {
  const points = Float32Array.of(0, 0, 0, 1, 2 ** -28, 0, 1, 2 ** -13, 0, 1, 0, 0);
  expect(referenceNeighborhoods(points, Uint32Array.of(0), 1, 1)).toEqual({
    indices: [3],
    squaredDistances: [1],
    counts: [1],
    status: [0]
  });
  expect(referenceNeighborhoods(points, Uint32Array.of(0), 2, 3)).toEqual({
    indices: [3, 1, 2],
    squaredDistances: [1, 1, 1],
    counts: [3],
    status: [0]
  });
});
