// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {
  GPUSemanticVoxelFusion,
  type GPUSemanticVoxelFusionPointQuery,
  type GPUSemanticVoxelFusionProps
} from '../../../src/raster-analysis/voxelization/semantic-voxel-fusion/gpu-semantic-voxel-fusion';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createPointQueryDenseLattice,
  POINT_QUERY_INITIAL_CELLS,
  POINT_QUERY_POSITIONS,
  POINT_QUERY_SOURCE_IDS,
  samplePointQueryLattice
} from './semantic-voxel-point-query-oracle';

const devices: ReturnType<typeof createNullWebGPUDevice>[] = [];

afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function createFixture(pointCount = 2) {
  const device = createNullWebGPUDevice();
  devices.push(device);
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'uint32' | 'float32x3'>(
    id: string,
    format: Format,
    length: number
  ) => createTransientView(graph, id, format, length);
  const stateView = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}), {
      format,
      length
    });
  const pointQuery: GPUSemanticVoxelFusionPointQuery = {
    positions: view('query-positions', 'float32x3', pointCount),
    sourceIds: view('query-source-ids', 'uint32', pointCount),
    output: {
      attributes: view('query-out-attributes', 'float32', pointCount * 2),
      sourceIds: view('query-out-source-ids', 'uint32', pointCount),
      validity: view('query-out-validity', 'uint32', pointCount)
    }
  };
  const props: GPUSemanticVoxelFusionProps = {
    grid: {dimensions: [2, 1, 1], parameters: view('grid', 'float32', 4)},
    imageGrid: {width: 2, height: 1},
    cameraKind: 'perspective',
    splatCameraParameters: view('camera', 'float32', 24),
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: view('depth', 'float32', 2)}
    },
    featureCount: 2,
    values: view('values', 'float32', 4),
    occupancy: view('occupancy', 'uint32', 1),
    pointQuery,
    output: {
      mean: stateView('mean', 'float32', 4),
      weightSum: stateView('weight-sum', 'float32', 2),
      validity: stateView('validity', 'uint32', 2),
      status: {
        invalidCount: view('invalid-count', 'uint32', 1),
        inputIncomplete: view('input-incomplete', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1),
        complete: view('complete', 'uint32', 1)
      }
    }
  };
  return {graph, pointQuery, props, stateView, view};
}

it('enumerates the x-fastest half-open cells and preserves duplicate IDs on independent rows', () => {
  const lattice = createPointQueryDenseLattice(POINT_QUERY_INITIAL_CELLS);
  const result = samplePointQueryLattice(
    POINT_QUERY_POSITIONS,
    POINT_QUERY_SOURCE_IDS,
    lattice,
    Uint32Array.of(0xffffffff, 8)
  );
  // Rows 0 and 1 share a source ID and land in different cells.
  const voxelZero = [0x80000000, 1, 0xc0800000, 0x41000000, 0xc0000000];
  const voxelOne = [0x3f800000, 0x40400000, 0x40a00000, 0xbf800000, 0x3e000000];
  const voxelFifteen = [0xc0e00000, 0x40000000, 0x3f000000, 0x40c00000, 0xc1000000];
  const voxelThirtyFive = [0x41100000, 0xc0400000, 0x3e800000, 0x41400000, 0x40800000];
  expect(result.attributes.slice(0, 25)).toEqual([
    ...voxelZero,
    ...voxelOne,
    ...voxelZero,
    ...voxelFifteen,
    ...voxelThirtyFive
  ]);
  expect(result.attributes.slice(25, 75)).toEqual(Array(50).fill(0x7fc00000));
  expect(result.attributes.slice(75)).toEqual(voxelThirtyFive);
  expect(result.validity).toEqual([1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
  expect(result.sourceIds).toEqual(Array.from(POINT_QUERY_SOURCE_IDS));
  const masked = samplePointQueryLattice(
    POINT_QUERY_POSITIONS,
    POINT_QUERY_SOURCE_IDS,
    lattice,
    Uint32Array.of(0xffffffff, 0)
  );
  expect(masked.validity.slice(3, 6)).toEqual([1, 0, 0]);
  expect(masked.validity[15]).toBe(0);
});

it('rejects malformed point-query records, incompatible formats and wrong row counts', () => {
  const {graph, props, pointQuery, view} = createFixture();
  const paddedPositions = graph.createDataView(
    view('padded-position-backing', 'float32x3', 3).buffer,
    {format: 'float32x3', length: 2, byteStride: 16}
  );
  for (const [query, message] of [
    [null, 'pointQuery must be an object'],
    [{...pointQuery, output: undefined}, 'pointQuery.output must be an object'],
    [{...pointQuery, positions: undefined}, 'pointQuery.positions must be one packed view'],
    [
      {...pointQuery, positions: paddedPositions},
      'pointQuery.positions must be packed, uint32-aligned float32x3 GPU data'
    ],
    [
      {...pointQuery, sourceIds: view('float-ids', 'float32', 2)},
      'pointQuery.sourceIds must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {...pointQuery, sourceIds: view('short-ids', 'uint32', 1)},
      'pointQuery.sourceIds must have 2 rows'
    ],
    [
      {
        ...pointQuery,
        output: {...pointQuery.output, attributes: view('wrong-attributes', 'uint32', 4)}
      },
      'pointQuery.output.attributes must be packed, uint32-aligned float32 GPU data'
    ],
    [
      {
        ...pointQuery,
        output: {...pointQuery.output, attributes: view('short-attributes', 'float32', 3)}
      },
      'pointQuery.output.attributes must have 4 rows'
    ],
    [
      {...pointQuery, output: {...pointQuery.output, sourceIds: undefined}},
      'pointQuery.output.sourceIds must be one packed view'
    ],
    [
      {...pointQuery, output: {...pointQuery.output, sourceIds: view('long-out-ids', 'uint32', 3)}},
      'pointQuery.output.sourceIds must have 2 rows'
    ],
    [
      {
        ...pointQuery,
        output: {...pointQuery.output, validity: view('float-validity', 'float32', 2)}
      },
      'pointQuery.output.validity must be packed, uint32-aligned uint32 GPU data'
    ],
    [
      {
        ...pointQuery,
        output: {...pointQuery.output, validity: view('short-validity', 'uint32', 1)}
      },
      'pointQuery.output.validity must have 2 rows'
    ]
  ] as const) {
    expect(
      () =>
        new GPUSemanticVoxelFusion({
          ...props,
          pointQuery: query as unknown as GPUSemanticVoxelFusionPointQuery
        })
    ).toThrow(`semantic-voxel-fusion ${message}`);
  }
});

it('enforces both query binding caps before declaring any point work', () => {
  const {props, pointQuery, view, stateView} = createFixture();
  expect(
    () =>
      new GPUSemanticVoxelFusion({
        ...props,
        pointQuery: {...pointQuery, positions: view('too-many-positions', 'float32x3', 2_796_203)}
      })
  ).toThrow(/^semantic-voxel-fusion pointQuery\.positions byte length must be at most 33554432/);
  expect(
    () =>
      new GPUSemanticVoxelFusion({
        ...props,
        featureCount: 64,
        values: view('wide-pixels', 'float32', 128),
        output: {...props.output, mean: stateView('wide-mean', 'float32', 128)},
        pointQuery: {...pointQuery, positions: view('wide-query', 'float32x3', 131_073)}
      })
  ).toThrow(
    /^semantic-voxel-fusion pointQuery\.output\.attributes byte length must be at most 33554432/
  );
});

it('rejects query output aliases of inputs, resident state and overlapping result bindings', () => {
  const {graph, props, pointQuery, view} = createFixture();
  const withOutput = (output: Partial<GPUSemanticVoxelFusionPointQuery['output']>) =>
    new GPUSemanticVoxelFusion({
      ...props,
      pointQuery: {...pointQuery, output: {...pointQuery.output, ...output}}
    });
  expect(() => withOutput({sourceIds: pointQuery.sourceIds})).toThrow(
    /^semantic-voxel-fusion outputs must not share buffers with inputs: pointQuery\.output\.sourceIds conflicts with pointQuery\.sourceIds/
  );
  expect(() => withOutput({attributes: props.output.mean})).toThrow(
    /^semantic-voxel-fusion .*pointQuery\.output\.attributes.*output\.mean/
  );
  expect(() => withOutput({sourceIds: pointQuery.output.validity})).toThrow(
    /^semantic-voxel-fusion .*pointQuery\.output.*logical byte ranges must not overlap/
  );
  const shared = view('shared-query-result', 'float32', 6).buffer;
  expect(() =>
    withOutput({
      attributes: graph.createDataView(shared, {format: 'float32', length: 4}),
      validity: graph.createDataView(shared, {format: 'uint32', length: 2, byteOffset: 16})
    })
  ).toThrow(
    /^semantic-voxel-fusion .*pointQuery\.output.*aligned binding byte ranges must not overlap/
  );
});

it('captures nested ports and declares a read-only gather after integration within eight bindings', () => {
  const {graph, props, pointQuery, view} = createFixture();
  const originalAttributes = pointQuery.output.attributes;
  const originalIds = pointQuery.output.sourceIds;
  const contributor = new GPUSemanticVoxelFusion(props);
  pointQuery.positions = view('later-positions', 'float32x3', 0);
  pointQuery.output.attributes = view('later-attributes', 'float32', 1);
  pointQuery.output.sourceIds = view('later-ids', 'uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  const kernels = getParsedKernelSources(nodes);
  const sampleId = 'semantic-voxel-fusion-sample-points';
  const lineageId = 'semantic-voxel-fusion-publish-point-source-ids';
  const source = kernels.get(sampleId) ?? '';
  const sampleIndex = nodes.findIndex(node => node.id === sampleId);
  const integrationIndex = nodes.findIndex(node => node.id === 'semantic-voxel-fusion-integrate');
  expect(integrationIndex).toBeGreaterThanOrEqual(0);
  expect(sampleIndex).toBeGreaterThan(integrationIndex);
  expect(contributor.estimatedCommandNodeCount).toBe(14);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(getStorageBindingCount(source)).toBe(8);
  expect(getStorageBindingCount(kernels.get(lineageId) ?? '')).toBe(2);
  expect(kernels.constantsById.get(sampleId)).toMatchObject({
    WIDTH: 2,
    HEIGHT: 1,
    DEPTH: 1,
    FEATURE_COUNT: 2
  });
  expect(source).toContain('getPointVoxelAxis(position.x, origin.x, size, WIDTH)');
  expect(source).toContain('var<storage, read> mean: array<u32>');
  const publishes = (id: string, view: GraphDataView) =>
    nodes
      .find(node => node.id === id)
      ?.resources?.some(
        resource =>
          'buffer' in resource &&
          resource.buffer === view &&
          resource.usage === 'storage-read-write'
      );
  expect(publishes(sampleId, originalAttributes)).toBe(true);
  expect(publishes(lineageId, originalIds)).toBe(true);
});

it('omits optional occupancy from the query kernel', () => {
  const nonempty = createFixture();
  const contributor = new GPUSemanticVoxelFusion({...nonempty.props, occupancy: undefined});
  const source =
    getParsedKernelSources(contributor.getCommandNodes(nonempty.graph)).get(
      'semantic-voxel-fusion-sample-points'
    ) ?? '';
  expect(getStorageBindingCount(source)).toBe(7);
  expect(source).not.toContain('occupancyOffset');
});

it('declares dense fusion with an empty packed view at the end of its buffer', () => {
  const empty = createFixture(0);
  const positions = empty.graph.createDataView(empty.pointQuery.positions.buffer, {
    format: 'float32x3',
    length: 0,
    byteOffset: 12
  });
  const emptyContributor = new GPUSemanticVoxelFusion({
    ...empty.props,
    pointQuery: {...empty.pointQuery, positions}
  });
  expect(emptyContributor.estimatedCommandNodeCount).toBe(12);
  const nodeIds = emptyContributor.getCommandNodes(empty.graph).map(node => node.id);
  expect(nodeIds).toContain('semantic-voxel-fusion-integrate');
  expect(nodeIds).toContain('semantic-voxel-fusion-publish-status');
  expect(nodeIds).not.toContain('semantic-voxel-fusion-sample-points');
  expect(nodeIds).not.toContain('semantic-voxel-fusion-publish-point-source-ids');
});

it('requires empty query views to belong to the fusion graph', () => {
  const empty = createFixture(0);
  const other = createFixture(0);
  const foreignPositions = other.graph.createDataView(other.pointQuery.positions.buffer, {
    format: 'float32x3',
    length: 0,
    byteOffset: 12
  });
  const contributor = new GPUSemanticVoxelFusion({
    ...empty.props,
    pointQuery: {...empty.pointQuery, positions: foreignPositions}
  });
  expect(() => contributor.getCommandNodes(empty.graph)).toThrow(
    /^semantic-voxel-fusion views must belong to the target graph/
  );
});

it('accepts caller-owned point positions using the former fusion scratch name', () => {
  const {graph, props, pointQuery} = createFixture();
  const positions = graph.createDataView(
    graph.importBuffer({
      id: 'semantic-voxel-fusion-positions',
      byteLength: 24,
      usage: Buffer.STORAGE
    }),
    {format: 'float32x3', length: 2}
  );
  const contributor = new GPUSemanticVoxelFusion({
    ...props,
    pointQuery: {...pointQuery, positions}
  });
  const nodes = contributor.getCommandNodes(graph);
  const sampleNode = nodes.find(node => node.id === 'semantic-voxel-fusion-sample-points');
  expect(
    sampleNode?.resources?.some(
      resource =>
        'buffer' in resource && resource.buffer === positions && resource.usage === 'storage-read'
    )
  ).toBe(true);
  const unprojectNode = nodes.find(
    node => node.id === 'semantic-voxel-fusion-internal-depth-unproject'
  );
  expect(
    unprojectNode?.resources?.some(
      resource =>
        'buffer' in resource &&
        'format' in resource.buffer &&
        resource.buffer.buffer.id === 'semantic-voxel-fusion-internal-positions'
    )
  ).toBe(true);
});

it('preflights the query storage binding count before declaring the fusion nodes', () => {
  const {graph, props} = createFixture();
  Object.assign(graph.device.limits, {maxStorageBuffersPerShaderStage: 7});
  const contributor = new GPUSemanticVoxelFusion({...props, id: 'semantic-points-limit'});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^semantic-points-limit pointQuery storage bindings must be at most 7/
  );
});
