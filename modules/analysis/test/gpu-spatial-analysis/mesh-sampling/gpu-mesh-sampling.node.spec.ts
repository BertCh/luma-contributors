// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  getGPUMeshSamplingParameterValues,
  GPUMeshSampling,
  GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT
} from '../../../src/gpu-spatial-analysis/mesh-sampling/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  COLLINEAR_POSITIONS,
  createMeshSamplingOutput,
  CYCLIC_TRIANGLES,
  MESH_FRAME,
  SUBNORMAL_AREA_POSITIONS,
  WEIGHTED_MESH
} from './mesh-sampling-fixture';
import {createMeshSamplingReference, getMeshAreaReference} from './mesh-sampling-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph, triangleCapacity = 7, outputCapacity = 4) {
  const allocate = <Format extends VertexFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, name, format, length);
  const mesh = {
    frame: MESH_FRAME,
    positions: allocate('mesh-positions', 'float32x3', 7),
    triangles: allocate('mesh-triangles', 'uint32x3', triangleCapacity),
    status: {
      count: allocate('mesh-count', 'uint32', 1),
      requiredCount: allocate('mesh-required-count', 'uint32', 1),
      vertexCount: allocate('mesh-vertex-count', 'uint32', 1),
      requiredVertexCount: allocate('mesh-required-vertex-count', 'uint32', 1),
      overflow: allocate('mesh-overflow', 'uint32', 1),
      complete: allocate('mesh-complete', 'uint32', 1)
    }
  };
  return {
    allocate,
    props: {
      id: 'test-mesh-samples',
      mesh,
      sampleCount: 3,
      parameters: allocate('parameters', 'uint32', 3),
      output: createMeshSamplingOutput(allocate, outputCapacity)
    }
  };
}

it('uses 3D area, skips zero-area intervals and evaluates weights in indexed vertex order', () => {
  const {positions, triangles, liveTriangleCount, liveVertexCount} = WEIGHTED_MESH;
  expect(
    getMeshAreaReference(positions, triangles.slice(0, liveTriangleCount), liveVertexCount)
  ).toEqual([0, 1, 0, 4, 0]);
  const reference = createMeshSamplingReference(
    positions,
    triangles,
    liveVertexCount,
    liveTriangleCount
  );
  expect(reference(0, 0.25, 0.5)).toEqual({
    sourceTriangleRow: 1,
    barycentricCoordinates: [0.25, 0.25, 0.5],
    positions: [0.5, 0.5, 0]
  });
  expect(reference(0.2, 0.75, 0.625)).toEqual({
    sourceTriangleRow: 3,
    barycentricCoordinates: [0.375, 0.25, 0.375],
    positions: [10, 0.75, 4]
  });
  expect(reference(1 - 2 ** -32, 1 - 2 ** -24, 2 ** -24)?.sourceTriangleRow).toBe(3);
  expect(
    createMeshSamplingReference(positions, triangles, liveVertexCount, 1)(0, 0.25, 0.5)
  ).toBeNull();
  expect(getMeshAreaReference(positions, [[0, 1, 6]], liveVertexCount)).toEqual([0]);
});

it('distinguishes rounded false area from a positive area below the float32 normal range', () => {
  expect(getMeshAreaReference(COLLINEAR_POSITIONS, CYCLIC_TRIANGLES, 3)).toEqual([0, 0, 0]);
  const roundedSecondY = Math.fround(COLLINEAR_POSITIONS[1][1] - COLLINEAR_POSITIONS[0][1]);
  const roundedSecondX = Math.fround(COLLINEAR_POSITIONS[1][0] - COLLINEAR_POSITIONS[0][0]);
  expect(Math.fround(roundedSecondX * 3 - roundedSecondY)).toBe(-(2 ** -22));
  expect(getMeshAreaReference(SUBNORMAL_AREA_POSITIONS, [[0, 1, 2]], 3)).toEqual([2 ** -129]);
});

it('demonstrates the constant-axis drift from adding weighted float32 coordinates', () => {
  const easting = 10_000_000;
  const epsilon = 2 ** -24;
  const round = Math.fround;
  const firstProduct = round((1 - 2 * epsilon) * easting);
  const smallerProduct = round(epsilon * easting);
  expect(round(round(firstProduct + smallerProduct) + smallerProduct)).toBe(easting + 1);
});

it('packs full-width seed, scenario and base ID and rejects reserved or invalid words', () => {
  expect(getGPUMeshSamplingParameterValues(0xffffffff, 0x80000001, 0xfffffffe)).toEqual(
    new Uint32Array([0xffffffff, 0x80000001, 0xfffffffe])
  );
  expect(getGPUMeshSamplingParameterValues(0)).toEqual(new Uint32Array([0, 0, 0]));
  expect(() => getGPUMeshSamplingParameterValues(2 ** 32)).toThrow(
    /^mesh-sampling seed .*\[0, 4294967295\]/
  );
  expect(() => getGPUMeshSamplingParameterValues(0, 1.5)).toThrow(
    /^mesh-sampling scenario .*\[0, 4294967295\]/
  );
  expect(() => getGPUMeshSamplingParameterValues(0, 0, 0xffffffff)).toThrow(
    /^mesh-sampling sampleIdOffset .*\[0, 4294967294\]/
  );
});

it('validates mesh frames, packed inputs and capacities', () => {
  const {props, allocate} = createProps(new GPUCommandGraph(device));
  const construct = (overrides: object) =>
    Reflect.construct(GPUMeshSampling, [{...props, ...overrides}]);
  expect(() => construct({mesh: undefined})).toThrow(/^test-mesh-samples mesh must be a mesh port/);
  expect(() =>
    construct({mesh: {...props.mesh, frame: {...MESH_FRAME, axes: ['lon', 'lat', 'z']}}})
  ).toThrow(/^test-mesh-samples frame.axes must describe Cartesian/);
  expect(() =>
    construct({mesh: {...props.mesh, frame: {...MESH_FRAME, units: ['meters', 'meters', 'feet']}}})
  ).toThrow(/^test-mesh-samples frame.units must share one linear scale/);
  expect(() =>
    construct({mesh: {...props.mesh, positions: allocate('wrong-positions', 'float32x2', 7)}})
  ).toThrow(/^test-mesh-samples positions .*float32x3/);
  expect(() =>
    construct({mesh: {...props.mesh, triangles: allocate('wrong-triangles', 'uint32x2', 7)}})
  ).toThrow(/^test-mesh-samples triangles .*uint32x3/);
  expect(() =>
    construct({
      mesh: {
        ...props.mesh,
        triangles: allocate('large-triangles', 'uint32x3', GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1)
      }
    })
  ).toThrow(/^test-mesh-samples mesh.triangles.length .*\[0, 8388608\]/);
  expect(() =>
    construct({
      mesh: {
        ...props.mesh,
        positions: allocate('large-positions', 'float32x3', GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1)
      }
    })
  ).toThrow(/^test-mesh-samples mesh.positions.length .*\[0, 8388608\]/);
  expect(() =>
    construct({mesh: {...props.mesh, status: {...props.mesh.status, count: undefined}}})
  ).toThrow(/^test-mesh-samples status.count must be one packed uint32/);
  expect(() => construct({sampleCount: -1})).toThrow(
    /^test-mesh-samples sampleCount .*\[0, 8388608\]/
  );
  expect(() => construct({sampleCount: GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1})).toThrow(
    /^test-mesh-samples sampleCount .*\[0, 8388608\]/
  );
  expect(() => construct({parameters: allocate('float-parameters', 'float32', 3)})).toThrow(
    /^test-mesh-samples parameters .*uint32/
  );
  expect(() => construct({parameters: allocate('short-parameters', 'uint32', 2)})).toThrow(
    /^test-mesh-samples parameters must have 3 rows/
  );
});

it('refuses missing, unsupported, mis-sized and aliased caller destinations', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph);
  const {output} = props;
  const construct = (replacement: unknown) =>
    Reflect.construct(GPUMeshSampling, [{...props, output: replacement}]);
  expect(() => construct(undefined)).toThrow(/^test-mesh-samples output must provide caller-owned/);
  expect(() => construct({...output, ids: undefined})).toThrow(
    /^test-mesh-samples output.ids .*packed view/
  );
  expect(() =>
    construct({
      ...output,
      ids: allocate('large-ids', 'uint32', GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT + 1)
    })
  ).toThrow(/^test-mesh-samples output.ids.length .*\[0, 8388608\]/);
  expect(() => construct({...output, status: undefined})).toThrow(
    /^test-mesh-samples output.status must/
  );
  expect(() => construct({...output, status: null})).toThrow(
    /^test-mesh-samples output.status must/
  );
  expect(() => construct({...output, status: 0})).toThrow(/^test-mesh-samples output.status must/);
  expect(() =>
    construct({...output, status: {...output.status, candidateOverflow: output.status.complete}})
  ).toThrow(/^test-mesh-samples output.status.candidateOverflow has no writer/);
  for (const [field, format] of [
    ['positions', 'float32x3'],
    ['sourceTriangleRows', 'uint32'],
    ['barycentricCoordinates', 'float32x3'],
    ['validity', 'uint32']
  ] as const) {
    expect(() => construct({...output, [field]: allocate(`short-${field}`, format, 2)})).toThrow(
      `test-mesh-samples output.${field} must have 4 rows`
    );
  }
  const longStatus = allocate('long-status', 'uint32', 2);
  for (const field of Object.keys(output.status)) {
    expect(() => construct({...output, status: {...output.status, [field]: longStatus}})).toThrow(
      `test-mesh-samples output.status.${field} must have 1 rows`
    );
  }
  expect(() => construct({...output, status: {...output.status, invalidCount: undefined}})).toThrow(
    /^test-mesh-samples output.status.invalidCount/
  );
  const meshPositionPrefix = graph.createDataView(props.mesh.positions.buffer, {
    format: 'float32x3',
    length: 4
  });
  expect(() => construct({...output, positions: meshPositionPrefix})).toThrow(
    /^test-mesh-samples outputs must not share buffers with inputs: output.positions conflicts with mesh.positions/
  );
  expect(() => construct({...output, barycentricCoordinates: output.positions})).toThrow(
    /^test-mesh-samples .*output.positions.*output.barycentricCoordinates.*must not overlap/
  );
  const copyOnlyBuffer = graph.createTransientBuffer({
    id: 'copy-only',
    byteLength: 16,
    usage: Buffer.COPY_DST
  });
  const copyOnlyIds = graph.createDataView(copyOnlyBuffer, {format: 'uint32', length: 4});
  expect(() => construct({...output, ids: copyOnlyIds})).toThrow(
    /^test-mesh-samples output.ids buffer usage must include Buffer.STORAGE/
  );
});

it('allows aligned overlap between separate passes and skips binding unused columns', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph);
  const shared = allocate('shared-status', 'uint32', 3);
  const count = graph.createDataView(shared.buffer, {format: 'uint32', length: 1});
  const complete = graph.createDataView(shared.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const requiredCount = graph.createDataView(shared.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 8
  });
  const copyOnly = graph.createTransientBuffer({
    id: 'copy-only-columns',
    byteLength: 84,
    usage: Buffer.COPY_DST
  });
  const normals = graph.createDataView(copyOnly, {format: 'float32x3', length: 7});
  const sourceRows = graph.createDataView(copyOnly, {format: 'uint32', length: 7});
  const mesh = {
    ...props.mesh,
    normals,
    vertexSourceRows: sourceRows,
    triangleSourceRows: sourceRows
  };
  const output = {...props.output, status: {...props.output.status, count, complete}};
  const sampler = new GPUMeshSampling({...props, mesh, output});
  expect(sampler.getCommandNodes(graph).length).toBeGreaterThan(0);
  expect(
    () =>
      new GPUMeshSampling({
        ...props,
        output: {...output, status: {...output.status, requiredCount}}
      })
  ).toThrow(/^test-mesh-samples .*aligned binding byte ranges must not overlap/);
  expect(
    () =>
      new GPUMeshSampling({
        ...props,
        output: {...output, status: {...output.status, complete: count}}
      })
  ).toThrow(/^test-mesh-samples .*logical byte ranges must not overlap/);
  const emptyKeys = graph.createDataView(copyOnly, {format: 'uint32', length: 0});
  const emptyVectors = graph.createDataView(copyOnly, {format: 'float32x3', length: 0});
  const emptyOutput = {
    ...output,
    ids: emptyKeys,
    sourceTriangleRows: emptyKeys,
    validity: emptyKeys,
    positions: emptyVectors,
    barycentricCoordinates: emptyVectors
  };
  expect(() => new GPUMeshSampling({...props, mesh, output: emptyOutput})).not.toThrow();
});

it('snapshots nested destinations and mesh ports, and emits bounded kernels and scan stages', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph, 259);
  const sampler = new GPUMeshSampling(props);
  const originalPositions = props.output.positions;
  const originalComplete = props.output.status.complete;
  const originalTriangles = props.mesh.triangles;
  props.sampleCount = 900;
  props.output.positions = allocate('replacement-positions', 'float32x3', 1);
  props.output.status.complete = allocate('replacement-complete', 'uint32', 1);
  props.mesh.triangles = allocate('replacement-triangles', 'uint32x3', 1);
  const nodes = sampler.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(sampler.estimatedCommandNodeCount);
  const samplerNodes = nodes.filter(node => node.workload?.operation === 'GPUMeshSampling');
  const kernels = getParsedKernelSources(samplerNodes);
  const sampleSource = kernels.get(sampler.id);
  expect(sampleSource).toContain('upperBoundCumulativeAreas(0u, TRIANGLE_CAPACITY, areaThreshold)');
  expect(sampleSource).toContain('CounterRandomKey(seed, scenario, sampleId, 0u, 0u)');
  expect(sampleSource).toContain('meshPositionsOffset + 3u * vertexRow');
  expect(kernels.constantsById.get(sampler.id)).toMatchObject({
    SAMPLE_COUNT: 3,
    TRIANGLE_CAPACITY: 259
  });
  expect(kernels.constantsById.get(sampler.id)).not.toHaveProperty('SAMPLE_ID_OFFSET');
  expect(kernels.get(`${sampler.id}-measure-triangles`)).toContain(
    'return orientExactDeterminant(first, second, third)'
  );
  expect(kernels.get(`${sampler.id}-read-mesh-status`)).toContain(
    'parameters[parametersOffset + 2u]'
  );
  expect(kernels.constantsById.get(`${sampler.id}-read-mesh-status`)).toMatchObject({
    MAXIMUM_SAMPLE_ID_BASE: 0xfffffffc
  });
  expect(samplerNodes.find(node => node.id === sampler.id)?.resources).toEqual(
    expect.arrayContaining([
      {buffer: originalPositions, usage: 'storage-read-write'},
      {buffer: originalTriangles, usage: 'storage-read'}
    ])
  );
  expect(samplerNodes.find(node => node.id === `${sampler.id}-publish-status`)?.resources).toEqual(
    expect.arrayContaining([{buffer: originalComplete, usage: 'storage-read-write'}])
  );
  expect(nodes.map(node => node.id)).toEqual(
    expect.arrayContaining([
      `${sampler.id}-internal-area-scan-low-level-0-scan`,
      `${sampler.id}-internal-area-scan-carry-0`,
      `${sampler.id}-internal-area-scan-high-level-0-scan`
    ])
  );
  expect(() => sampler.getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^test-mesh-samples views must belong to the target graph/
  );
});

it('uses no row bindings for zero capacities and bounds maximal graph declaration', () => {
  const emptyGraph = new GPUCommandGraph(device);
  const empty = createProps(emptyGraph, 1, 0);
  empty.props.mesh.positions = empty.allocate('empty-positions', 'float32x3', 0);
  const emptySampler = new GPUMeshSampling(empty.props);
  const emptyNodes = emptySampler.getCommandNodes(emptyGraph);
  const emptyKernels = getParsedKernelSources(emptyNodes);
  expect(emptyKernels.get(`${emptySampler.id}-publish-counts`)).toContain('return vec2<u32>(0u)');
  expect(emptyKernels.get(`${emptySampler.id}-publish-counts`)).not.toContain(
    'var<storage, read_write> sampleIds'
  );
  expect(emptyKernels.has(emptySampler.id)).toBe(false);
  expect(emptyKernels.has(`${emptySampler.id}-measure-triangles`)).toBe(false);

  const maximumGraph = new GPUCommandGraph(device);
  const maximum = createProps(maximumGraph, GPU_MESH_SAMPLING_MAXIMUM_ROW_COUNT);
  const maximumSampler = new GPUMeshSampling(maximum.props);
  expect(maximumSampler.getCommandNodes(maximumGraph).length).toBeLessThanOrEqual(
    maximumSampler.estimatedCommandNodeCount
  );
});
