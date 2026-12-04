// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT,
  GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT,
  GPUMeshMeasures,
  type GPUMeshMeasuresProps
} from '../../../src/gpu-spatial-analysis/mesh-measures/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {INPUT_STATUS_NAMES, makeMeshMeasuresOutput} from './mesh-measures-fixture';
import {
  COLLINEAR_TRIANGLE_ROTATIONS,
  DAMAGED_TETRAHEDRON,
  makeUnderflowVolumeShells,
  measureMeshReference,
  MESH_FRAME,
  MIXED_WINDING_TETRAHEDRON,
  NEAR_COLLINEAR_TRIANGLE,
  NEEDLE_TRIANGLE_ROTATIONS,
  OPEN_SHEET,
  PADDED_TETRAHEDRON,
  REVERSED_TETRAHEDRON,
  TETRAHEDRON,
  TETRAHEDRON_WITH_Y_VOLUME_TERM,
  TETRAHEDRON_WITH_Z_VOLUME_TERM,
  THREE_FACE_EDGE,
  TINY_TRIANGLE,
  TRANSLATED_TETRAHEDRON,
  UNWELDED_SHEET,
  WIDELY_SEPARATED_UNIT_TETRAHEDRA
} from './mesh-measures-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function makeProps(graph: GPUCommandGraph, vertexCount = 8, triangleCount = 6) {
  const allocate = <Format extends VertexFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, name, format, length);
  const status = Object.fromEntries(
    INPUT_STATUS_NAMES.map(name => [name, allocate(`mesh-${name}`, 'uint32', 1)])
  );
  const props: GPUMeshMeasuresProps = {
    mesh: {
      frame: MESH_FRAME,
      positions: allocate('positions', 'float32x3', vertexCount),
      triangles: allocate('triangles', 'uint32x3', triangleCount),
      status: status as GPUMeshMeasuresProps['mesh']['status']
    },
    output: makeMeshMeasuresOutput(allocate)
  };
  return {allocate, props};
}

it('matches hand-derived face area, bounds, sign and indexed edge multiplicities', () => {
  const area = 13 + Math.sqrt(61);
  const closed = {
    minimum: [0, 0, 0],
    maximum: [2, 3, 4],
    boundaryEdgeCount: 0,
    nonManifoldEdgeCount: 0,
    inconsistentWindingEdgeCount: 0,
    validity: 1,
    complete: 1,
    inputIncomplete: 0,
    invalidCount: 0
  };
  for (const scene of [TETRAHEDRON, REVERSED_TETRAHEDRON, PADDED_TETRAHEDRON]) {
    const result = measureMeshReference(scene);
    expect(result).toMatchObject({
      ...closed,
      signedVolume: scene === REVERSED_TETRAHEDRON ? -4 : 4
    });
    expect(result.area).toBeCloseTo(area, 13);
  }
  const translated = measureMeshReference(TRANSLATED_TETRAHEDRON);
  expect(translated).toMatchObject({
    minimum: [5_000_000, -6_000_000, 4_000_000],
    maximum: [5_000_002, -5_999_997, 4_000_004],
    validity: 1
  });
  expect(translated.signedVolume).toBeCloseTo(4, 7);
  expect(measureMeshReference(OPEN_SHEET)).toMatchObject({
    area: 6,
    minimum: [5, 1, 7],
    maximum: [8, 3, 7],
    boundaryEdgeCount: 4,
    nonManifoldEdgeCount: 0,
    inconsistentWindingEdgeCount: 0,
    signedVolume: NaN,
    validity: 0,
    complete: 1
  });
  expect(measureMeshReference(UNWELDED_SHEET)).toMatchObject({
    area: 6,
    boundaryEdgeCount: 6,
    validity: 0
  });
  expect(measureMeshReference(TINY_TRIANGLE)).toMatchObject({
    area: 2 ** -101,
    boundaryEdgeCount: 3,
    invalidCount: 0
  });
  expect(measureMeshReference(THREE_FACE_EDGE)).toMatchObject({
    area: 9,
    minimum: [0, -4, 0],
    maximum: [2, 2, 3],
    boundaryEdgeCount: 6,
    nonManifoldEdgeCount: 1,
    inconsistentWindingEdgeCount: 0,
    signedVolume: NaN,
    validity: 0,
    complete: 1
  });
  expect(measureMeshReference(MIXED_WINDING_TETRAHEDRON)).toMatchObject({
    ...closed,
    inconsistentWindingEdgeCount: 3,
    signedVolume: NaN,
    validity: 0
  });
  expect(measureMeshReference(DAMAGED_TETRAHEDRON)).toMatchObject({
    ...closed,
    signedVolume: NaN,
    validity: 0,
    complete: 0,
    invalidCount: 5
  });
});

it('pins the analytic scale, cyclic area and local-volume regressions', () => {
  for (const scene of NEEDLE_TRIANGLE_ROTATIONS) {
    expect(measureMeshReference(scene)).toMatchObject({
      area: 2 ** -7,
      boundaryEdgeCount: 3,
      invalidCount: 0,
      complete: 1,
      validity: 0
    });
  }
  for (const scene of [TETRAHEDRON_WITH_Y_VOLUME_TERM, TETRAHEDRON_WITH_Z_VOLUME_TERM]) {
    expect(measureMeshReference(scene)).toMatchObject({signedVolume: 4, validity: 1});
  }
  expect(measureMeshReference(WIDELY_SEPARATED_UNIT_TETRAHEDRA).signedVolume).toBeCloseTo(1 / 3, 7);
  expect(measureMeshReference(makeUnderflowVolumeShells()).signedVolume / 2 ** -120).toBeCloseTo(
    1,
    13
  );
});

it('distinguishes exact collinearity from a one-ULP perturbation', () => {
  for (const scene of COLLINEAR_TRIANGLE_ROTATIONS) {
    expect(measureMeshReference(scene)).toMatchObject({
      area: 0,
      boundaryEdgeCount: 0,
      invalidCount: 1,
      complete: 0,
      validity: 0
    });
  }
  expect(measureMeshReference(NEAR_COLLINEAR_TRIANGLE)).toMatchObject({
    area: 2 ** -48,
    boundaryEdgeCount: 3,
    invalidCount: 0,
    complete: 1,
    validity: 0
  });
});

it('refuses invalid mesh and destination shapes with the contributor ID and named limits', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = makeProps(graph);
  const {mesh, output} = props;
  const construct = (overrides: object) =>
    Reflect.construct(GPUMeshMeasures, [{...props, ...overrides}]);
  expect(() => construct({mesh: undefined})).toThrow(/^mesh-measures mesh must be a mesh port/);
  expect(() =>
    construct({mesh: {...mesh, frame: {...mesh.frame, axes: ['longitude', 'latitude', 'z']}}})
  ).toThrow(/^mesh-measures frame.axes must describe Cartesian/);
  for (const axes of [
    ['y', 'x', 'z'],
    ['northing', 'easting', 'up'],
    ['east', 'north', 'down']
  ]) {
    expect(() => construct({mesh: {...mesh, frame: {...mesh.frame, axes}}})).toThrow(
      /^mesh-measures mesh.frame.axes must use a right-handed storage order/
    );
  }
  expect(() =>
    construct({mesh: {...mesh, frame: {...mesh.frame, axes: ['y', 'z', 'x']}}})
  ).not.toThrow();
  expect(() =>
    construct({mesh: {...mesh, frame: {...mesh.frame, axes: ['north', 'east', 'down']}}})
  ).not.toThrow();
  expect(() =>
    construct({mesh: {...mesh, frame: {...mesh.frame, units: ['meters', 'meters', 'kilometers']}}})
  ).toThrow(/^mesh-measures frame.units must share one linear scale/);
  expect(() =>
    construct({
      mesh: {
        ...mesh,
        frame: {
          ...mesh.frame,
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle'
          }
        }
      }
    })
  ).toThrow(/^mesh-measures mesh.frame.spatialContext does not support longitude-latitude/);
  expect(() =>
    construct({mesh: {...mesh, positions: allocate('positions-wrong', 'float32x2', 8)}})
  ).toThrow(/^mesh-measures positions must be packed, uint32-aligned float32x3/);
  expect(() =>
    construct({mesh: {...mesh, triangles: allocate('triangles-wrong', 'uint32', 6)}})
  ).toThrow(/^mesh-measures triangles must be packed, uint32-aligned uint32x3/);
  const interleaved = graph.createDataView(allocate('interleaved', 'float32x4', 8).buffer, {
    format: 'float32x3',
    length: 8,
    byteStride: 16
  });
  expect(() => construct({mesh: {...mesh, positions: interleaved}})).toThrow(
    /^mesh-measures positions must be packed, uint32-aligned float32x3/
  );
  expect(() => construct({mesh: {...mesh, status: {...mesh.status, count: undefined}}})).toThrow(
    /^mesh-measures status.count must be one packed uint32 view/
  );
  expect(() =>
    construct({mesh: {...mesh, status: {...mesh.status, iterationLimitReached: mesh.status.count}}})
  ).toThrow(/^mesh-measures status.iterationCount must be one packed uint32 view/);
  expect(() =>
    construct({
      mesh: {...mesh, status: {...mesh.status, count: allocate('many-counts', 'uint32', 2)}}
    })
  ).toThrow(/^mesh-measures status.count must have 1 rows/);
  const tooManyVertices = allocate(
    'too-many-positions',
    'float32x3',
    GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT + 1
  );
  const tooManyFaces = allocate(
    'too-many-triangles',
    'uint32x3',
    GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT + 1
  );
  expect(() => construct({mesh: {...mesh, positions: tooManyVertices}})).toThrow(
    /^mesh-measures mesh.positions.length must be an integer in \[0, 8388608\]/
  );
  expect(() => construct({mesh: {...mesh, triangles: tooManyFaces}})).toThrow(
    /^mesh-measures mesh.triangles.length must be an integer in \[0, 1048576\]/
  );
  expect(() => construct({output: undefined})).toThrow(
    /^mesh-measures output must supply caller-owned views/
  );
  expect(() => construct({output: {...output, status: undefined}})).toThrow(
    /^mesh-measures output.status must supply one-row uint32 destinations/
  );
  expect(() =>
    construct({output: {...output, status: {...output.status, overflow: mesh.status.overflow}}})
  ).toThrow(/^mesh-measures output.status.overflow has no writer/);
  expect(() =>
    construct({output: {...output, status: {...output.status, complete: undefined}}})
  ).toThrow(/^mesh-measures output.status.complete must be one packed view/);
  expect(() => construct({output: {...output, minimum: output.area}})).toThrow(
    /^mesh-measures output.minimum must be packed, uint32-aligned float32x3/
  );
  expect(() =>
    construct({output: {...output, minimum: allocate('two-bounds', 'float32x3', 2)}})
  ).toThrow(/^mesh-measures output.minimum must have 1 rows/);
  expect(() => construct({output: {...output, signedVolume: output.area}})).toThrow(
    /^mesh-measures .*output.area.*output.signedVolume.*must not overlap/
  );
  expect(() => construct({output: {...output, validity: mesh.status.complete}})).toThrow(
    /^mesh-measures outputs must not share buffers with inputs: output.validity conflicts with mesh.status.complete/
  );
  expect(() => new GPUMeshMeasures(props).getCommandNodes(new GPUCommandGraph(device))).toThrow(
    /^mesh-measures views must belong to the target graph/
  );
});

it('protects unread mesh companions from writable output aliases', () => {
  const graph = new GPUCommandGraph(device);
  const {allocate, props} = makeProps(graph);
  const {mesh, output} = props;
  const smoothingStatus = {
    ...mesh.status,
    iterationCount: allocate('smoothing-iterations', 'uint32', 1),
    converged: allocate('smoothing-converged', 'uint32', 1),
    iterationLimitReached: allocate('smoothing-limit', 'uint32', 1)
  };
  expect(
    () =>
      new GPUMeshMeasures({
        mesh: {...mesh, status: smoothingStatus},
        output: {...output, validity: smoothingStatus.converged}
      })
  ).toThrow(/output.validity conflicts with mesh.status.converged/);

  const triangleSourceRows = allocate('triangle-source-rows', 'uint32', mesh.triangles.length);
  const sourceWord = graph.createDataView(triangleSourceRows.buffer, {format: 'uint32', length: 1});
  expect(
    () =>
      new GPUMeshMeasures({
        mesh: {...mesh, triangleSourceRows},
        output: {...output, validity: sourceWord}
      })
  ).toThrow(/output.validity conflicts with mesh.triangleSourceRows/);
});

it('requires one imported handle for disjoint writable views in a physical buffer', () => {
  const graph = new GPUCommandGraph(device);
  const {props} = makeProps(graph);
  const buffer = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  try {
    const first = graph.importBuffer(
      {id: 'first-import', byteLength: 260, usage: Buffer.STORAGE},
      buffer
    );
    const second = graph.importBuffer(
      {id: 'second-import', byteLength: 260, usage: Buffer.STORAGE},
      buffer
    );
    const makeProducer = (handle: typeof first) =>
      new GPUMeshMeasures({
        ...props,
        output: {
          ...props.output,
          area: graph.createDataView(first, {format: 'float32', length: 1}),
          signedVolume: graph.createDataView(handle, {
            format: 'float32',
            length: 1,
            byteOffset: 256
          })
        }
      });
    expect(() => makeProducer(second)).toThrow(
      /^mesh-measures output.signedVolume and output.area must use one graph handle for the same writable physical buffer/
    );
    expect(() => makeProducer(first).getCommandNodes(graph)).not.toThrow();
  } finally {
    buffer.destroy();
  }
});

it('declares the maximal capacity within the node budget and snapshots views before graph attachment', () => {
  const graph = new GPUCommandGraph(device);
  const {allocate, props} = makeProps(
    graph,
    GPU_MESH_MEASURES_MAXIMUM_VERTEX_COUNT,
    GPU_MESH_MEASURES_MAXIMUM_TRIANGLE_COUNT
  );
  const {mesh, output} = props;
  const mutableMesh = {...mesh, status: {...mesh.status}};
  const mutableOutput = {...output, status: {...output.status}};
  const producer = new GPUMeshMeasures({mesh: mutableMesh, output: mutableOutput});
  mutableMesh.positions = allocate('changed-positions', 'float32x3', 2);
  mutableMesh.status.count = allocate('changed-face-count', 'uint32', 1);
  mutableOutput.status.complete = allocate('changed-complete', 'uint32', 1);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  expect(
    nodes.filter(node => node.id.includes('sort-upper-endpoint-radix-digit-')).length
  ).toBeGreaterThan(6);
  expect(
    nodes.filter(node => node.id.includes('sort-lower-endpoint-radix-digit-')).length
  ).toBeGreaterThan(6);
  const sources = getParsedKernelSources(
    nodes.filter(node => node.workload?.operation === 'GPUMeshMeasures')
  );
  const source = [...sources.values()].join('\n');
  expect(source).toContain('const VERTEX_CAPACITY: u32 = 8388608u;');
  expect(source).toContain('const FACE_CAPACITY: u32 = 1048576u;');
  expect(source).toContain('corners < vec3<u32>(meshState[meshStateOffset + LIVE_VERTEX_COUNT])');
  expect(source).toContain('index + 2u < EDGE_COUNT && sameEdge(index, index + 2u)');
  expect(source).toContain('dot(displacement, normal)');
  expect(
    nodes.some(
      node =>
        node.id.endsWith('-volume-components-iteration-31-hook') &&
        node.type === 'compute' &&
        node.condition?.source === 'gpu'
    )
  ).toBe(true);
  const statusNode = nodes.find(node => node.id.endsWith('-capture-mesh-status'));
  const publishNode = nodes.find(node => node.id.endsWith('-publish-status'));
  expect(
    statusNode?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === mesh.status.count
    )
  ).toBe(true);
  expect(
    publishNode?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === output.status.complete
    )
  ).toBe(true);
});
