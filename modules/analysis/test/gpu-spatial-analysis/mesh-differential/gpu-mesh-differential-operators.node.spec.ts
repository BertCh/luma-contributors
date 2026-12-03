// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VertexFormat} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  getGPUMeshDifferentialParameterValues,
  GPUMeshDifferentialOperators,
  GPUMeshDifferentialOperatorsOperation,
  type GPUMeshDifferentialOperatorsProps
} from '../../../src/gpu-spatial-analysis/mesh-differential/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {createMeshOutputs} from './mesh-differential-fixture';
import {
  assembleMeshReference,
  computeHeatDistanceReference,
  computeHeatPotentialReference,
  computeMeshFieldReference,
  createThinTriangle,
  ASYMMETRIC_TRIANGLE,
  DISCONNECTED_PATCH,
  OBTUSE_PATCH,
  RIGHT_TRIANGLE,
  RIGHT_TRIANGLE_SQUARE
} from './mesh-differential-reference';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createProps(graph: GPUCommandGraph, vertexCount = 4, triangleCount = 2) {
  const allocate = <Format extends VertexFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, name, format, length);
  const props = {
    positions: allocate('positions', 'float32x3', vertexCount),
    triangles: allocate('triangles', 'uint32x3', triangleCount),
    vertexValues: allocate('vertex-values', 'float32', vertexCount),
    faceVectors: allocate('face-vectors', 'float32x3', triangleCount),
    geodesic: {parameters: allocate('parameters', 'float32', 2), maximumIterations: 2},
    output: createMeshOutputs(allocate, vertexCount, triangleCount, {fields: true, heat: true})
  };
  return {allocate, props};
}

it('derives signed cotangents, linear gradients and mass-adjoint divergence on an obtuse patch', () => {
  const {stiffness, mass} = assembleMeshReference(OBTUSE_PATCH);
  expect(stiffness[0][1]).toBeCloseTo(1 / 4, 14);
  expect(stiffness[1][2]).toBeCloseTo(-2 / 3, 14);
  expect(stiffness[0][3]).toBe(0);
  expect(mass).toEqual([1 / 6, 1 / 6 + 1 / 4, 1 / 6 + 1 / 4, 1 / 4]);
  for (const row of stiffness)
    expect(row.reduce((total, value) => total + value, 0)).toBeCloseTo(0, 13);
  const nodalField = OBTUSE_PATCH.positions.map(([first, second]) => 2 * first - 3 * second + 5);
  const {gradients, divergence} = computeMeshFieldReference(OBTUSE_PATCH, nodalField, [
    [1, 2, 7],
    [0, 0, 0]
  ]);
  gradients
    .flat()
    .forEach((value, component) => expect(value).toBeCloseTo([2, -3, 0][component % 3], 13));
  [10.5, 0.6, -4.8, 0].forEach((expected, vertex) =>
    expect(divergence[vertex]).toBeCloseTo(expected, 13)
  );
  expect(divergence.reduce((total, value, vertex) => total + value * mass[vertex], 0)).toBeCloseTo(
    0,
    13
  );
});

it('grounds the source and leaves a disconnected triangle and isolated vertex undefined', () => {
  const result = computeHeatDistanceReference(DISCONNECTED_PATCH, 0, 1);
  expect(result[0]).toBe(0);
  // Symmetry gives a direction (1, 1, 0) / sqrt(2) and that linear potential fits the face.
  expect(result[1]).toBeCloseTo(Math.SQRT1_2, 14);
  expect(result[2]).toBeCloseTo(Math.SQRT1_2, 14);
  for (const distance of result.slice(3)) expect(distance).toBeNaN();
  expect(computeHeatDistanceReference(DISCONNECTED_PATCH, 6, 1).every(Number.isNaN)).toBe(true);
});

it('retains both heat directions in an exact tiny-time square solve', () => {
  const potential = computeHeatPotentialReference(RIGHT_TRIANGLE_SQUARE, 0, 1e-8);
  expect(potential[0]).toBe(0);
  expect(potential[1]).toBeCloseTo(Math.SQRT1_2, 13);
  expect(potential[2]).toBeCloseTo(Math.SQRT1_2, 13);
  expect(potential[3]).toBeCloseTo(Math.SQRT2, 13);
});

it('preserves the Poisson gradient across a single shift of an obtuse source potential', () => {
  const potential = computeHeatPotentialReference(ASYMMETRIC_TRIANGLE, 0, 1);
  expect(potential[0]).toBe(0);
  expect(potential[1]).toBeCloseTo(-1 / Math.sqrt(10), 13);
  expect(potential[2]).toBeCloseTo(5 / Math.sqrt(10), 13);
  const distances = computeHeatDistanceReference(ASYMMETRIC_TRIANGLE, 0, 1);
  expect(distances[1]).toBe(0);
  expect(distances[0]).toBeCloseTo(1 / Math.sqrt(10), 13);
  const {gradients} = computeMeshFieldReference(ASYMMETRIC_TRIANGLE, distances, [[0, 0, 0]]);
  expect(gradients[0][0]).toBeCloseTo(-1 / Math.sqrt(10), 13);
  expect(gradients[0][1]).toBeCloseTo(3 / Math.sqrt(10), 13);
});

it('distinguishes the one-step iterate from the converged triangle distances', () => {
  const distances = computeHeatDistanceReference(RIGHT_TRIANGLE, 1, 1);
  expect(distances[0]).toBeCloseTo(7 / Math.sqrt(58), 13);
  expect(distances[1]).toBe(0);
  expect(distances[2]).toBeCloseTo(10 / Math.sqrt(58), 13);
  expect(distances[0]).not.toBeCloseTo(0.5, 2);
});

it('independently applies the face cutoff and exposes the float32 singular grounded block', () => {
  const below = assembleMeshReference(createThinTriangle(2 ** -21));
  expect(below.faces[0]).toBeUndefined();
  expect(below.mass).toEqual([0, 0, 0]);
  const above = assembleMeshReference(createThinTriangle(2 ** -19));
  expect(above.faces[0]?.area).toBe(2 ** -20);
  expect(above.mass[0]).toBe(2 ** -20 / 3);
  const {stiffness} = assembleMeshReference(createThinTriangle(2 ** -13));
  expect(stiffness[0]).toEqual([4096 + 2 ** -14, -(2 ** -14), -4096]);
  const [first, , third] = stiffness.map(row => row.map(Math.fround));
  expect(first[0] * third[2] - first[2] * third[0]).toBe(0);
  expect(first[0] + first[1] + first[2]).toBe(-(2 ** -14));
});

it('packs the exact once-read source and time step values', () => {
  let sourceReads = 0;
  let timeReads = 0;
  const values = getGPUMeshDifferentialParameterValues({
    get sourceVertex() {
      return ++sourceReads === 1 ? 1 : NaN;
    },
    get timeStep() {
      return ++timeReads === 1 ? 0.25 : NaN;
    }
  });
  expect([...values]).toEqual([1, 0.25]);
  expect([sourceReads, timeReads]).toEqual([1, 1]);
});

it('rejects unsupported layouts, coordinates and options at construction', () => {
  const {props, allocate} = createProps(new GPUCommandGraph(device));
  const construct = (overrides: object) =>
    Reflect.construct(GPUMeshDifferentialOperators, [{...props, ...overrides}]);
  expect(() => construct({output: undefined})).toThrow(
    /^mesh-differential-operators output must be an object/
  );
  expect(() => construct({output: {...props.output, laplacian: undefined}})).toThrow(
    /^mesh-differential-operators output.laplacian must be/
  );
  expect(() => construct({output: {...props.output, status: undefined}})).toThrow(
    /^mesh-differential-operators output.status must be/
  );
  expect(() =>
    construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
  ).toThrow(/^mesh-differential-operators .*planar/);
  expect(() => construct({spatialContext: {coordinateSpace: 'planar', metric: 'none'}})).toThrow(
    /^mesh-differential-operators does not support the none metric/
  );
  expect(() => construct({positions: allocate('wrong-positions', 'float32x2', 4)})).toThrow(
    /^mesh-differential-operators positions must.*float32x3/
  );
  expect(() => construct({triangles: allocate('wrong-triangles', 'float32x3', 2)})).toThrow(
    /^mesh-differential-operators triangles must.*uint32x3/
  );
  for (const count of [2, 65_536]) {
    expect(() =>
      construct({positions: allocate(`positions-${count}`, 'float32x3', count)})
    ).toThrow(/^mesh-differential-operators positions.length must.*\[3, 65535\]/);
  }
  for (const count of [0, 131_073]) {
    expect(() => construct({triangles: allocate(`triangles-${count}`, 'uint32x3', count)})).toThrow(
      /^mesh-differential-operators triangles.length must.*\[1, 131072\]/
    );
  }
  expect(() => construct({vertexValues: undefined})).toThrow(
    /^mesh-differential-operators vertexValues and output.gradient/
  );
  expect(() => construct({faceVectors: undefined})).toThrow(
    /^mesh-differential-operators faceVectors and output.divergence/
  );
  expect(() => construct({geodesic: undefined})).toThrow(
    /^mesh-differential-operators geodesic and output.geodesic/
  );
  expect(() => construct({geodesic: null})).toThrow(
    /^mesh-differential-operators geodesic must be an object/
  );
  expect(() => construct({output: {...props.output, geodesic: null}})).toThrow(
    /^mesh-differential-operators output.geodesic must be an object/
  );
  expect(() =>
    construct({output: {...props.output, geodesic: {...props.output.geodesic, status: undefined}}})
  ).toThrow(/^mesh-differential-operators output.geodesic.status must be an object/);

  for (const maximumIterations of [0, 129, 1.5]) {
    expect(() => construct({geodesic: {...props.geodesic, maximumIterations}})).toThrow(
      /^mesh-differential-operators geodesic.maximumIterations must.*\[1, 128\]/
    );
  }
  for (const toleranceSquared of [-1, Infinity, 1e40]) {
    expect(() => construct({geodesic: {...props.geodesic, toleranceSquared}})).toThrow(
      /^mesh-differential-operators geodesic.toleranceSquared/
    );
  }
  expect(() =>
    construct({geodesic: {...props.geodesic, parameters: allocate('short-params', 'float32', 1)}})
  ).toThrow(/^mesh-differential-operators geodesic.parameters must have 2 rows/);
  expect(() => construct({vertexValues: allocate('short-field', 'float32', 1)})).toThrow(
    /^mesh-differential-operators vertexValues must have 4 rows/
  );
  expect(() => construct({faceVectors: allocate('short-vector-field', 'float32x3', 1)})).toThrow(
    /^mesh-differential-operators faceVectors must have 2 rows/
  );

  const {output} = props;
  const laplacian = {
    rowOffsets: allocate('short-offsets', 'uint32', 4),
    columnIndices: allocate('short-indices', 'uint32', 21),
    values: allocate('short-values', 'float32', 21)
  };
  for (const field of ['rowOffsets', 'columnIndices', 'values'] as const) {
    expect(() =>
      construct({output: {...output, laplacian: {...output.laplacian, [field]: laplacian[field]}}})
    ).toThrow(new RegExp(`^mesh-differential-operators output.laplacian.${field} must have`));
  }
  const short = {
    mass: allocate('short-mass', 'float32', 1),
    gradient: allocate('short-gradient', 'float32x3', 1),
    divergence: allocate('short-divergence', 'float32', 1)
  };
  for (const [field, view] of Object.entries(short)) {
    expect(() => construct({output: {...output, [field]: view}})).toThrow(
      new RegExp(`^mesh-differential-operators output.${field} must have`)
    );
  }
  for (const [field, view] of Object.entries({
    distance: allocate('short-distance', 'float32', 1),
    validity: allocate('short-validity', 'uint32', 1)
  })) {
    expect(() =>
      construct({output: {...output, geodesic: {...output.geodesic, [field]: view}}})
    ).toThrow(new RegExp(`^mesh-differential-operators output.geodesic.${field} must have`));
  }
  for (const [path, ports] of [
    ['output.status', output.status],
    ['output.geodesic.status', output.geodesic!.status]
  ] as const) {
    const shortStatus = allocate(`short-${path}`, 'uint32', 2);
    for (const field of Object.keys(ports)) {
      const status = {...ports, [field]: shortStatus};
      const override =
        path === 'output.status'
          ? {...output, status}
          : {...output, geodesic: {...output.geodesic, status}};
      expect(() => construct({output: override})).toThrow(
        new RegExp(`^mesh-differential-operators ${path}.${field} must have 1 rows`)
      );
    }
  }
  expect(() => construct({output: {...output, mass: props.vertexValues}})).toThrow(
    /^mesh-differential-operators outputs must not share buffers with inputs/
  );
  expect(() => construct({output: {...output, divergence: output.mass}})).toThrow(
    /^mesh-differential-operators .*output.(mass|divergence)/
  );
  expect(() =>
    construct({output: {...output, status: {...output.status, overflow: output.status.code}}})
  ).toThrow(/^mesh-differential-operators output.status.overflow has no writer/);
  expect(() =>
    construct({
      output: {
        ...output,
        geodesic: {
          ...output.geodesic,
          status: {...output.geodesic!.status, iterationCount: output.status.code}
        }
      }
    })
  ).toThrow(/^mesh-differential-operators output.geodesic.status.iterationCount has no writer/);
  expect(() => getGPUMeshDifferentialParameterValues({sourceVertex: 65_535, timeStep: 1})).toThrow(
    /^mesh-differential-operators sourceVertex/
  );
  expect(() => getGPUMeshDifferentialParameterValues({sourceVertex: 0, timeStep: 0})).toThrow(
    /^mesh-differential-operators timeStep/
  );
  expect([...getGPUMeshDifferentialParameterValues({sourceVertex: 7, timeStep: 0.25})]).toEqual([
    7, 0.25
  ]);
});

it('snapshots ports and the PCG budget, and emits grounded, GPU-gated WGSL', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph);
  const geodesic = {...props.geodesic, toleranceSquared: 0.25};
  const contributor = new GPUMeshDifferentialOperators({...props, geodesic});
  geodesic.maximumIterations = 9;
  geodesic.toleranceSquared = 0.5;
  props.output.laplacian.values = allocate('foreign-values', 'float32', 1);
  props.output.status.code = allocate('foreign-code', 'uint32', 2);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  for (const stage of ['heat', 'poisson']) {
    expect(
      nodes.some(
        node =>
          node.id.includes(`${stage}-pcg-iteration-1-`) && node.type === 'compute' && node.condition
      )
    ).toBe(true);
    expect(nodes.some(node => node.id.includes(`${stage}-pcg-iteration-2-`))).toBe(false);
  }
  expect(nodes.find(node => node.id.endsWith('components-iteration-0-hook'))).toMatchObject({
    condition: {source: 'gpu', mode: 'indirect'}
  });
  const kernels = getParsedKernelSources(
    nodes.filter(node => node.workload?.operation === 'GPUMeshDifferentialOperators')
  );
  const source = [...kernels.values()].join('\n');
  expect(source).toContain('row != source && column != source');
  expect(source).toContain('lowerBoundSortedKeys(0u, 22u, diagonalKey)');
  expect(source).toContain('faceCount > MAXIMUM_INCIDENT_TRIANGLES');
  expect(source).toContain('let unitDirection = -scaled / length(scaled)');
  expect(source).toContain('UNRESOLVED_DIRECTION');
  expect(source).toContain('let toleranceSquared = 0.25;');
  expect(source).toContain('let shifted = (potential - minimumPotential[minimumPotentialOffset])');
});

it('accepts logically disjoint writes in separate dispatches and rejects co-bound aligned overlaps', () => {
  const graph = new GPUCommandGraph(device);
  const {props, allocate} = createProps(graph, 3, 1);
  const buffer = allocate('shared-mass-and-offsets', 'uint32', 7).buffer;
  const mass = graph.createDataView(buffer, {format: 'float32', length: 3, byteOffset: 0});
  const rowOffsets = graph.createDataView(buffer, {format: 'uint32', length: 4, byteOffset: 12});
  const {output, positions, triangles} = props;
  const assembly = {
    positions,
    triangles,
    output: {laplacian: {...output.laplacian, rowOffsets}, mass, status: output.status}
  };
  expect(() => new GPUMeshDifferentialOperators(assembly).getCommandNodes(graph)).not.toThrow();

  const statusBuffer = allocate('shared-status', 'uint32', 2).buffer;
  const code = graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset: 0});
  const complete = graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset: 4});
  expect(
    () =>
      new GPUMeshDifferentialOperators({
        ...assembly,
        output: {...assembly.output, status: {...output.status, code, complete}}
      })
  ).toThrow(/^mesh-differential-operators output.status.*aligned binding byte ranges/);

  const fieldBuffer = allocate('shared-mass-and-divergence', 'float32', 6).buffer;
  const readMass = graph.createDataView(fieldBuffer, {format: 'float32', length: 3, byteOffset: 0});
  const divergence = graph.createDataView(fieldBuffer, {
    format: 'float32',
    length: 3,
    byteOffset: 12
  });
  expect(
    () =>
      new GPUMeshDifferentialOperators({
        ...assembly,
        faceVectors: props.faceVectors,
        output: {...assembly.output, mass: readMass, divergence}
      })
  ).toThrow(
    /^mesh-differential-operators output.divergence must not share a buffer with read-only output.mass/
  );
});

it('bounds the published node count with multiple SpMV row blocks', () => {
  const graph = new GPUCommandGraph(device);
  const {props} = createProps(graph, 8193, 2);
  const contributor = new GPUMeshDifferentialOperators(props);
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
  const foreign = new GPUCommandGraph(device);
  const replacement: GPUMeshDifferentialOperatorsProps = createProps(foreign).props;
  expect(() => new GPUMeshDifferentialOperators(replacement).getCommandNodes(graph)).toThrow(
    /^mesh-differential-operators .*graph/
  );
});

it('declares exact named-operation capacities and rejects missing paired graph values', () => {
  const props = {
    vertexCount: 4,
    triangleCount: 2,
    positions: 'points',
    triangles: 'faces',
    output: {
      laplacian: {rowOffsets: 'offsets', columnIndices: 'columns', values: 'coefficients'},
      mass: 'area',
      status: {code: 'meshCode', complete: 'meshComplete', invalidCount: 'rejectedFaces'}
    }
  };
  const operation = new GPUMeshDifferentialOperatorsOperation(props);
  expect(operation.getOutput('rowOffsets')).toEqual({
    value: 'offsets',
    format: 'uint32',
    length: 5
  });
  expect(operation.getOutput('stiffness')).toEqual({
    value: 'coefficients',
    format: 'float32',
    length: 22
  });
  expect(operation.getOutput('distance')).toBeUndefined();
  expect(
    () => new GPUMeshDifferentialOperatorsOperation({...props, faceVectors: 'vectors'})
  ).toThrow(/^mesh-differential-operators faceVectors and output.divergence/);
});
