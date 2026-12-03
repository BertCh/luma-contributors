// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUMeshSignedDistanceFieldParameterValues,
  GPUMeshSignedDistanceField,
  GPUMeshSignedDistanceFieldOperation,
  type GPUMeshSignedDistanceFieldProps
} from '../../../src/gpu-spatial-analysis/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {combineCubes, makeCube} from '../../gpu-spatial-analysis/winding-number/winding-number-oracle';
import {
  BOX_GRID,
  CANCELLING_FACE,
  CANCELLING_FACE_GRID,
  CANCELLING_PLACEMENT_GRID,
  CAVITY_GRID,
  FLIPPED_BOX_GRID,
  OPEN_BOX_GRID,
  SPHERE_GRID,
  THIN_FACE,
  THIN_FACE_GRID,
  UNIT_SPHERE_MINIMUM_FACET_RADIUS,
  X_PLANE_FACE,
  getBoxDistance,
  getLidWinding,
  getMeshFieldQueries,
  getMeshFieldReference,
  getTriangleDistance,
  makeFlippedBox,
  makeLateNearestMesh,
  makeSphereMesh
} from './mesh-signed-distance-field-oracle';

function createProps(graph: GPUCommandGraph, cellCount = 7): GPUMeshSignedDistanceFieldProps {
  return {
    id: 'mesh-test',
    grid: {
      dimensions: [cellCount, 1, 1],
      sampleLocation: 'cell-center',
      parameters: createTransientView(graph, 'parameters', 'float32', 7)
    },
    positions: createTransientView(graph, 'positions', 'float32x3', 8),
    triangles: createTransientView(graph, 'triangles', 'uint32x3', 65),
    output: {
      distances: createTransientView(graph, 'distances', 'float32', cellCount),
      unsignedDistances: createTransientView(graph, 'unsigned', 'float32', cellCount),
      windingNumber: createTransientView(graph, 'winding', 'float32', cellCount),
      validity: createTransientView(graph, 'validity', 'uint32', cellCount),
      status: {
        complete: createTransientView(graph, 'complete', 'uint32', 1),
        unresolvedCount: createTransientView(graph, 'unresolved-count', 'uint32', 1),
        iterationCount: createTransientView(graph, 'iteration-count', 'uint32', 1),
        converged: createTransientView(graph, 'converged', 'uint32', 1),
        iterationLimitReached: createTransientView(graph, 'limit-reached', 'uint32', 1)
      }
    }
  };
}

it('checks the independent simplex oracle on face, edge, vertex and degenerate minima', () => {
  const first = [0, 0, 0] as const;
  const second = [2, 0, 0] as const;
  const third = [0, 2, 0] as const;
  expect(getTriangleDistance([0.5, 0.5, 3], first, second, third)).toBe(3);
  expect(getTriangleDistance([1.5, 1.5, 0], first, second, third)).toBeCloseTo(Math.SQRT1_2, 13);
  expect(getTriangleDistance([-1, -2, 0], first, second, third)).toBe(Math.sqrt(5));
  expect(getTriangleDistance([0.25, 2 ** -70, 0], first, second, [1, 0, 0])).toBe(2 ** -70);
  expect(getTriangleDistance([1, 2, 2], first, first, first)).toBe(3);
});

it('keeps an exact thin-face zero and distinguishes it from two rounded-zero cases', () => {
  const thin = getMeshFieldReference(THIN_FACE, THIN_FACE_GRID);
  expect(thin.unsignedDistances).toEqual([0]);
  expect(thin.distances).toEqual([0]);
  expect(thin.validity).toEqual([1]);
  expect(thin.unresolvedCount).toBe(0);

  const face = getMeshFieldReference(CANCELLING_FACE, CANCELLING_FACE_GRID);
  expect(face.unsignedDistances[0] / (2 ** -26 / Math.SQRT2)).toBeCloseTo(1, 13);
  expect(face.distances[0]).toBeNaN();
  expect(face.validity).toEqual([0]);

  const parameters = getGPUMeshSignedDistanceFieldParameterValues(CANCELLING_PLACEMENT_GRID);
  const unroundedGrid = {
    ...CANCELLING_PLACEMENT_GRID,
    origin: [CANCELLING_PLACEMENT_GRID.origin[0] + 2 ** -30, 0, 0] as const
  };
  expect(Array.from(getMeshFieldQueries(unroundedGrid, parameters)).slice(-3)).toEqual([
    -(2 ** -23), 0, 0
  ]);
  expect(Array.from(getMeshFieldQueries(unroundedGrid)).slice(-3)).toEqual([-(2 ** -23), 0, 0]);
  const placement = getMeshFieldReference(X_PLANE_FACE, CANCELLING_PLACEMENT_GRID);
  expect(placement.unsignedDistances[3]).toBe(2 ** -23);
  expect(placement.distances[3]).toBeNaN();
  expect(placement.validity[3]).toBe(0);
});

it('distinguishes the first distance prefix from the complete 65-triangle field', () => {
  const mesh = makeLateNearestMesh();
  const grid = {...FLIPPED_BOX_GRID, dimensions: [1, 1, 1] as const};
  const prefix = getMeshFieldReference(mesh, grid, {maximumTriangles: 64});
  const field = getMeshFieldReference(mesh, grid);
  expect(prefix.unsignedDistances).toEqual([4]);
  expect(prefix.distances[0]).toBeNaN();
  expect(field.unsignedDistances).toEqual([1]);
});

it('agrees with analytic box and cavity distances and bounds faceted sphere error', () => {
  const box = getMeshFieldReference(makeCube(), BOX_GRID);
  expect(box.points[0]).toEqual([-0.25, -0.75, -1]);
  expect(box.points[4]).toEqual([-0.25, 0.25, -1]);
  expect(box.points[12]).toEqual([-0.25, -0.75, 0.5]);
  expect(box.distances[0]).toBe(0);
  expect(box.distances[16]).toBe(-0.5);
  expect(box.distances[35]).toBeCloseTo(Math.sqrt(2.0625), 13);
  for (const [index, point] of box.points.entries()) {
    expect(box.distances[index]).toBeCloseTo(getBoxDistance(point), 13);
  }

  const cavity = getMeshFieldReference(combineCubes(true), CAVITY_GRID);
  for (const [index, point] of cavity.points.entries()) {
    expect(cavity.distances[index]).toBeCloseTo(
      Math.max(getBoxDistance(point), -getBoxDistance(point, 0.5)),
      13
    );
  }
  expect(cavity.distances[1]).toBe(0.375);
  expect(cavity.distances[4]).toBe(-0.25);

  const sphere = getMeshFieldReference(makeSphereMesh(), SPHERE_GRID);
  expect(sphere.distances.some(distance => distance < 0)).toBe(true);
  expect(sphere.distances.some(distance => distance > 0)).toBe(true);
  for (const [index, point] of sphere.points.entries()) {
    const radius = Math.hypot(...point);
    expect(Math.abs(sphere.distances[index] - (radius - 1))).toBeLessThan(
      1 - UNIT_SPHERE_MINIMUM_FACET_RADIUS + 1e-6
    );
    if (radius < UNIT_SPHERE_MINIMUM_FACET_RADIUS || radius > 1) {
      expect(Math.sign(sphere.distances[index])).toBe(Math.sign(radius - 1));
    }
  }
});

it('verifies the hole and flipped-face winding using the axial square solid angle', () => {
  const open = getMeshFieldReference(makeCube(1, true), OPEN_BOX_GRID);
  expect(open.unsignedDistances[0]).toBe(1);
  expect(open.unsignedDistances[1]).toBeCloseTo(Math.hypot(1, 0.125), 13);
  expect(open.unsignedDistances[2]).toBeCloseTo(Math.hypot(1, 0.375), 13);
  expect(open.validity).toEqual([0, 0, 1]);
  expect(open.windingNumber[0]).toBeCloseTo(1 - getLidWinding(0.125), 13);
  expect(open.windingNumber[1]).toBeCloseTo(getLidWinding(0.125), 13);
  const flipped = getMeshFieldReference(makeFlippedBox(), FLIPPED_BOX_GRID);
  expect(flipped.unsignedDistances).toEqual([1, 0.75, 0.5, 0.25, 0]);
  expect(flipped.validity).toEqual([1, 0, 0, 1, 1]);
  expect(flipped.distances[0]).toBe(-1);
  expect(flipped.distances[3]).toBe(0.25);
  expect(flipped.distances[4]).toBe(0);
  for (const [index, height] of [0, 0.25, 0.5, 0.75].entries()) {
    expect(flipped.windingNumber[index]).toBeCloseTo(1 - 2 * getLidWinding(1 - height), 13);
  }
});

it('packs the seven parameter words and names invalid placement ranges', () => {
  const target = new Float32Array(8).fill(42);
  expect(getGPUMeshSignedDistanceFieldParameterValues(BOX_GRID, target)).toBe(target);
  expect(Array.from(target)).toEqual([-0.625, -1.25, -1.75, 0.75, 1, 1.5, 0.125, 42]);
  expect(() => getGPUMeshSignedDistanceFieldParameterValues(BOX_GRID, new Float32Array(6))).toThrow(
    /^mesh-signed-distance-field target must hold 7 values/
  );
  expect(() =>
    getGPUMeshSignedDistanceFieldParameterValues({
      ...BOX_GRID,
      origin: [] as unknown as typeof BOX_GRID.origin
    })
  ).toThrow(/^mesh-signed-distance-field origin must have exactly 3 coordinates/);
  expect(() =>
    getGPUMeshSignedDistanceFieldParameterValues({
      ...BOX_GRID,
      spacing: [] as unknown as typeof BOX_GRID.spacing
    })
  ).toThrow(/^mesh-signed-distance-field spacing must have exactly 3 axes/);
  expect(() =>
    getGPUMeshSignedDistanceFieldParameterValues({...BOX_GRID, origin: [0, NaN, 0]})
  ).toThrow(/^mesh-signed-distance-field origin must pack to zero or normal float32/);
  expect(() =>
    getGPUMeshSignedDistanceFieldParameterValues({...BOX_GRID, spacing: [1, 0, 1]})
  ).toThrow(/^mesh-signed-distance-field spacing must pack to positive normal float32/);
  for (const windingTolerance of [-0.25, 0.5, NaN, 2 ** -140]) {
    expect(() => getGPUMeshSignedDistanceFieldParameterValues({...BOX_GRID, windingTolerance})).toThrow(
      /^mesh-signed-distance-field windingTolerance must be zero or pack to a positive normal float32 below 0.5/
    );
  }
});

it('refuses unsupported grids, layouts, aliases, statuses and pair budgets at construction', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const {grid, output} = props;
  const reject = (patch: Partial<GPUMeshSignedDistanceFieldProps>, message: RegExp) =>
    expect(() => new GPUMeshSignedDistanceField({...props, ...patch})).toThrow(message);
  reject({grid: undefined}, /^mesh-test grid must supply dimensions and sampleLocation/);
  reject(
    {grid: {...grid, dimensions: [] as unknown as typeof grid.dimensions}},
    /^mesh-test grid.dimensions must have exactly 3 axes/
  );
  reject(
    {grid: {...grid, dimensions: [0, 1, 1]}},
    /^mesh-test grid.dimensions\[0\] must be an integer in \[1, 8192\]/
  );
  reject(
    {grid: {...grid, dimensions: [128, 128, 5]}},
    /^mesh-test grid cellCount must be an integer in \[1, 65536\]/
  );
  reject(
    {grid: {...grid, sampleLocation: 'corner' as typeof grid.sampleLocation}},
    /^mesh-test grid.sampleLocation .*lattice-point.*cell-center/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    /^mesh-test spatialContext does not support longitude-latitude/
  );
  reject(
    {
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: {kind: 'crs', id: 'geographic', crs: 'EPSG:4979'}
      }
    },
    /^mesh-test spatialContext.frame.crs must identify Cartesian coordinates/
  );
  reject(
    {grid: {...grid, parameters: output.status.complete as unknown as typeof grid.parameters}},
    /^mesh-test grid.parameters must be packed.*float32/
  );
  reject(
    {grid: {...grid, parameters: createTransientView(graph, 'short-parameters', 'float32', 6)}},
    /^mesh-test grid.parameters must have 7 rows/
  );
  reject(
    {positions: props.triangles as unknown as typeof props.positions},
    /^mesh-test positions must be packed.*float32x3/
  );
  reject(
    {triangles: props.positions as unknown as typeof props.triangles},
    /^mesh-test triangles must be packed.*uint32x3/
  );
  reject(
    {positions: createTransientView(graph, 'no-positions', 'float32x3', 0)},
    /^mesh-test positions.length must be an integer in \[1, 1048576\]/
  );
  reject(
    {positions: createTransientView(graph, 'extra-positions', 'float32x3', 1_048_577)},
    /^mesh-test positions.length must be an integer in \[1, 1048576\]/
  );
  reject(
    {triangles: createTransientView(graph, 'too-many-triangles', 'uint32x3', 16385)},
    /^mesh-test triangles.length must be an integer in \[0, 16384\]/
  );
  reject({maximumIterations: 257}, /^mesh-test maximumIterations must be an integer in \[0, 256\]/);
  reject(
    {
      grid: {...grid, dimensions: [256, 256, 1]},
      triangles: createTransientView(graph, 'pair-bound', 'uint32x3', 257)
    },
    /^mesh-test grid cellCount × processed triangles.length .*must be an integer in \[0, 16777216\]/
  );
  reject({output: undefined}, /^mesh-test output must supply caller-owned views/);
  reject(
    {output: {...output, status: undefined as unknown as typeof output.status}},
    /^mesh-test output.status must supply scalar destinations/
  );
  reject(
    {output: {...output, windingNumber: output.validity as unknown as typeof output.windingNumber}},
    /^mesh-test output.windingNumber must be packed.*float32/
  );
  reject(
    {output: {...output, validity: output.distances as unknown as typeof output.validity}},
    /^mesh-test output.validity must be packed.*uint32/
  );
  reject(
    {output: {...output, distances: grid.parameters}},
    /^mesh-test outputs must not share buffers with inputs: output.distances conflicts with grid.parameters/
  );
  reject(
    {output: {...output, unsignedDistances: output.distances}},
    /^mesh-test output.unsignedDistances must use a buffer distinct from output.distances/
  );
  reject(
    {output: {...output, validity: output.status.complete}},
    /^mesh-test output.validity must have 7 rows/
  );
  reject(
    {output: {...output, status: {...output.status, complete: output.validity}}},
    /^mesh-test output.status.complete must have 1 rows/
  );
  const statusWithUnsupportedGetter = {
    ...output.status,
    get uncertainCount(): never {
      throw new Error('unsupported getter was evaluated');
    }
  };
  reject(
    {output: {...output, status: statusWithUnsupportedGetter}},
    /^mesh-test output.status.uncertainCount is unsupported/
  );
});

it('requires resolved linear units or linear frame metadata for explicit CRS identifiers', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const spatialContext = {coordinateSpace: 'planar', metric: 'native'} as const;
  for (const unit of [undefined, {name: 'meters', metersPerUnit: 1}]) {
    expect(() => new GPUMeshSignedDistanceField({
      ...props,
      spatialContext: {...spatialContext, frame: {kind: 'crs', id: 'NAD27', crs: 'EPSG:4267', unit}}
    })).toThrow(/^mesh-test spatialContext.frame.crs must identify Cartesian coordinates/);
  }
  const localFrame = {kind: 'crs', id: 'local', crs: 'SITE:local'} as const;
  expect(() => new GPUMeshSignedDistanceField({
    ...props, spatialContext: {...spatialContext, frame: localFrame}
  })).toThrow(/^mesh-test spatialContext.frame.crs must resolve to linear units/);
  expect(() => new GPUMeshSignedDistanceField({
    ...props,
    spatialContext: {
      ...spatialContext,
      frame: {...localFrame, unit: {name: 'meters', metersPerUnit: 1}}
    }
  })).not.toThrow();
});

it('rejects distinct imported wrappers that share a native buffer', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const descriptor = {byteLength: 28, usage: Buffer.STORAGE};
  const first = device.createBuffer(descriptor);
  const second = device.createBuffer(descriptor);
  const physicalHandle = {};
  Object.defineProperty(first, 'handle', {value: physicalHandle, writable: true});
  Object.defineProperty(second, 'handle', {value: physicalHandle, writable: true});
  try {
    const distances = graph.createDataView(
      graph.importBuffer({...descriptor, id: 'imported-distances'}, first),
      {format: 'float32', length: 7}
    );
    const aliased = graph.createDataView(
      graph.importBuffer({...descriptor, id: 'imported-alias'}, second),
      {format: 'float32', length: 7}
    );
    expect(() => new GPUMeshSignedDistanceField({
      ...props, output: {...props.output, distances, unsignedDistances: aliased}
    })).toThrow(/^mesh-test output.unsignedDistances must use a buffer distinct from output.distances/);
    expect(() => new GPUMeshSignedDistanceField({
      ...props, grid: {...props.grid, parameters: aliased}, output: {...props.output, distances}
    })).toThrow(/^mesh-test outputs must not share buffers with inputs: output.distances conflicts with grid.parameters/);
  } finally {
    first.destroy();
    second.destroy();
  }
});

it('snapshots grid and outputs, emits both bounded traversals and stays within the estimate', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const dimensions: [number, number, number] = [7, 1, 1];
  const grid = {...props.grid, dimensions};
  const output = {...props.output, status: {...props.output.status}};
  const contributor = new GPUMeshSignedDistanceField({...props, grid, output});
  dimensions[0] = 1;
  grid.sampleLocation = 'lattice-point';
  output.status.complete = output.status.converged;
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.cellCount).toBe(7);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const completion = nodes.find(node => node.id === 'mesh-test-publish-complete');
  const destination = completion?.resources?.find(
    resource => resource.usage === 'storage-read-write'
  );
  expect(destination && 'buffer' in destination && destination.buffer).toBe(
    props.output.status.complete
  );
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(kernels.filter(kernel => kernel.operation === 'GPUWindingNumber')).toHaveLength(5);
  const gridKernel = kernels.find(kernel => kernel.constants['PIXEL_SHIFT'] !== undefined);
  expect(gridKernel?.constants).toMatchObject({GRID_WIDTH: 7, GRID_HEIGHT: 1, PIXEL_SHIFT: 0.5});
  const distanceTiles = kernels.filter(kernel => kernel.constants['FIRST_TRIANGLE'] !== undefined);
  expect(
    distanceTiles.map(kernel => [
      kernel.constants['FIRST_TRIANGLE'],
      kernel.constants['TILE_TRIANGLE_COUNT']
    ])
  ).toEqual([[0, 64], [64, 1]]);
  for (const {source} of kernels) expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
});

it.each([
  {
    limits: {maxStorageBuffersPerShaderStage: 7},
    cellCount: 7,
    message: /^mesh-test field publication requires 8 storage bindings/
  },
  {
    limits: {maxComputeWorkgroupsPerDimension: 1},
    cellCount: 257,
    message: /^mesh-test requires 2 workgroups, exceeding the 3D dispatch limit of 1/
  },
  {
    limits: {maxComputeWorkgroupSizeX: 128},
    cellCount: 7,
    message: /^mesh-test unresolved count requires maxComputeWorkgroupSizeX and maxComputeInvocationsPerWorkgroup of at least 256/
  },
  {
    limits: {maxComputeWorkgroupStorageSize: 3071},
    cellCount: 7,
    message: /^mesh-test unresolved count requires maxComputeWorkgroupStorageSize of at least 3072 bytes/
  }
])('refuses device limits $limits without reserving scratch IDs', ({limits, cellCount, message}) => {
  const device = createNullWebGPUDevice();
  try {
    Object.assign(device.limits, limits);
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, cellCount);
    const contributor = new GPUMeshSignedDistanceField({
      ...props,
      triangles: createTransientView(graph, 'empty-triangles', 'uint32x3', 0)
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(message);
    expect(() =>
      createTransientView(graph, 'mesh-test-queries', 'float32x3', cellCount)
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('preflights the operation graph value names and output lengths', () => {
  const props = {
    id: 'mesh-operation',
    grid: {
      dimensions: BOX_GRID.dimensions,
      sampleLocation: BOX_GRID.sampleLocation,
      parameters: 'grid-parameters'
    },
    positions: 'mesh-positions',
    triangles: 'mesh-triangles',
    output: {
      distances: 'signed',
      unsignedDistances: 'unsigned',
      windingNumber: 'winding',
      validity: 'validity',
      status: {
        complete: 'complete',
        unresolvedCount: 'unresolved',
        iterationCount: 'iterations',
        converged: 'converged',
        iterationLimitReached: 'limited'
      }
    }
  };
  const operation = new GPUMeshSignedDistanceFieldOperation(props);
  expect(operation.outputs['distances']).toMatchObject({format: 'float32', length: 36});
  expect(operation.outputs['unresolvedCount']).toMatchObject({format: 'uint32', length: 1});
  expect(() => new GPUMeshSignedDistanceFieldOperation({
    ...props, output: {...props.output, distances: props.positions}
  })).toThrow(/^mesh-operation outputs.distances must name a graph value/);
});
