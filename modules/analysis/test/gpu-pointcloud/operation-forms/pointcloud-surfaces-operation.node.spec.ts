// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph, GPUGraphCompiler, type GPUGraphVectorFormat} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUPointCloudSurfacesOperation,
  type PointCloudSurfacesOperationProps
} from '../../../src/pointcloud-analysis/operation-forms/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  computeSurfacesReference,
  SURFACE_CLASSIFICATIONS,
  SURFACE_GRID,
  SURFACE_POSITIONS
} from './pointcloud-surfaces-reference';

const PROPS: PointCloudSurfacesOperationProps = {
  id: 'surface-form',
  positions: 'cloud-positions',
  classifications: 'cloud-classes',
  grid: SURFACE_GRID,
  output: {terrain: 'dtm', surface: 'dsm', canopy: 'chm', coverage: 'coverage-bits'}
};
const VALIDITY_NAMES = {terrain: 'dtm-valid', surface: 'dsm-valid', canopy: 'chm-valid'};

const CONSTRUCTION_REFUSALS: [Partial<PointCloudSurfacesOperationProps>, string][] = [
  [{grid: undefined}, 'grid must be given'],
  [{output: undefined}, 'output must be given'],
  [{grid: {...SURFACE_GRID, width: 0}}, 'grid.width must be an integer in [1, 16777216]'],
  [{grid: {...SURFACE_GRID, height: 16777217}}, 'grid.height must be an integer in [1, 16777216]'],
  [
    {grid: {...SURFACE_GRID, width: 65536, height: 65536}},
    'grid cell count must be at most 4294967294'
  ],
  [
    {grid: {...SURFACE_GRID, cellSize: NaN}},
    'grid.cellSize must be a finite number in [-Infinity, Infinity]'
  ],
  [
    {grid: {...SURFACE_GRID, cellSize: Number.MIN_VALUE}},
    'grid.cellSize must be positive in float32'
  ],
  [
    {grid: {...SURFACE_GRID, origin: [0, Number.MAX_VALUE]}},
    'grid.origin must hold exactly two finite float32 coordinates'
  ],
  [
    {grid: {...SURFACE_GRID, origin: undefined as never}},
    'grid.origin must hold exactly two finite float32 coordinates'
  ],
  [
    {grid: {...SURFACE_GRID, rowDirection: 'east' as never}},
    "grid.rowDirection must be 'north' or 'south'"
  ],
  [
    {grid: {...SURFACE_GRID, cellMembership: 'other' as never}},
    "grid.cellMembership must be 'rounded' or 'exact'"
  ],
  [{groundClass: -1}, 'groundClass must be an integer in [0, 4294967295]'],
  [{positions: ''}, 'inputs.positions must be a non-empty graph value name'],
  [{classifications: ''}, 'inputs.classifications must be a non-empty graph value name'],
  [{parameters: ''}, 'inputs.parameters must be a non-empty graph value name'],
  [{gridParameters: ''}, 'inputs.gridParameters must be a non-empty graph value name'],
  [
    {output: {...PROPS.output, terrain: ''}},
    'outputs.terrain.value must be a non-empty graph value name'
  ],
  [
    {output: {...PROPS.output, terrain: PROPS.positions}},
    'outputs.terrain must name a graph value'
  ],
  [
    {output: {...PROPS.output, surface: PROPS.output.terrain}},
    'outputs.surface must name a graph value'
  ],
  [{output: {...PROPS.output, validity: null as never}}, 'output.validity must name three outputs'],
  [
    {output: {...PROPS.output, validity: {...VALIDITY_NAMES, canopy: ''}}},
    'outputs.canopyValidity.value must be a non-empty graph value name'
  ],
  [
    {gridParameters: 'runtime-grid', output: {...PROPS.output, validity: VALIDITY_NAMES}},
    'output.validity requires a fixed grid without gridParameters'
  ]
];

it.each(CONSTRUCTION_REFUSALS)('refuses %j during operation construction', (overrides, message) => {
  expect(() => new GPUPointCloudSurfacesOperation({...PROPS, ...overrides})).toThrow(
    `surface-form ${message}`
  );
});

type CloudDeclaration = {
  positionFormat?: GPUGraphVectorFormat;
  pointCount?: number;
  classificationCount?: number;
  positionChunkLengths?: readonly number[];
  parameterLength?: number;
  gridParameterLength?: number;
};

function compileOperation(
  operation: GPUPointCloudSurfacesOperation,
  declaration: CloudDeclaration = {}
) {
  const device = createNullWebGPUDevice();
  const graph = new GPUGraph();
  const pointCount = declaration.pointCount ?? 3;
  graph.vector(operation.inputs['positions'], declaration.positionFormat ?? 'float32x3', {
    length: pointCount,
    chunkLengths: declaration.positionChunkLengths
  });
  graph.vector(
    operation.inputs['classifications'],
    'uint32',
    declaration.classificationCount ?? pointCount
  );
  if (operation.inputs['parameters'] !== undefined) {
    graph.vector(operation.inputs['parameters'], 'uint32', declaration.parameterLength ?? 1);
  }
  if (operation.inputs['gridParameters'] !== undefined) {
    graph.vector(
      operation.inputs['gridParameters'],
      'float32',
      declaration.gridParameterLength ?? 4
    );
  }
  graph.add(operation);
  try {
    const {lowering, vectors} = new GPUGraphCompiler(device).compile(graph);
    return {
      nodes: lowering.nodes.map(node => node.nodeId),
      outputLengths: Object.fromEntries(
        Object.values(operation.outputs).map(({value}) => [value, vectors.get(value)?.length])
      )
    };
  } finally {
    operation.destroy();
    device.destroy();
  }
}

it('declares the dense ports and lowers the captured fixed grid and validity destinations', () => {
  const origin: [number, number] = [10, -2];
  const grid = {...SURFACE_GRID, origin};
  const validity = {...VALIDITY_NAMES};
  const output = {...PROPS.output, validity};
  const props = {...PROPS, grid, output};
  const operation = new GPUPointCloudSurfacesOperation(props);
  props.positions = 'replacement';
  origin[0] = Infinity;
  grid.width = 0;
  output.coverage = 'replacement';
  validity.terrain = 'replacement';

  expect(operation.inputs).toEqual({
    positions: 'cloud-positions',
    classifications: 'cloud-classes'
  });
  expect(operation.outputs).toEqual({
    terrain: {value: 'dtm', format: 'float32', length: 6},
    surface: {value: 'dsm', format: 'float32', length: 6},
    canopy: {value: 'chm', format: 'float32', length: 6},
    coverage: {value: 'coverage-bits', format: 'uint32', length: 6},
    terrainValidity: {value: 'dtm-valid', format: 'uint32', length: 6},
    surfaceValidity: {value: 'dsm-valid', format: 'uint32', length: 6},
    canopyValidity: {value: 'chm-valid', format: 'uint32', length: 6}
  });
  const lowering = compileOperation(operation);
  expect(lowering.outputLengths).toEqual({
    dtm: 6,
    dsm: 6,
    chm: 6,
    'coverage-bits': 6,
    'dtm-valid': 6,
    'dsm-valid': 6,
    'chm-valid': 6
  });
  expect(lowering.nodes).toContain('surface-form-internal-index-keys');
  expect(lowering.nodes.slice(-4)).toEqual([
    'surface-form-initialize-extrema',
    'surface-form-reduce-extrema',
    'surface-form',
    'surface-form-coverage-validity'
  ]);
});

it('lowers zero cloud rows with positive raster dimensions and no key pass', () => {
  const operation = new GPUPointCloudSurfacesOperation(PROPS);
  const lowering = compileOperation(operation, {pointCount: 0});
  expect(lowering.outputLengths).toEqual({dtm: 6, dsm: 6, chm: 6, 'coverage-bits': 6});
  expect(lowering.nodes).toEqual([
    'surface-form-internal-index-offsets',
    'surface-form-initialize-extrema',
    'surface-form'
  ]);
});

it('keeps the former scratch name available for a graph output', () => {
  const operation = new GPUPointCloudSurfacesOperation({
    ...PROPS,
    id: 'survey',
    output: {...PROPS.output, terrain: 'survey-index-keys'}
  });
  const lowering = compileOperation(operation);
  expect(lowering.outputLengths['survey-index-keys']).toBe(6);
  expect(lowering.nodes).toContain('survey-internal-index-keys');
});

const LOWERING_REFUSALS: [CloudDeclaration, string][] = [
  [
    {positionFormat: 'float32x2'},
    'port "positions" (graph value "cloud-positions") must have format float32x3, not float32x2'
  ],
  [
    {positionChunkLengths: [1, 2]},
    'port "positions" (graph value "cloud-positions") must be exactly one chunk, not 2'
  ],
  [{classificationCount: 2}, 'classifications must have 3 rows'],
  [{parameterLength: 2}, 'parameters must have 1 rows'],
  [{gridParameterLength: 3}, 'gridParameters must have 4 rows']
];

it.each(LOWERING_REFUSALS)('refuses resolved cloud layout %j', (declaration, message) => {
  const operation = new GPUPointCloudSurfacesOperation({
    ...PROPS,
    parameters: 'runtime-class',
    gridParameters: 'runtime-grid'
  });
  expect(() => compileOperation(operation, declaration)).toThrow(`surface-form ${message}`);
});

it('checks the reference against hand-computed cells, zeros and row directions', () => {
  const south = computeSurfacesReference(SURFACE_POSITIONS, SURFACE_CLASSIFICATIONS, SURFACE_GRID);
  expect(south).toEqual({
    terrain: Float32Array.of(1, 0, 0, 0, -3, 0),
    surface: Float32Array.of(10, -4, 0, 2, -1, 0),
    canopy: Float32Array.of(9, 0, 0, 2, 2, 0),
    coverage: Uint32Array.of(3, 1, 0, 3, 3, 0),
    terrainValidity: Uint32Array.of(1, 0, 0, 1, 1, 0),
    surfaceValidity: Uint32Array.of(1, 1, 0, 1, 1, 0),
    canopyValidity: Uint32Array.of(1, 0, 0, 1, 1, 0)
  });
  const north = computeSurfacesReference(SURFACE_POSITIONS, SURFACE_CLASSIFICATIONS, {
    ...SURFACE_GRID,
    rowDirection: 'north'
  });
  expect(north.terrain).toEqual(Float32Array.of(0, -3, 0, 1, 0, 0));
  expect(north.coverage).toEqual(Uint32Array.of(3, 3, 0, 3, 1, 0));

  const shifted = computeSurfacesReference(
    SURFACE_POSITIONS,
    SURFACE_CLASSIFICATIONS,
    {...SURFACE_GRID, origin: [12, -2]},
    5
  );
  expect(shifted.terrain).toEqual(Float32Array.of(-7, 0, 0, -1, 0, 0));
  expect(shifted.surface).toEqual(Float32Array.of(-4, 0, 99, -1, 0, 0));
  expect(shifted.canopy).toEqual(Float32Array.of(3, 0, 0, 0, 0, 0));
  expect(shifted.coverage).toEqual(Uint32Array.of(3, 0, 1, 3, 0, 0));

  const empty = computeSurfacesReference(new Float32Array(), new Uint32Array(), SURFACE_GRID);
  for (const rows of Object.values(empty)) {
    expect(Array.from(rows)).toEqual([0, 0, 0, 0, 0, 0]);
  }
});

it('constructs exact rectangles from the uploaded float32 grid words', () => {
  const rows = computeSurfacesReference(
    Float32Array.of(1, 0.5, 7, 2, 0.5, 99),
    Uint32Array.of(2, 2),
    {origin: [1 + 2 ** -25, 0], cellSize: 1 + 2 ** -25, width: 1, height: 1}
  );
  expect(rows.terrain).toEqual(Float32Array.of(7));
  expect(rows.surface).toEqual(Float32Array.of(7));
  expect(rows.coverage).toEqual(Uint32Array.of(3));
});

it('keeps both elevation bands valid when their canopy height overflows', () => {
  const rows = computeSurfacesReference(
    Float32Array.of(0.5, 0.5, -2e38, 0.5, 0.5, 2e38),
    Uint32Array.of(2, 5),
    {origin: [0, 0], cellSize: 1, width: 1, height: 1}
  );
  expect(rows).toEqual({
    terrain: Float32Array.of(-2e38),
    surface: Float32Array.of(2e38),
    canopy: Float32Array.of(0),
    coverage: Uint32Array.of(7),
    terrainValidity: Uint32Array.of(1),
    surfaceValidity: Uint32Array.of(1),
    canopyValidity: Uint32Array.of(0)
  });
});
