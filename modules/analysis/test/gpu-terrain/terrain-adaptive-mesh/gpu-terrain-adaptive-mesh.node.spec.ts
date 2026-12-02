// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUTerrainAdaptiveMesh,
  GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  getGPUTerrainAdaptiveMeshParameterValues,
  type GPUTerrainAdaptiveMeshProps,
  type GPUTerrainAdaptiveMeshStatus
} from '../../../src/gpu-terrain/terrain-adaptive-mesh';
import {
  TERRAIN_ADAPTIVE_MESH_STATUS_WORDS,
  TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX
} from '../../../src/gpu-terrain/terrain-adaptive-mesh/terrain-adaptive-mesh-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  ACCUMULATING_TERRAIN,
  CROSS_WORKGROUP_DIAMOND_SIDE,
  CROSS_WORKGROUP_DIAMOND_TERRAIN,
  DYADIC_CANCELLATION_TERRAIN,
  MIXED_DEPTH_TERRAIN,
  MIXED_DEPTH_TRIANGLE_ROWS,
  computeTerrainMeshReference,
  getTerrainMeshMaximumSampleError,
  getTerrainTriangleKeys,
  hasTerrainMeshConformingEdges,
  terrainErrorWithinTolerance
} from './terrain-adaptive-mesh-oracle';

function makeProps(context: KernelAuditContext, side = 5): GPUTerrainAdaptiveMeshProps {
  const grid = makeGPURasterMetadata({width: side, height: side});
  return {
    id: 'mesh-fixture',
    grid,
    elevation: makeGPURasterBand(context.view('float32', side ** 2), grid, {
      validity: context.view('uint32', side ** 2),
      noDataValue: -9999
    }),
    parameters: context.view('float32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH),
    output: {
      vertices: context.view('float32x3', side ** 2),
      vertexSourceRows: context.view('uint32', side ** 2),
      triangles: context.view('uint32x3', 2 * (side - 1) ** 2),
      status: Object.fromEntries(
        TERRAIN_ADAPTIVE_MESH_STATUS_WORDS.map(name => [name, context.view('uint32', 1)])
      ) as GPUTerrainAdaptiveMeshStatus
    }
  };
}

it('refuses malformed grids, bands, layouts, and output buffers with named limits', () => {
  const context = createKernelAuditContext('mesh-validation');
  try {
    const props = makeProps(context);
    const {grid, elevation, output} = props;
    const check = (replacement: Partial<GPUTerrainAdaptiveMeshProps>, message: string) =>
      expect(() => new GPUTerrainAdaptiveMesh({...props, ...replacement})).toThrow(
        `mesh-fixture ${message}`
      );
    const checkGrid = (replacement: Partial<typeof grid>, message: string) =>
      check({grid: {...grid, ...replacement}}, message);
    const checkBand = (replacement: Partial<typeof elevation>, message: string) =>
      check({elevation: {...elevation, ...replacement}}, message);
    const checkOutput = (replacement: Partial<typeof output>, message: string) =>
      check({output: {...output, ...replacement}}, message);
    check({grid: undefined as never}, 'grid must supply raster metadata');
    checkGrid({width: 1}, 'grid.width must be an integer in [2, 1025]');
    checkGrid({height: 1026}, 'grid.height must be an integer in [2, 1025]');
    checkGrid({width: 3}, 'grid.width and grid.height must be equal and of the form 2^k + 1');
    checkGrid(
      {width: 4, height: 4},
      'grid.width and grid.height must be equal and of the form 2^k + 1'
    );
    checkGrid({affine: [1, 0, 0, 0, -1, NaN]}, 'grid affine must be six finite values');
    checkGrid({affine: [1, 0, 1e32, 0, -1, 0]}, 'grid.affine[2] must be a finite number');
    checkGrid({affine: [1, 1, 0, 2, 2, 0]}, 'grid.affine must have normal float32 axes');
    checkGrid(
      {pixelInterpretation: 'bad' as never},
      'grid.pixelInterpretation must be area or point'
    );
    check({elevation: undefined as never}, 'elevation must supply a float32 buffer band');
    checkBand({storage: {kind: 'texture'} as never}, 'elevation must have float32 buffer storage');
    checkBand({scale: 2}, 'elevation.scale and elevation.offset must be identity');
    checkBand({offset: 1}, 'elevation.scale and elevation.offset must be identity');
    checkBand({noDataValue: Infinity}, 'elevation.noDataValue must be a finite number');
    checkBand(
      {storage: {...elevation.storage, values: context.view('float32', 24)}},
      'elevation.storage.values must have 25 rows'
    );
    checkBand(
      {validity: context.view('float32', 25) as never},
      'elevation.validity must be packed, uint32-aligned uint32 GPU data'
    );
    checkBand({validity: context.view('uint32', 24)}, 'elevation.validity must have 25 rows');
    check(
      {parameters: context.view('uint32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH) as never},
      'parameters must be packed, uint32-aligned float32 GPU data'
    );
    check(
      {parameters: context.view('float32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH - 1)},
      `parameters must have ${GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH} rows`
    );
    check({output: undefined as never}, 'output must supply vertices, triangles and status');
    checkOutput({status: undefined as never}, 'output.status must supply mesh status views');
    checkOutput(
      {vertices: context.view('float32x4', 25) as never},
      'output.vertices must be packed, uint32-aligned float32x3 GPU data'
    );
    checkOutput(
      {vertexSourceRows: context.view('uint32', 24)},
      'output.vertexSourceRows must have 25 rows'
    );
    checkOutput(
      {triangles: context.view('uint32x3', 33)},
      'output.triangles capacity must be an integer in [0, 32]'
    );
    checkOutput(
      {vertices: context.view('float32x3', 26), vertexSourceRows: context.view('uint32', 26)},
      'output.vertices capacity must be an integer in [0, 25]'
    );
    checkOutput(
      {status: {...output.status, converged: context.view('uint32', 1)} as never},
      'output.status.converged is unsupported; supply only mesh status fields'
    );
    checkOutput(
      {status: {...output.status, overflow: context.view('uint32', 2)}},
      'output.status.overflow must have 1 rows'
    );
    checkOutput(
      {status: {...output.status, overflow: undefined as never}},
      'output.status.overflow must be one packed view'
    );
    checkOutput(
      {vertexSourceRows: elevation.validity},
      'output.vertexSourceRows must use a distinct physical buffer; conflicts with elevation.validity'
    );
    checkOutput(
      {status: {...output.status, complete: output.status.overflow}},
      'output.status.complete must use a distinct physical buffer; conflicts with output.status.overflow'
    );
  } finally {
    context.device.destroy();
  }
});

it('rejects inherited unsupported status without reading its getter', () => {
  const context = createKernelAuditContext('mesh-inherited-status');
  try {
    const props = makeProps(context);
    const prototype = Object.defineProperty({}, 'converged', {
      get() {
        throw new Error('unsupported getter was read');
      }
    });
    props.output.status = Object.assign(Object.create(prototype), props.output.status);
    expect(() => new GPUTerrainAdaptiveMesh(props)).toThrow(
      'mesh-fixture output.status.converged is unsupported'
    );
  } finally {
    context.device.destroy();
  }
});

it('captures each affine coefficient once in construction and parameter packing', () => {
  const context = createKernelAuditContext('mesh-affine-getters');
  try {
    const props = makeProps(context);
    const source = [2, 1, 20, 0.5, -3, 100] as const;
    const getterAffine = () => {
      const coefficients = [...source] as [...typeof source];
      const reads = new Array<number>(6).fill(0);
      source.forEach((value, index) =>
        Object.defineProperty(coefficients, index, {
          get: () => (++reads[index] === 1 ? value : NaN)
        })
      );
      return {coefficients, reads};
    };
    const construction = getterAffine();
    props.grid.affine = construction.coefficients;
    const mesh = new GPUTerrainAdaptiveMesh(props);
    const sources = getParsedKernelSources(mesh.getCommandNodes(context.graph));
    const values = sources.constantsById.get('mesh-fixture-initialize-selection');
    expect(values?.['AFFINE_5']).toBe(0x40340000); // High binary64 word of the x translation.
    expect(construction.reads).toEqual([1, 1, 1, 1, 1, 1]);

    const packing = getterAffine();
    props.grid.affine = packing.coefficients;
    const packed = getGPUTerrainAdaptiveMeshParameterValues(props.grid, 0);
    const packedBytes = new DataView(packed.buffer);
    expect(source.map((_, index) => packedBytes.getFloat64(8 * index, true))).toEqual(source);
    expect(packing.reads).toEqual([1, 1, 1, 1, 1, 1]);
  } finally {
    context.device.destroy();
  }
});

it('accepts one backing buffer for read-only inputs and refuses writable aliasing', () => {
  const context = createKernelAuditContext('mesh-shared-inputs');
  try {
    const props = makeProps(context, 3);
    const parameterLength = GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH;
    const buffer = context.buffer((parameterLength + 9 + 1) * 4);
    props.parameters = context.graph.createDataView(buffer, {
      format: 'float32',
      length: parameterLength
    });
    props.elevation.storage.values = context.graph.createDataView(buffer, {
      format: 'float32',
      byteOffset: parameterLength * 4,
      length: 9
    });
    expect(new GPUTerrainAdaptiveMesh(props).getCommandNodes(context.graph).length).toBeGreaterThan(
      0
    );
    props.output.status.complete = context.graph.createDataView(buffer, {
      format: 'uint32',
      byteOffset: (parameterLength + 9) * 4,
      length: 1
    });
    expect(() => new GPUTerrainAdaptiveMesh(props)).toThrow(
      'mesh-fixture output.status.complete must use a distinct physical buffer; conflicts with parameters'
    );
  } finally {
    context.device.destroy();
  }
});

it('declares counts without binding a zero-length view at the end of its buffer', () => {
  const context = createKernelAuditContext('mesh-empty-output');
  try {
    const props = makeProps(context, 3);
    props.output.triangles = context.graph.createDataView(context.buffer(12), {
      format: 'uint32x3',
      byteOffset: 12,
      length: 0
    });
    const nodes = new GPUTerrainAdaptiveMesh(props).getCommandNodes(context.graph);
    expect(nodes.some(node => node.id === 'mesh-fixture-write-vertices')).toBe(true);
    expect(nodes.some(node => node.id === 'mesh-fixture-write-triangles')).toBe(false);
    expect(nodes.some(node => node.id === 'mesh-fixture-summarize')).toBe(true);
  } finally {
    context.device.destroy();
  }
});

it('packs all six original affine coefficients and rounds the tolerance downward', () => {
  const grid = {
    ...makeGPURasterMetadata({width: 3, height: 3}),
    affine: [16777217, 1, -16777216, 0.5, -3, 100.1] as const
  };
  const values = getGPUTerrainAdaptiveMeshParameterValues(grid, 0.1);
  const bytes = new DataView(values.buffer);
  expect(grid.affine.map((_, index) => bytes.getFloat64(8 * index, true))).toEqual(grid.affine);
  expect(values[TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX]).toBeLessThanOrEqual(0.1);
  expect(values[TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX]).toBeGreaterThan(0.09999999);
  for (const invalid of [Infinity, NaN, -1, -Number.MIN_VALUE, 1e60]) {
    expect(() => getGPUTerrainAdaptiveMeshParameterValues(grid, invalid)).toThrow(
      /GPUTerrainAdaptiveMesh maxError must/
    );
  }
});

it('projects the original affine before rounding the stored coordinates', () => {
  const context = createKernelAuditContext('mesh-affine-projection');
  try {
    const props = makeProps(context, 2);
    props.grid.pixelInterpretation = 'point';
    const cases = [
      {affine: [16777217, 0, -16777216, 0, 1, 0], expectedX: [-16777216, 1, -16777216, 1]},
      {affine: [2 ** 90, 1, -(2 ** 90), 0, 1, 0], expectedX: [-(2 ** 90), 0, -(2 ** 90), 1]},
      {
        affine: [16777217, Number.MIN_VALUE, 0, 0, 1, 0],
        expectedX: [0, 16777216, 0, 16777218]
      }
    ] as const;
    for (const [caseIndex, {affine, expectedX}] of cases.entries()) {
      const id = `mesh-projection-${caseIndex}`;
      props.grid.affine = affine;
      const projection = new GPUTerrainAdaptiveMesh({...props, id})
        .getCommandNodes(context.graph)
        .find(node => node.id === `${id}-project-vertices`);
      const [used, , coordinates] = projection?.resources ?? [];
      if (
        !projection ||
        !used ||
        !coordinates ||
        !('buffer' in used && 'format' in used.buffer) ||
        !('buffer' in coordinates && 'format' in coordinates.buffer)
      ) {
        throw new Error('Missing projection bindings');
      }
      const memory = createCPUGraphMemory();
      memory.write(used.buffer, Uint32Array.of(1, 1, 1, 1));
      memory.write(props.parameters, getGPUTerrainAdaptiveMeshParameterValues(props.grid, 0));
      executeCommandNodesOnCPU([projection], memory);
      expect(Array.from(memory.readFloat32(coordinates.buffer)), id).toEqual(
        expectedX.flatMap((x, index) => [x, Math.floor(index / 2)])
      );
    }
  } finally {
    context.device.destroy();
  }
});

it('declares bounded, gated error levels bottom up before counting and the two scans at maximum size', () => {
  const context = createKernelAuditContext('mesh-graph');
  try {
    const props = makeProps(context, GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE);
    const originalTriangles = props.output.triangles;
    const originalCount = props.output.status.count;
    const mesh = new GPUTerrainAdaptiveMesh(props);
    props.grid.width = 2;
    props.grid.affine = [2, 0, 0, 0, 2, 0];
    props.elevation.noDataValue = undefined;
    props.output.triangles = context.view('uint32x3', 2);
    props.output.status.count = context.view('uint32', 1);
    const nodes = mesh.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(mesh.estimatedCommandNodeCount);
    const errorNodes = nodes.filter(node => node.id.includes('-error-level-'));
    expect(errorNodes.map(node => node.id)).toEqual(
      Array.from({length: 20}, (_, index) => `mesh-fixture-error-level-${19 - index}`)
    );
    expect(
      errorNodes.every(
        node =>
          node.type === 'compute' &&
          node.condition?.source === 'gpu' &&
          node.condition.mode === 'indirect'
      )
    ).toBe(true);
    const ids = nodes.map(node => node.id);
    expect(ids.indexOf('mesh-fixture-error-level-0')).toBeLessThan(
      ids.indexOf('mesh-fixture-count-level-0')
    );
    expect(ids.findIndex(id => id.includes('scan-triangles'))).toBeGreaterThan(
      ids.indexOf('mesh-fixture-count-level-20')
    );
    expect(ids.findIndex(id => id.includes('scan-vertices'))).toBeLessThan(
      ids.indexOf('mesh-fixture-write-vertices')
    );
    expect(
      nodes
        .find(node => node.id === 'mesh-fixture-write-triangles')
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalTriangles)
    ).toBe(true);
    expect(
      nodes
        .find(node => node.id === 'mesh-fixture-publish-0')
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === originalCount)
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(sources.constantsById.get('mesh-fixture-error-level-0')?.['GRID_WIDTH']).toBe(1025);
    expect(sources.get('mesh-fixture-classify-samples')).toContain('bits == NO_DATA');
    expect(sources.get('mesh-fixture-error-level-0')).toContain('atomicMax');
    expect(sources.get('mesh-fixture-certify-winding')).toContain(
      'orientSign(first, second, apex)'
    );
    expect(sources.get('mesh-fixture-write-vertices')).toContain(
      'coordinates[coordinatesOffset + 2u * index]'
    );
    expect(ids.indexOf('mesh-fixture-certify-winding')).toBeLessThan(
      ids.indexOf('mesh-fixture-summarize')
    );
    for (const {id, source, constants} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('checks graph ownership and scratch binding size before creating nodes or scratch', () => {
  const context = createKernelAuditContext('mesh-device');
  const foreign = createKernelAuditContext('mesh-foreign');
  try {
    const props = makeProps(context, 17);
    props.parameters = foreign.view('float32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH);
    const before = getAuditResourceCounts(context);
    expect(() => new GPUTerrainAdaptiveMesh(props).getCommandNodes(context.graph)).toThrow(
      /mesh-fixture views must belong to the target graph/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const small = makeProps(context, 17);
    small.output.triangles = context.view('uint32x3', 2);
    small.output.vertices = context.view('float32x3', 4);
    small.output.vertexSourceRows = context.view('uint32', 4);
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBufferBindingSize: 2048}
    });
    const smallBefore = getAuditResourceCounts(context);
    expect(() => new GPUTerrainAdaptiveMesh(small).getCommandNodes(context.graph)).toThrow(
      /mesh-fixture triangle selection and each triangle scan plane needs 4096 bytes in one binding \(limit 2048\)/
    );
    expect(getAuditResourceCounts(context)).toEqual(smallBefore);
  } finally {
    context.device.destroy();
    foreign.device.destroy();
  }
});

it('gives the hand-checked two-triangle plane and four-triangle centered peak', () => {
  const plane = Float32Array.of(0, 1, 2, 2, 3, 4, 4, 5, 6);
  expect(getTerrainTriangleKeys(computeTerrainMeshReference(plane, 3, 0))).toEqual([
    '0,2,8',
    '0,6,8'
  ]);
  const peak = Float32Array.of(0, 0, 0, 0, 4, 0, 0, 0, 0);
  const mesh = computeTerrainMeshReference(peak, 3, 3.5);
  expect(getTerrainTriangleKeys(mesh)).toEqual(['0,2,4', '0,4,6', '2,4,8', '4,6,8']);
  expect(terrainErrorWithinTolerance(getTerrainMeshMaximumSampleError(peak, 3, mesh), 3.5)).toBe(
    true
  );
  expect(computeTerrainMeshReference(peak, 3, 4)).toHaveLength(2);
});

it('lists the hand-checked mixed-depth leaves in breadth-first order', () => {
  expect(computeTerrainMeshReference(MIXED_DEPTH_TERRAIN, 3, 0)).toEqual(MIXED_DEPTH_TRIANGLE_ROWS);
});

it('detects accumulated deviation missed by maximum-only midpoint errors', () => {
  const maximumOnly = computeTerrainMeshReference(ACCUMULATING_TERRAIN, 5, 2, false);
  expect(maximumOnly).toHaveLength(2);
  const coarseError = getTerrainMeshMaximumSampleError(ACCUMULATING_TERRAIN, 5, maximumOnly);
  expect(coarseError.numerator).toBe((3n << 150n) * coarseError.denominator);
  const bounded = computeTerrainMeshReference(ACCUMULATING_TERRAIN, 5, 2);
  expect(bounded.length).toBeGreaterThan(2);
  expect(
    terrainErrorWithinTolerance(
      getTerrainMeshMaximumSampleError(ACCUMULATING_TERRAIN, 5, bounded),
      2
    )
  ).toBe(true);
  expect(hasTerrainMeshConformingEdges(5, bounded)).toBe(true);
});

it('measures the root error of 2^-81 exactly and selects the six zero-tolerance triangles', () => {
  const coarse = computeTerrainMeshReference(DYADIC_CANCELLATION_TERRAIN, 3, 2 ** -80);
  expect(getTerrainTriangleKeys(coarse)).toEqual(['0,2,8', '0,6,8']);
  const error = getTerrainMeshMaximumSampleError(DYADIC_CANCELLATION_TERRAIN, 3, coarse);
  expect(error.numerator).toBe((1n << 69n) * error.denominator);
  expect(terrainErrorWithinTolerance(error, 0)).toBe(false);
  expect(terrainErrorWithinTolerance(error, 2 ** -81)).toBe(true);
  expect(terrainErrorWithinTolerance(error, 2 ** -82)).toBe(false);

  const exact = computeTerrainMeshReference(DYADIC_CANCELLATION_TERRAIN, 3, 0);
  expect(getTerrainTriangleKeys(exact)).toEqual([
    '0,1,4',
    '0,4,6',
    '1,2,4',
    '2,4,8',
    '4,6,7',
    '4,7,8'
  ]);
  expect(getTerrainMeshMaximumSampleError(DYADIC_CANCELLATION_TERRAIN, 3, exact).numerator).toBe(
    0n
  );
});

it('refines both sides of the cross-workgroup diamond after a peak on just one side', () => {
  const side = CROSS_WORKGROUP_DIAMOND_SIDE;
  const triangles = computeTerrainMeshReference(CROSS_WORKGROUP_DIAMOND_TERRAIN, side, 0);
  const keys = getTerrainTriangleKeys(triangles);
  // The other half of the diamond has zero local and child errors before the shared maximum.
  expect(keys).toContain('0,2,34');
  expect(keys).toContain('2,34,68');
  expect(keys).not.toContain('0,2,68');
  expect(hasTerrainMeshConformingEdges(side, triangles)).toBe(true);
});
