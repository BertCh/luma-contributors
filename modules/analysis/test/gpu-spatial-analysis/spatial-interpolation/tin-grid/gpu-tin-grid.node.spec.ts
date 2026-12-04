// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {GPUDelaunayTessellation} from '../../../../src/analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {NEXT_BVH_SUBTREE_WGSL} from '../../../../src/analysis-core/graph-support/segment-bvh';
import {getGroundSearchWGSL} from '../../../../src/pointcloud-analysis/ground-interpolation/ground-interpolation-kernels';
import {
  getGPUTINGridParameterValues,
  GPU_TIN_GRID_MAXIMUM_CELL_COUNT,
  GPU_TIN_GRID_MAXIMUM_POINT_COUNT,
  GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT,
  GPUTINGrid,
  GPUTINGridOperation,
  type GPUTINGridProps,
  type TinGridOperationProps
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/tin-grid/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {
  computeTinGridOracle,
  MALFORMED_POSITIONS,
  MALFORMED_TRIANGLES,
  MALFORMED_VALUES,
  PIECEWISE_EXPECTED,
  PIECEWISE_VALUES,
  PLANE_EXPECTED,
  PLANE_VALUES,
  ROUNDED_HULL_GRID,
  ROUNDED_HULL_POSITIONS,
  SINGLE_TRIANGLE_EXPECTED,
  SLENDER_GRID,
  SLENDER_POSITIONS,
  SLENDER_VALUES,
  TIN_GRID,
  TIN_POSITIONS,
  TIN_TRIANGLES
} from './tin-grid-oracle';

function createProps(graph: GPUCommandGraph, triangleCapacity = 8): GPUTINGridProps {
  const grid = {...TIN_GRID};
  const cells = grid.width * grid.height;
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    id: 'tin-test',
    grid,
    parameters: createTransientView(graph, 'parameters', 'float32', 8),
    positions: createTransientView(graph, 'positions', 'float32x2', 5),
    values: createTransientView(graph, 'source-values', 'float32', 5),
    triangulation: {
      triangles: createTransientView(graph, 'triangles', 'uint32x3', triangleCapacity),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        invalidCount: scalar('source-invalid-count'),
        converged: scalar('source-converged'),
        iterationLimitReached: scalar('source-limit'),
        approximation: scalar('source-approximation'),
        candidateOverflow: scalar('source-candidate-overflow'),
        unresolvedCount: scalar('source-unresolved-count'),
        complete: scalar('source-complete')
      }
    },
    output: {
      values: createTransientView(graph, 'out-values', 'float32', cells),
      validity: createTransientView(graph, 'out-validity', 'uint32', cells),
      status: {
        complete: scalar('complete'),
        inputIncomplete: scalar('input-incomplete'),
        invalidCount: scalar('invalid-count'),
        unresolvedCount: scalar('unresolved-count')
      }
    }
  };
}

it('matches closed-form plane, crease, hull and single-simplex fixtures on the CPU', () => {
  for (const [sourceValues, expected] of [
    [PLANE_VALUES, PLANE_EXPECTED],
    [PIECEWISE_VALUES, PIECEWISE_EXPECTED]
  ] as const) {
    const result = computeTinGridOracle(TIN_GRID, TIN_POSITIONS, sourceValues, TIN_TRIANGLES, 2);
    expect(result.invalidCount).toBe(0);
    expect(result.values).toEqual(expected);
    expect(result.validity).toEqual(expected.map(value => Number(value !== null)));
  }
  const result = computeTinGridOracle(
    TIN_GRID,
    MALFORMED_POSITIONS,
    MALFORMED_VALUES,
    MALFORMED_TRIANGLES,
    7
  );
  expect(result.invalidCount).toBe(6);
  expect(result.values).toEqual(SINGLE_TRIANGLE_EXPECTED);
  const tailIgnored = computeTinGridOracle(
    TIN_GRID,
    MALFORMED_POSITIONS,
    MALFORMED_VALUES,
    MALFORMED_TRIANGLES,
    1
  );
  expect(tailIgnored.invalidCount).toBe(0);
  expect(tailIgnored.values).toEqual(SINGLE_TRIANGLE_EXPECTED);
});

it('samples a determinant-one triangle and rejects an adjacent one-ULP exterior point', () => {
  const result = computeTinGridOracle(
    SLENDER_GRID,
    SLENDER_POSITIONS,
    SLENDER_VALUES,
    Uint32Array.of(0, 1, 2),
    1
  );
  expect(result.values).toEqual([9, null]);
  expect(result.validity).toEqual([1, 0]);
  expect(result.invalidCount).toBe(0);
});

it('distinguishes the exact affine center from its rounded coincidence with the hull', () => {
  const points = ROUNDED_HULL_POSITIONS;
  const values = Float32Array.of(3, 3, 3);
  const triangles = Uint32Array.of(0, 1, 2);
  expect(computeTinGridOracle(ROUNDED_HULL_GRID, points, values, triangles, 1).values).toEqual([
    null
  ]);
  const grid = {...ROUNDED_HULL_GRID, affine: [-1 / 32, 0, 1_000_000, 0, 1, 0] as const};
  expect(computeTinGridOracle(grid, points, values, triangles, 1).values).toEqual([3]);
});

it('packs an unshifted affine with both cross terms and ignores destination tail capacity', () => {
  const grid = {...TIN_GRID, affine: [2, 1, 11, 0.5, -3, 17] as const};
  const destination = new Float32Array(9).fill(99);
  expect(getGPUTINGridParameterValues(grid, destination)).toBe(destination);
  expect(Array.from(destination)).toEqual([11, 17, 2, 1, 0.5, -3, -6.5, 0, 99]);
  expect(() => getGPUTINGridParameterValues(grid, new Float32Array(7))).toThrow(
    /^tin-grid destination must hold at least 8 float32 words/
  );
});

it('rejects unsupported contexts, dimensions and affines with named limits', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const reject = (patch: Partial<GPUTINGridProps>, message: RegExp) =>
    expect(() => new GPUTINGrid({...props, ...patch})).toThrow(message);
  reject({grid: undefined!}, /^tin-test grid must provide raster metadata/);
  reject(
    {grid: {...props.grid, affine: undefined!}},
    /^tin-test grid.affine must contain six finite values/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^tin-test spatialContext does not support longitude-latitude/
  );
  reject({grid: {...props.grid, width: 0}}, /^tin-test grid.width must be an integer in/);
  reject({grid: {...props.grid, height: 0}}, /^tin-test grid.height must be an integer in/);
  reject(
    {grid: {...props.grid, width: GPU_TIN_GRID_MAXIMUM_CELL_COUNT, height: 2}},
    /^tin-test grid cells must be an integer in \[1, 4194304\]/
  );
  reject(
    {grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}},
    /^tin-test grid.affine must contain six finite values/
  );
  reject(
    {grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}},
    /^tin-test grid.affine must be invertible/
  );
  reject(
    {grid: {...props.grid, affine: [1e-25, 0, 0, 0, 1e-25, 0]}},
    /^tin-test grid.affine relative to localOrigin must be finite and invertible in float32/
  );
  reject(
    {grid: {...props.grid, affine: [1, 0, 2 ** -140, 0, 1, 0]}},
    /^tin-test grid.affine must pack to normal float32 coefficients or zero/
  );
  reject(
    {grid: {...props.grid, pixelInterpretation: 'invalid' as 'point'}},
    /^tin-test grid.pixelInterpretation must be area or point/
  );
});

it('rejects bad input formats, lengths, capacities and upstream status shapes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const {triangulation} = props;
  const {count, requiredCount, overflow} = triangulation.status;
  const wrong = createTransientView(graph, 'wrong-format', 'sint32', 8);
  const reject = (patch: Partial<GPUTINGridProps>, message: RegExp) =>
    expect(() => new GPUTINGrid({...props, ...patch})).toThrow(message);
  reject(
    {triangulation: undefined!},
    /^tin-test triangulation must provide packed triangles and source status/
  );
  reject(
    {triangulation: {...triangulation, status: undefined!}},
    /^tin-test triangulation.status must provide count, requiredCount, overflow and source certification/
  );
  reject(
    {parameters: wrong as unknown as GPUTINGridProps['parameters']},
    /^tin-test parameters must be packed.*float32/
  );
  reject({parameters: props.values}, /^tin-test parameters must have 8 rows/);
  reject(
    {positions: wrong as unknown as GPUTINGridProps['positions']},
    /^tin-test positions must be packed.*float32x2/
  );
  reject(
    {
      positions: createTransientView(
        graph,
        'large-points',
        'float32x2',
        GPU_TIN_GRID_MAXIMUM_POINT_COUNT + 1
      )
    },
    /^tin-test positions.length must be an integer in \[0, 1048576\]/
  );
  reject(
    {values: wrong as unknown as GPUTINGridProps['values']},
    /^tin-test values must be packed.*float32/
  );
  reject({values: props.parameters}, /^tin-test values must have 5 rows/);
  reject(
    {
      triangulation: {
        ...triangulation,
        triangles: wrong as unknown as typeof triangulation.triangles
      }
    },
    /^tin-test triangulation.triangles must be packed.*uint32x3/
  );
  reject(
    {
      triangulation: {
        ...triangulation,
        triangles: createTransientView(
          graph,
          'big-tin',
          'uint32x3',
          GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT + 1
        )
      }
    },
    /^tin-test triangulation.triangles.length must be an integer in \[0, 65536\]/
  );
  reject(
    {triangulation: {...triangulation, status: {count, requiredCount, overflow}}},
    /^tin-test triangulation.status must provide invalidCount, converged or complete/
  );
  reject(
    {triangulation: {...triangulation, status: {...triangulation.status, count: undefined!}}},
    /^tin-test triangulation.status.count must be one packed view/
  );
  reject(
    {
      triangulation: {
        ...triangulation,
        status: {...triangulation.status, overflow: wrong as unknown as typeof overflow}
      }
    },
    /^tin-test triangulation.status.overflow must be packed.*uint32/
  );
  reject(
    {
      triangulation: {
        ...triangulation,
        status: {...triangulation.status, complete: props.output.validity}
      }
    },
    /^tin-test triangulation.status.complete must have 1 rows/
  );
});

function createOperationProps(): TinGridOperationProps {
  return {
    id: 'tin-operation-test',
    grid: TIN_GRID,
    parameters: 'parameters',
    positions: 'positions',
    values: 'source-values',
    triangulation: {
      triangles: 'triangles',
      status: {
        count: 'count',
        requiredCount: 'required',
        overflow: 'overflow',
        complete: 'source-complete'
      }
    },
    output: {
      values: 'values',
      validity: 'validity',
      status: {
        complete: 'result-complete',
        inputIncomplete: 'input-incomplete',
        invalidCount: 'invalid',
        unresolvedCount: 'unresolved'
      }
    }
  };
}

it('constructs the named operation with distinct logical source and output certificate ports', () => {
  const operation = new GPUTINGridOperation(createOperationProps());
  try {
    expect(operation.inputs['sourceComplete']).toBe('source-complete');
    expect(operation.outputs['complete'].value).toBe('result-complete');
  } finally {
    operation.destroy();
  }
});

it('rejects grouped output from a Delaunay producer and from a named descriptor', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const positions = createTransientView(graph, 'group-positions', 'float32x2', 6);
  const {count, requiredCount, overflow, converged} = props.triangulation.status;
  const tessellation = new GPUDelaunayTessellation({
    positions,
    groups: {ids: createTransientView(graph, 'group-ids', 'uint32', 6), count: 2},
    output: {
      triangles: props.triangulation.triangles,
      status: {count, requiredCount, overflow, converged},
      groups: {
        triangleCounts: createTransientView(graph, 'group-counts', 'uint32', 2),
        status: {converged: createTransientView(graph, 'group-converged', 'uint32', 2)}
      }
    }
  });
  expect(
    () =>
      new GPUTINGrid({
        ...props,
        positions,
        values: createTransientView(graph, 'group-values', 'float32', 6),
        triangulation: tessellation.props.output
      })
  ).toThrow(/^tin-test triangulation.groups must be absent/);

  const named = createOperationProps();
  const grouped = {
    ...named.triangulation,
    groups: {triangleCounts: 'group-counts', status: {converged: 'group-converged'}}
  };
  expect(
    () =>
      new GPUTINGridOperation({
        ...named,
        triangulation: grouped as unknown as TinGridOperationProps['triangulation']
      })
  ).toThrow(/^tin-operation-test triangulation.groups must be absent/);
});

it('reports malformed named-operation containers before copying nested fields', () => {
  const props = createOperationProps();
  const reject = (patch: Partial<TinGridOperationProps>, message: RegExp) =>
    expect(() => new GPUTINGridOperation({...props, ...patch})).toThrow(message);
  reject({grid: undefined!}, /^tin-operation-test grid must provide raster metadata/);
  reject(
    {grid: {...props.grid, affine: undefined!}},
    /^tin-operation-test grid.affine must contain six finite values/
  );
  reject(
    {triangulation: undefined!},
    /^tin-operation-test triangulation must provide packed triangles and source status/
  );
  reject(
    {output: undefined!},
    /^tin-operation-test output must provide values, validity and scalar status views/
  );
});

it('rejects invalid and aliased destinations and foreign graph declarations', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const {output} = props;
  expect(() => new GPUTINGrid({...props, output: undefined!})).toThrow(
    /^tin-test output must provide values, validity and scalar status views/
  );
  const reject = (patch: Partial<typeof output>, message: RegExp) =>
    expect(() => new GPUTINGrid({...props, output: {...output, ...patch}})).toThrow(message);
  reject({values: props.parameters}, /^tin-test output.values must have 36 rows/);
  reject(
    {values: output.validity as unknown as typeof output.values},
    /^tin-test output.values must be packed.*float32/
  );
  reject(
    {validity: output.values as unknown as typeof output.validity},
    /^tin-test output.validity must be packed.*uint32/
  );
  reject({validity: output.status.complete}, /^tin-test output.validity must have 36 rows/);
  const unexpected = {...output.status, overflow: output.status.complete};
  reject(
    {status: unexpected},
    /^tin-test output.status must contain complete, inputIncomplete, invalidCount and unresolvedCount/
  );
  reject(
    {status: {...output.status, complete: output.validity}},
    /^tin-test output.status.complete must have 1 rows/
  );
  reject(
    {status: {...output.status, complete: props.triangulation.status.count}},
    /^tin-test outputs must not share buffers with inputs: output.status.complete conflicts with triangulation.status.count/
  );
  reject(
    {status: {...output.status, complete: output.status.invalidCount}},
    /^tin-test output.values, output.validity and output.status must use distinct buffers/
  );
  const contributor = new GPUTINGrid(props);
  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
    /^tin-test views must belong to the target graph/
  );
});

it('captures view and grid identities and declares a bounded, eight-binding point search', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph, 129);
  const contributor = new GPUTINGrid(props);
  expect(contributor.band.storage.values).toBe(props.output.values);
  expect(contributor.band.validity).toBe(props.output.validity);
  props.grid.width = 200;
  props.triangulation.status.complete = undefined;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes).filter(
    item => item.operation === 'tin-grid'
  );
  expect(sources.length).toBeGreaterThanOrEqual(6);
  const traversal = sources.find(item => item.source.includes('fn locateInTriangle'))!;
  expect(traversal.constants['WIDTH']).toBe(6);
  expect(traversal.source).toContain('const BVH_NODE_COUNT: u32 = 511u;');
  expect(traversal.source).toContain('orientExactDeterminant(first, second, third)');
  expect(traversal.source).toContain(NEXT_BVH_SUBTREE_WGSL.trim());
  expect(traversal.source).toContain('cursor = nextBVHSubtree(cursor);');
  const groundSearch = getGroundSearchWGSL('delaunay', 2, 3);
  expect(groundSearch).toContain(NEXT_BVH_SUBTREE_WGSL.trim());
  expect(groundSearch).toContain('nextBVHSubtree(cursor);');
  expect(getStorageBindingCount(traversal.source)).toBe(8);
  expect(sources.some(item => item.source.includes('complete[completeOffset] != 1u'))).toBe(true);
  for (const {source} of sources) {
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    expect(new WgslReflect(source).entry.compute).toHaveLength(1);
  }
});

it('declares an empty raster publication without any BVH for zero triangle capacity', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const contributor = new GPUTINGrid(createProps(graph, 0));
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.some(item => item.source.includes('fn locateInTriangle'))).toBe(false);
  expect(sources.some(item => item.source.includes('validity[validityOffset + index] = 0u'))).toBe(
    true
  );
});

it('preflights candidate scratch against the device storage binding limit', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {...device.limits, maxStorageBufferBindingSize: 256}
  });
  const graph = new GPUCommandGraph(device);
  const contributor = new GPUTINGrid(createProps(graph));
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^tin-test cell candidates needs 576 bytes in one binding \(limit 256\)/
  );
});
