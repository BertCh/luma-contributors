// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSignedDistanceField,
  GPUSignedDistanceFieldOperation,
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT,
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE,
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT,
  getGPUSignedDistanceFieldParameterValues,
  type GPUSignedDistanceFieldProps
} from '../../../src/raster-analysis/signed-distance-field';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getPrivateMemoryBytes,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  AFFINE_CANCELLATION_GRID,
  AFFINE_CANCELLATION_RINGS,
  LONG_EDGE_GRID,
  LONG_EDGE_RINGS,
  MULTIPOLYGON_GRID,
  MULTIPOLYGON_RINGS,
  NEAR_DIAGONAL_GRID,
  NEAR_DIAGONAL_RINGS,
  NONZERO_CANCELLATION_GRID,
  computeSignedDistanceOracle
} from './signed-distance-field-oracle';

function createProps(graph: GPUCommandGraph): GPUSignedDistanceFieldProps {
  const grid = {...MULTIPOLYGON_GRID};
  const cellCount = grid.width * grid.height;
  return {
    id: 'sdf-test',
    grid,
    positions: createTransientView(graph, 'positions', 'float32x2', 11),
    ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 4),
    parameters: createTransientView(graph, 'parameters', 'float32', 8),
    output: {
      distances: createTransientView(graph, 'distances', 'float32', cellCount),
      validity: createTransientView(graph, 'validity', 'uint32', cellCount),
      status: {complete: createTransientView(graph, 'complete', 'uint32', 1)}
    }
  };
}

it('agrees with hand-computed edge, hole, exterior and disjoint-part distances', () => {
  const distances = computeSignedDistanceOracle(MULTIPOLYGON_GRID, MULTIPOLYGON_RINGS);
  const rowWidth = MULTIPOLYGON_GRID.width;
  expect(distances[0]).toBe(-0.25); // (0.5, 5), inside the shell and nearest the x=0.25 edge.
  expect(distances[rowWidth + 1]).toBe(0.5); // (1.5, 3), in the same-winding hole.
  expect(distances[rowWidth + 4]).toBe(0.25); // (4.5, 3), outside both parts.
  expect(distances[2 * rowWidth + 6]).toBe(-0.75); // (6.5, 1), in the separate triangle.
  expect(distances[rowWidth + 6]).toBeCloseTo(0.25, 12); // Diagonal perpendicular foot.
  expect(distances[2 * rowWidth + 8]).toBeCloseTo(0.65, 12); // Diagonal foot near the far endpoint.
  expect(
    computeSignedDistanceOracle(MULTIPOLYGON_GRID, MULTIPOLYGON_RINGS, 0.125).slice(0, 2)
  ).toEqual([-0.125, -0.125]);
});

it('checks the oracle with a unit determinant on both sides of the diagonal', () => {
  const distances = computeSignedDistanceOracle(NEAR_DIAGONAL_GRID, NEAR_DIAGONAL_RINGS);
  const magnitude = 1 / Math.hypot(8192, 8193);
  expect(distances[0]).toBeCloseTo(-magnitude, 12);
  expect(distances[1]).toBeCloseTo(magnitude, 12);
});

it('packs raster affine and band in the shared local frame', () => {
  const grid = {...MULTIPOLYGON_GRID, affine: [2, 1, 4_000_001, 0.5, -2, 6_000_007] as const};
  const target = new Float32Array(9).fill(42);
  expect(
    getGPUSignedDistanceFieldParameterValues(
      {localOrigin: [4_000_000, 6_000_000], maximumDistance: 5},
      grid,
      target
    )
  ).toBe(target);
  expect(Array.from(target)).toEqual([1, 7, 2, 1, 0.5, -2, -4.5, 5, 42]);
  expect(getGPUSignedDistanceFieldParameterValues({}, MULTIPOLYGON_GRID)[7]).toBe(Infinity);
  for (const maximumDistance of [-1, -Infinity, NaN, Number.MAX_VALUE]) {
    expect(() => getGPUSignedDistanceFieldParameterValues({maximumDistance}, grid)).toThrow(
      /^signed-distance-field maximumDistance must be zero, a positive normal float32, or Infinity/
    );
  }
  expect(() => getGPUSignedDistanceFieldParameterValues({}, grid, new Float32Array(7))).toThrow(
    /^signed-distance-field target must hold 8 values/
  );
});

it('validates grid, planar units and layouts at construction', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const reject = (patch: Partial<GPUSignedDistanceFieldProps>, message: RegExp) =>
    expect(() => new GPUSignedDistanceField({...props, ...patch})).toThrow(message);

  reject({grid: {...props.grid, width: 0}}, /^sdf-test grid.width must be an integer in/);
  reject({grid: {...props.grid, height: 0}}, /^sdf-test grid.height must be an integer in/);
  reject(
    {grid: {...props.grid, width: GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT}},
    /^sdf-test grid cells must be an integer in \[1, 4194304\]/
  );
  reject(
    {grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}},
    /^sdf-test grid.affine must contain six finite/
  );
  reject(
    {grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}},
    /^sdf-test grid.affine must be invertible/
  );
  reject(
    {grid: {...props.grid, affine: [1e-25, 0, 0, 0, 1e-25, 0]}},
    /^sdf-test grid.affine relative to localOrigin must be finite and invertible in float32/
  );
  reject(
    {
      grid: {
        ...props.grid,
        affine: [1, 0, GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE * 2, 0, 1, 0]
      }
    },
    /^sdf-test grid sample coordinates relative to localOrigin must be within/
  );
  reject(
    {grid: {...props.grid, pixelInterpretation: 'unknown' as 'area'}},
    /^sdf-test grid.pixelInterpretation must be area or point/
  );
  reject({localOrigin: [NaN, 0]}, /^sdf-test localOrigin must contain two finite coordinates/);
  reject({cellSizeMode: 'web-mercator'}, /^sdf-test cellSizeMode must be uniform/);
  reject(
    {grid: {...props.grid, affine: [1, 2 ** -140, 0, 0, 1, 0]}},
    /^sdf-test grid.affine relative to localOrigin must use normal float32 coefficients or zero/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^sdf-test spatialContext does not support longitude-latitude coordinates/
  );
  reject(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    /^sdf-test spatialContext does not support the none metric/
  );

  reject(
    {parameters: createTransientView(graph, 'short-parameters', 'float32', 7)},
    /^sdf-test parameters must contain at least 8 float32 rows/
  );
  const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 8);
  reject(
    {parameters: wrongFormat as unknown as GPUSignedDistanceFieldProps['parameters']},
    /^sdf-test parameters must be packed.*float32/
  );
  reject(
    {positions: wrongFormat as unknown as GPUSignedDistanceFieldProps['positions']},
    /^sdf-test positions must be packed.*float32x2/
  );
  reject(
    {
      positions: createTransientView(
        graph,
        'large-positions',
        'float32x2',
        GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT + 1
      )
    },
    /^sdf-test positions.length must be an integer in \[0, 65536\]/
  );
  reject(
    {positions: createTransientView(graph, 'short-positions', 'float32x2', 2)},
    /^sdf-test positions.length must be zero or at least three/
  );
  reject(
    {ringOffsets: props.parameters as unknown as GPUSignedDistanceFieldProps['ringOffsets']},
    /^sdf-test ringOffsets must be packed.*uint32/
  );
  reject(
    {ringOffsets: createTransientView(graph, 'short-offsets', 'uint32', 1)},
    /^sdf-test ringOffsets ring count must be an integer in \[1, 3\]/
  );
  reject(
    {ringOffsets: createTransientView(graph, 'large-offsets', 'uint32', 5)},
    /^sdf-test ringOffsets ring count must be an integer in \[1, 3\]/
  );

  const {output} = props;
  reject(
    {output: {...output, distances: wrongFormat as unknown as typeof output.distances}},
    /^sdf-test output.distances must be packed.*float32/
  );
  reject(
    {output: {...output, validity: props.parameters as unknown as typeof output.validity}},
    /^sdf-test output.validity must be packed.*uint32/
  );
  reject(
    {
      output: {
        ...output,
        status: {complete: props.parameters as unknown as typeof output.status.complete}
      }
    },
    /^sdf-test output.status.complete must be packed.*uint32/
  );
  reject(
    {output: {...output, distances: props.parameters}},
    /^sdf-test output.distances must have 27 rows/
  );
  reject(
    {output: {...output, validity: wrongFormat}},
    /^sdf-test output.validity must have 27 rows/
  );
  reject(
    {output: {...output, status: {complete: wrongFormat}}},
    /^sdf-test output.status.complete must have 1 rows/
  );
  reject(
    {
      output: {
        ...output,
        status: {...output.status, approximation: wrongFormat} as typeof output.status
      }
    },
    /^sdf-test output.status supports only complete/
  );
  const liveParameters = createTransientView(graph, 'large-parameters', 'float32', 27);
  reject(
    {parameters: liveParameters, output: {...output, distances: liveParameters}},
    /^sdf-test outputs must not share buffers with inputs: output.distances conflicts with parameters/
  );
  const aliasedStatus = graph.createDataView(output.validity.buffer, {format: 'uint32', length: 1});
  reject(
    {output: {...output, status: {complete: aliasedStatus}}},
    /^sdf-test output.distances, output.validity and output.status.complete must use distinct buffers/
  );
});

it('captures mutable props and bounds both BVH command routes and bindings', () => {
  for (const vertexCount of [0, 11, GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT]) {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    const props = createProps(graph);
    props.positions = createTransientView(graph, 'sized-positions', 'float32x2', vertexCount);
    if (vertexCount === 0)
      props.ringOffsets = createTransientView(graph, 'empty-offsets', 'uint32', 1);
    const contributor = new GPUSignedDistanceField(props);
    props.grid.width = 1;
    props.grid.pixelInterpretation = 'point';
    props.output.status.complete = props.output.validity;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.at(-1)?.id).toBe('sdf-test-publish');
    const kernelSources = getGPUCommandNodeKernelSources(nodes);
    expect(kernelSources.every(kernel => getStorageBindingCount(kernel.source) <= 8)).toBe(true);
    const init = kernelSources.find(kernel => kernel.id.includes('sdf-test-init'));
    expect(init?.constants).toMatchObject({WIDTH: 9, HEIGHT: 3, PIXEL_SHIFT: 0.5});
    expect(init?.source).toContain('let gridValid = hasInvertiblePackedAxes()');
    expect(init?.source).toContain('band >= 0x00800000u');
    const sample = kernelSources.find(kernel => kernel.id.includes('sdf-test-sample'));
    if (vertexCount > 0) {
      if (!sample) throw new Error('Expected the signed-distance sample shader');
      // The shared raster kernel audit allows 8 KiB of private storage per invocation.
      expect(getPrivateMemoryBytes(sample)).toBeLessThanOrEqual(8192);
      expect(sample.constants['LEAF_CAPACITY']).toBe(vertexCount === 11 ? 16 : vertexCount);
      expect(sample.source).toContain('if (cancellation || cross.significand == 0.0)');
      expect(sample.source).toContain('inside != getRightSubtreeParity(node, point.y)');
      expect(sample.source).toContain('stack[pending] = select(left, right, leftFirst)');
      expect(sample.source).toContain('visited < nodeCount');
    } else {
      expect(sample).toBeUndefined();
      expect(nodes.map(node => node.id)).toEqual([
        'sdf-test-init',
        'sdf-test-empty',
        'sdf-test-publish'
      ]);
    }
  }
});

it('enforces operation port names before lowering', () => {
  expect(
    () =>
      new GPUSignedDistanceFieldOperation({
        grid: MULTIPOLYGON_GRID,
        positions: 'positions',
        ringOffsets: 'ring-offsets',
        parameters: 'parameters',
        output: {distances: 'distances', validity: 'validity', status: {complete: 'validity'}}
      })
  ).toThrow(/signed-distance-field.*validity/);
});

it('recovers the affine unit term and the long-edge boundary in the CPU oracle', () => {
  expect(computeSignedDistanceOracle(AFFINE_CANCELLATION_GRID, AFFINE_CANCELLATION_RINGS)[3]).toBe(
    -0.5
  );
  const ring = LONG_EDGE_RINGS[0];
  for (const winding of [ring, [...ring].reverse()]) {
    expect(computeSignedDistanceOracle(LONG_EDGE_GRID, [winding])[0]).toBe(0);
  }
});

it('checks the oracle against the analytic distance for a nonzero cancelled determinant', () => {
  expect(Math.fround(8192 * 8190) - Math.fround(8193 * 8189)).toBe(4);
  expect(8192 * 8190 - 8193 * 8189).toBe(3);
  const ring = NEAR_DIAGONAL_RINGS[0];
  for (const winding of [ring, [...ring].reverse()]) {
    expect(computeSignedDistanceOracle(NONZERO_CANCELLATION_GRID, [winding])[0]).toBeCloseTo(
      3 / Math.hypot(8192, 8193),
      11
    );
  }
});

it('separates a true zero band from positive values that round to subnormal or zero', () => {
  for (const maximumDistance of [2 ** -140, 2 ** -160]) {
    expect(() =>
      getGPUSignedDistanceFieldParameterValues({maximumDistance}, MULTIPOLYGON_GRID)
    ).toThrow(
      /^signed-distance-field maximumDistance must be zero, a positive normal float32, or Infinity/
    );
  }
  expect(getGPUSignedDistanceFieldParameterValues({maximumDistance: 0}, MULTIPOLYGON_GRID)[7]).toBe(
    0
  );
  expect(
    getGPUSignedDistanceFieldParameterValues({maximumDistance: 2 ** -126}, MULTIPOLYGON_GRID)[7]
  ).toBe(2 ** -126);
});

it('rejects unsupported inherited status destinations without calling their getters', () => {
  let reads = 0;
  const inherited = Object.defineProperty({}, 'approximation', {
    get() {
      reads++;
      throw new Error('unexpected getter access');
    }
  });
  const props = createProps(new GPUCommandGraph(createNullWebGPUDevice()));
  props.output.status = Object.assign(Object.create(inherited), props.output.status);
  expect(() => new GPUSignedDistanceField(props)).toThrow(
    /^sdf-test output.status supports only complete/
  );
  expect(
    () =>
      new GPUSignedDistanceFieldOperation({
        grid: props.grid,
        positions: 'positions',
        ringOffsets: 'ring-offsets',
        parameters: 'parameters',
        output: {
          distances: 'distances',
          validity: 'validity',
          status: Object.assign(Object.create(inherited), {complete: 'complete'})
        }
      })
  ).toThrow(/^signed-distance-field output.status supports only complete/);
  expect(reads).toBe(0);
});

it('allocates distance and validity rows from the target grid', () => {
  const operation = new GPUSignedDistanceFieldOperation({
    grid: {...MULTIPOLYGON_GRID, width: 512, height: 512},
    positions: 'positions',
    ringOffsets: 'ring-offsets',
    parameters: 'parameters',
    output: {distances: 'distances', validity: 'validity', status: {complete: 'complete'}}
  });
  expect(operation.outputs['distances'].length).toBe(262_144);
  expect(operation.outputs['validity'].length).toBe(262_144);
  expect(operation.outputs['complete'].length).toBe(1);
});
