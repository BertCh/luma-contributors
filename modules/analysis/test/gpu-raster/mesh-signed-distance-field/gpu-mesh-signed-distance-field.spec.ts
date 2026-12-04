// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPURepresentationVolumeGrid} from '../../../src/analysis-core/representation-contract/representation-descriptor';
import {
  getGPUMeshSignedDistanceFieldParameterValues,
  GPUMeshSignedDistanceField,
  GPUMeshSignedDistanceFieldOperation
} from '../../../src/gpu-spatial-analysis/mesh-signed-distance-field/index';
import type {GPUMeshSignedDistanceFieldSearchOptions} from '../../../src/gpu-spatial-analysis/mesh-signed-distance-field/mesh-signed-distance-field-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  combineCubes,
  makeBudgetMesh,
  makeCube
} from '../../gpu-spatial-analysis/winding-number/winding-number-oracle';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  BOX_GRID,
  CANCELLING_FACE,
  CANCELLING_FACE_GRID,
  CANCELLING_PLACEMENT_GRID,
  CAVITY_GRID,
  DISTANCE_SEARCH_LOOSE_BOX,
  DISTANCE_SEARCH_POINT_GRID,
  FACE_PROJECTION_GRID,
  FACE_PROJECTION_MESH,
  FLIPPED_BOX_GRID,
  LOWER_WINDING_BAND_GRID,
  LOWER_WINDING_BAND_MESH,
  LOWER_WINDING_BAND_TOLERANCE,
  OPEN_BOX_GRID,
  SEGMENT_RESIDUAL_GRID,
  SEGMENT_RESIDUAL_MESH,
  SPHERE_GRID,
  THIN_FACE,
  THIN_FACE_GRID,
  UNIT_SPHERE_MINIMUM_FACET_RADIUS,
  X_PLANE_FACE,
  getBoxDistance,
  getDistanceSearchPointMagnitudes,
  getMeshFieldReference,
  makeDistanceSearchPointMesh,
  makeFlippedBox,
  makeLateNearestMesh,
  makeSphereMesh,
  type ReferenceMesh
} from './mesh-signed-distance-field-oracle';

type FieldValues = {
  distances: number[];
  unsignedDistances: number[];
  windingNumber: number[];
  validity: number[];
  status: {
    complete: number;
    unresolvedCount: number;
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
  };
};

type Frame = FieldValues & {
  floatWords: Pick<FieldValues, 'distances' | 'unsignedDistances' | 'windingNumber'>;
};

type Inputs = {parameters: Float32Array; positions: Float32Array; triangles: Uint32Array};
const SENTINEL = 123;
const FLOAT_SENTINEL_WORD = new Uint32Array(Float32Array.of(SENTINEL).buffer)[0];
const EXACT_DIRECTION_SEGMENT_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [2 ** -60, -(2 ** -60), 0],
  spacing: [1, 1, 1]
};
const EXACT_DIRECTION_SEGMENT_MESH: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(-1, -1, 0, 1, 1, 0),
  triangles: Uint32Array.of(0, 1, 0)
};

function getFloatValues(words: number[]): number[] {
  return Array.from(new Float32Array(Uint32Array.from(words).buffer));
}

async function withMeshField<Result>(
  grid: GPURepresentationVolumeGrid,
  mesh: ReferenceMesh,
  check: (submit: (updates?: Partial<Inputs>) => Promise<Frame>) => Promise<Result>,
  maximumIterations?: number,
  distanceSearch?: GPUMeshSignedDistanceFieldSearchOptions,
  robustNumerics?: boolean
): Promise<Result> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  const input = <Format extends 'float32' | 'float32x3' | 'uint32x3'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array,
    wordsPerRow: number
  ) => {
    const packed =
      values instanceof Float32Array
        ? new Float32Array(values.length + wordsPerRow).fill(NaN)
        : new Uint32Array(values.length + wordsPerRow).fill(0xffffffff);
    packed.set(values, wordsPerRow);
    const buffer = createInputBuffer(device, packed);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const byteOffset = wordsPerRow * 4;
    return {
      buffer,
      byteOffset,
      view: graph.createDataView(handle, {format, byteOffset, length: values.length / wordsPerRow})
    };
  };
  const output = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 2);
    buffers.push(buffer);
    buffer.write(
      format === 'float32'
        ? new Float32Array(length + 2).fill(SENTINEL)
        : new Uint32Array(length + 2).fill(SENTINEL)
    );
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      view: graph.createDataView(handle, {format, length, byteOffset: 4}),
      read: async () => {
        const rows = await readUint32(buffer);
        const sentinelWord = format === 'float32' ? FLOAT_SENTINEL_WORD : SENTINEL;
        expect([rows[0], rows[length + 1]], id).toEqual([sentinelWord, sentinelWord]);
        return rows.slice(1, length + 1);
      }
    };
  };
  try {
    const parameters = input(
      'parameters',
      'float32',
      getGPUMeshSignedDistanceFieldParameterValues(grid),
      1
    );
    const positions = input('positions', 'float32x3', mesh.positions, 3);
    const triangles = input('triangles', 'uint32x3', mesh.triangles, 3);
    const cellCount = grid.dimensions[0] * grid.dimensions[1] * grid.dimensions[2];
    const distances = output('distances', 'float32', cellCount);
    const unsignedDistances = output('unsigned-distances', 'float32', cellCount);
    const winding = output('winding-number', 'float32', cellCount);
    const validity = output('validity', 'uint32', cellCount);
    const complete = output('complete', 'uint32', 1);
    const unresolved = output('unresolved-count', 'uint32', 1);
    const iterations = output('iteration-count', 'uint32', 1);
    const converged = output('converged', 'uint32', 1);
    const exhausted = output('iteration-limit-reached', 'uint32', 1);

    graph.add(
      new GPUMeshSignedDistanceField({
        grid: {...grid, parameters: parameters.view},
        positions: positions.view,
        triangles: triangles.view,
        maximumIterations,
        distanceSearch,
        robustNumerics,
        output: {
          distances: distances.view,
          unsignedDistances: unsignedDistances.view,
          windingNumber: winding.view,
          validity: validity.view,
          status: {
            complete: complete.view,
            unresolvedCount: unresolved.view,
            iterationCount: iterations.view,
            converged: converged.view,
            iterationLimitReached: exhausted.view
          }
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;

    return await check(async (updates = {}) => {
      if (updates.parameters) parameters.buffer.write(updates.parameters, parameters.byteOffset);
      if (updates.positions) positions.buffer.write(updates.positions, positions.byteOffset);
      if (updates.triangles) triangles.buffer.write(updates.triangles, triangles.byteOffset);
      submitGraph(device, compiledGraph);
      const [
        distancesRows,
        unsignedRows,
        windingRows,
        validityRows,
        completeRows,
        unresolvedRows,
        iterationRows,
        convergedRows,
        exhaustedRows
      ] = await Promise.all([
        distances.read(),
        unsignedDistances.read(),
        winding.read(),
        validity.read(),
        complete.read(),
        unresolved.read(),
        iterations.read(),
        converged.read(),
        exhausted.read()
      ]);
      return {
        distances: getFloatValues(distancesRows),
        unsignedDistances: getFloatValues(unsignedRows),
        windingNumber: getFloatValues(windingRows),
        floatWords: {
          distances: distancesRows,
          unsignedDistances: unsignedRows,
          windingNumber: windingRows
        },
        validity: validityRows,
        status: {
          complete: completeRows[0],
          unresolvedCount: unresolvedRows[0],
          iterationCount: iterationRows[0],
          converged: convergedRows[0],
          iterationLimitReached: exhaustedRows[0]
        }
      };
    });
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectNumbers(actual: number[], expected: number[], tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `row ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `row ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `row ${index}`).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(value))
      );
    }
  }
}

function expectMeshField(
  actual: FieldValues,
  expected: ReturnType<typeof getMeshFieldReference>,
  iterationCount: number,
  converged = 1
): void {
  expectNumbers(actual.distances, expected.distances, 3e-6);
  expectNumbers(actual.unsignedDistances, expected.unsignedDistances, 3e-6);
  expectNumbers(actual.windingNumber, expected.windingNumber, 3e-5);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.status).toEqual({
    complete: Number(expected.unresolvedCount === 0 && converged === 1),
    unresolvedCount: expected.unresolvedCount,
    iterationCount,
    converged,
    iterationLimitReached: 1 - converged
  });
  for (const [index, distance] of expected.distances.entries()) {
    if (Number.isFinite(distance))
      expect(Math.sign(actual.distances[index])).toBe(Math.sign(distance));
  }
}

it('samples the metric box on unequal axes and keeps a zero on the boundary', async () => {
  const mesh = makeCube();
  const expected = getMeshFieldReference(mesh, BOX_GRID);
  await withMeshField(BOX_GRID, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, expected, 1);
    expectNumbers(
      field.distances,
      expected.points.map(point => getBoxDistance(point)),
      3e-6
    );
    expect(field.distances[0]).toBe(0);
    expect(field.distances[16]).toBe(-0.5);
  });
});

it('matches exhaustive sphere triangles spanning both tiles and preserves analytic sphere bounds', async () => {
  const mesh = makeSphereMesh();
  const expected = getMeshFieldReference(mesh, SPHERE_GRID);
  const lastTile = getMeshFieldReference(
    {...mesh, triangles: mesh.triangles.slice(64 * 3)},
    SPHERE_GRID
  );
  await withMeshField(SPHERE_GRID, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, expected, 2);
    // The first query is west of the sphere. Discarding the west-facing first tile
    // would leave only triangles with x >= 0, more than a unit away from this query.
    expect(lastTile.unsignedDistances[0]).toBeGreaterThan(1);
    expect(field.unsignedDistances[0]).toBeLessThan(0.25);
    for (const [index, point] of expected.points.entries()) {
      const radius = Math.hypot(...point);
      expect(Math.abs(field.distances[index] - (radius - 1))).toBeLessThan(
        1 - UNIT_SPHERE_MINIMUM_FACET_RADIUS + 1e-6
      );
      if (radius < UNIT_SPHERE_MINIMUM_FACET_RADIUS || radius > 1) {
        expect(Math.sign(field.distances[index])).toBe(Math.sign(radius - 1));
      }
    }
  });
});

it('recovers a positive oblique face residual and withholds its near-threshold sign', async () => {
  await withMeshField(CANCELLING_FACE_GRID, CANCELLING_FACE, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(CANCELLING_FACE, CANCELLING_FACE_GRID), 1);
    expect(field.unsignedDistances[0] / (2 ** -26 / Math.SQRT2)).toBeCloseTo(1, 6);
    expect(field.windingNumber[0]).toBeCloseTo(0.5, 6);
    expect(field.distances[0]).toBeNaN();
    expect(field.validity).toEqual([0]);
    expect(field.status).toMatchObject({complete: 0, unresolvedCount: 1});
  });
});

it('keeps the fourth sample off the plane after packed grid placement cancellation', async () => {
  await withMeshField(CANCELLING_PLACEMENT_GRID, X_PLANE_FACE, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(X_PLANE_FACE, CANCELLING_PLACEMENT_GRID), 1);
    expect(field.unsignedDistances[3]).toBe(2 ** -23);
    expect(field.windingNumber[3]).toBeCloseTo(0.5, 6);
    expect(field.distances[3]).toBeNaN();
    expect(field.validity[3]).toBe(0);
    expect(field.status).toMatchObject({complete: 0, unresolvedCount: 1});
  });
});

it('certifies the thin, nondegenerate face at the hand-computed interior point', async () => {
  await withMeshField(THIN_FACE_GRID, THIN_FACE, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(THIN_FACE, THIN_FACE_GRID), 1);
    expect(field.distances).toEqual([0]);
    expect(field.unsignedDistances).toEqual([0]);
    expect(field.validity).toEqual([1]);
    expect(field.status).toMatchObject({complete: 1, unresolvedCount: 0});
  });
});

it('keeps the magnitude across an open hole and refreshes sign on tolerance replay', async () => {
  const mesh = makeCube(1, true);
  await withMeshField(OPEN_BOX_GRID, mesh, async submit => {
    const uncertain = await submit();
    expectMeshField(uncertain, getMeshFieldReference(mesh, OPEN_BOX_GRID), 1);
    expect(uncertain.validity).toEqual([0, 0, 1]);
    const windingTolerance = 0.01;
    const parameters = getGPUMeshSignedDistanceFieldParameterValues({
      ...OPEN_BOX_GRID,
      windingTolerance
    });
    const signed = await submit({parameters});
    expectMeshField(signed, getMeshFieldReference(mesh, OPEN_BOX_GRID, {windingTolerance}), 1);
    expect(signed.distances[0]).toBe(-1);
    expect(signed.distances[1]).toBeGreaterThan(1);
  });
});

it('withholds uncertain flipped-face signs while keeping exact boundary zero', async () => {
  const mesh = makeFlippedBox();
  await withMeshField(FLIPPED_BOX_GRID, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(mesh, FLIPPED_BOX_GRID), 1);
    expect(field.validity).toEqual([1, 0, 0, 1, 1]);
    expect(field.unsignedDistances).toEqual([1, 0.75, 0.5, 0.25, 0]);
    expect(field.distances[4]).toBe(0);
    expect(field.windingNumber[4]).toBeNaN();
  });
});

it('clears stale fields on malformed replay and recovers after restoring the input', async () => {
  const mesh = makeCube();
  await withMeshField(BOX_GRID, mesh, async submit => {
    const expected = getMeshFieldReference(mesh, BOX_GRID);
    expectMeshField(await submit(), expected, 1);
    const parameters = getGPUMeshSignedDistanceFieldParameterValues(BOX_GRID);
    const badSpacing = parameters.slice();
    badSpacing[3] = 0;
    const badTriangles = mesh.triangles.slice();
    badTriangles[badTriangles.length - 1] = 99;
    const badPositions = mesh.positions.slice();
    badPositions[0] = 2 ** 41;
    for (const {updates, invalidWinding} of [
      {updates: {parameters: badSpacing}, invalidWinding: true},
      {updates: {parameters, triangles: badTriangles}, invalidWinding: true},
      {updates: {triangles: mesh.triangles, positions: badPositions}, invalidWinding: false}
    ]) {
      const field = await submit(updates);
      expect(field.distances.every(Number.isNaN)).toBe(true);
      expect(field.unsignedDistances.every(Number.isNaN)).toBe(true);
      if (invalidWinding) expect(field.windingNumber.every(Number.isNaN)).toBe(true);
      expect(field.validity).toEqual(Array(36).fill(0));
      expect(field.status).toEqual({
        complete: 0,
        unresolvedCount: 36,
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0
      });
    }
    expectMeshField(await submit({positions: mesh.positions}), expected, 1);
  });
});

it('rejects subnormal raw tolerance and origin words on replay', async () => {
  const grid = {...FLIPPED_BOX_GRID, dimensions: [1, 1, 1] as const};
  const mesh = makeCube();
  await withMeshField(grid, mesh, async submit => {
    const parameters = getGPUMeshSignedDistanceFieldParameterValues(grid);
    const expected = getMeshFieldReference(mesh, grid);
    expectMeshField(await submit(), expected, 1);
    for (const parameterIndex of [6, 0]) {
      const subnormal = parameters.slice();
      new Uint32Array(subnormal.buffer)[parameterIndex] = 0x00000200; // 2^-140
      const field = await submit({parameters: subnormal});
      expect(field.distances[0]).toBeNaN();
      expect(field.unsignedDistances[0]).toBeNaN();
      expect(field.windingNumber[0]).toBeNaN();
      expect(field.validity).toEqual([0]);
      expect(field.status).toMatchObject({complete: 0, unresolvedCount: 1});
    }
    expectMeshField(await submit({parameters}), expected, 1);
  });
});

it('publishes only the distance and winding prefix when the tile budget expires', async () => {
  const mesh = makeBudgetMesh();
  const grid = {...FLIPPED_BOX_GRID, dimensions: [1, 1, 1] as const};
  for (const maximumIterations of [0, 1]) {
    await withMeshField(
      grid,
      mesh,
      async submit => {
        const field = await submit();
        expectMeshField(
          field,
          getMeshFieldReference(mesh, grid, {maximumTriangles: maximumIterations * 64}),
          maximumIterations,
          0
        );
        expect(field.distances[0]).toBeNaN();
        if (maximumIterations === 1) {
          expect(field.windingNumber[0]).toBeCloseTo(1, 5);
          expect(field.unsignedDistances[0]).toBe(1);
        }
      },
      maximumIterations
    );
  }
});

it('includes triangle 65 only when the distance traversal has a second tile', async () => {
  const mesh = makeLateNearestMesh();
  const grid = {...FLIPPED_BOX_GRID, dimensions: [1, 1, 1] as const};
  await withMeshField(
    grid,
    mesh,
    async submit => {
      const field = await submit();
      expectMeshField(field, getMeshFieldReference(mesh, grid, {maximumTriangles: 64}), 1, 0);
      expect(field.unsignedDistances).toEqual([4]);
    },
    1
  );
  await withMeshField(
    grid,
    mesh,
    async submit => {
      const field = await submit();
      expectMeshField(field, getMeshFieldReference(mesh, grid), 2);
      expect(field.unsignedDistances).toEqual([1]);
    },
    2
  );
});

it('publishes complete no-data for an empty mesh and retains tiny degenerate-segment distances', async () => {
  const grid = {
    ...FLIPPED_BOX_GRID,
    dimensions: [1, 2, 1] as const,
    origin: [0.25, 0, 0] as const,
    spacing: [1, 2 ** -70, 1] as const
  };
  const empty: ReferenceMesh = {
    kind: 'triangle-mesh',
    positions: new Float32Array(),
    triangles: new Uint32Array()
  };
  await withMeshField(grid, empty, async submit => {
    expectMeshField(await submit(), getMeshFieldReference(empty, grid), 0);
  });

  const segment: ReferenceMesh = {
    kind: 'triangle-mesh',
    positions: Float32Array.of(-2, 0, 0, 2, 0, 0, 0, 0, 0),
    triangles: Uint32Array.of(0, 1, 2)
  };
  await withMeshField(grid, segment, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(segment, grid), 1);
    expect(field.distances[0]).toBe(0);
    expect(field.distances[1] / 2 ** -70).toBeCloseTo(1, 6);
  });
});

it('certifies a diagonal degenerate triangle at its midpoint and measures an off-segment sample', async () => {
  const grid: GPURepresentationVolumeGrid = {
    dimensions: [1, 2, 1],
    sampleLocation: 'lattice-point',
    origin: [13, 7, 0],
    spacing: [1, 1 / 16, 1]
  };
  const mesh: ReferenceMesh = {
    kind: 'triangle-mesh',
    positions: Float32Array.of(0, 0, 0, 26, 14, 0),
    triangles: Uint32Array.of(0, 1, 0)
  };
  const offSegmentDistance = 13 / 16 / Math.hypot(13, 7);
  await withMeshField(grid, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(mesh, grid), 1);
    expect(field.distances[0]).toBe(0);
    expect(field.unsignedDistances[0]).toBe(0);
    expect(field.distances[1]).toBeGreaterThan(0);
    expect(Math.abs(field.unsignedDistances[1] - offSegmentDistance)).toBeLessThanOrEqual(3e-6);
    expect(field.windingNumber).toEqual([0, 0]);
    expect(field.validity).toEqual([1, 1]);
    expect(field.status).toMatchObject({complete: 1, unresolvedCount: 0});
  });
});

async function runMeshFieldOperation(
  grid: GPURepresentationVolumeGrid,
  mesh: ReferenceMesh,
  distanceSearch?: GPUMeshSignedDistanceFieldSearchOptions,
  robustNumerics?: boolean
): Promise<FieldValues> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUMeshSignedDistanceFieldOperation({
    grid: {...grid, parameters: 'grid-values'},
    positions: 'positions',
    triangles: 'triangles',
    distanceSearch,
    robustNumerics,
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
        iterationLimitReached: 'exhausted'
      }
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      'grid-values': {
        format: 'float32',
        values: getGPUMeshSignedDistanceFieldParameterValues(grid)
      },
      positions: {format: 'float32x3', values: mesh.positions},
      triangles: {format: 'uint32x3', values: mesh.triangles}
    },
    operations: [operation],
    outputs: [
      'signed',
      'unsigned',
      'winding',
      'validity',
      'complete',
      'unresolved',
      'iterations',
      'converged',
      'exhausted'
    ]
  });
  return {
    distances: Array.from(result['signed']),
    unsignedDistances: Array.from(result['unsigned']),
    windingNumber: Array.from(result['winding']),
    validity: Array.from(result['validity']),
    status: {
      complete: result['complete'][0],
      unresolvedCount: result['unresolved'][0],
      iterationCount: result['iterations'][0],
      converged: result['converged'][0],
      iterationLimitReached: result['exhausted'][0]
    }
  };
}

it('lowers the operation form and preserves a nested cavity', async () => {
  const mesh = combineCubes(true);
  const expected = getMeshFieldReference(mesh, CAVITY_GRID);
  const field = await runMeshFieldOperation(CAVITY_GRID, mesh);
  expectMeshField(field, expected, 1);
  expectNumbers(
    field.distances,
    expected.points.map(point => Math.max(getBoxDistance(point), -getBoxDistance(point, 0.5))),
    3e-6
  );
});

it('forwards the operation visit budget and preserves the best visited triangle', async () => {
  const grid = {...DISTANCE_SEARCH_POINT_GRID, dimensions: [1, 1, 1] as const};
  const field = await runMeshFieldOperation(grid, DISTANCE_SEARCH_LOOSE_BOX, {
    maximumIterations: 2
  });
  // The root and the face consume the budget. The closer point has yet to be visited.
  expectNumbers(field.unsignedDistances, [Math.SQRT2], 3e-6);
  expect(field.distances).toEqual([NaN]);
  expect(field.windingNumber).toEqual([0]);
  expect(field.validity).toEqual([0]);
  expect(field.status).toEqual({
    complete: 0,
    unresolvedCount: 1,
    iterationCount: 1,
    converged: 0,
    iterationLimitReached: 1
  });
});

it('forwards cancellation recovery through the graph operation', async () => {
  const field = await runMeshFieldOperation(
    EXACT_DIRECTION_SEGMENT_GRID,
    EXACT_DIRECTION_SEGMENT_MESH,
    {},
    true
  );
  expect(field.unsignedDistances[0] / (Math.SQRT2 * 2 ** -60)).toBeCloseTo(1, 5);
  expect(field.validity).toEqual([1]);
});

it('preserves the original exhaustive magnitude when a face-side calculation cancels', async () => {
  await withMeshField(FACE_PROJECTION_GRID, FACE_PROJECTION_MESH, async submit => {
    const frame = await submit();
    expect(frame.floatWords.unsignedDistances).toEqual([0x3b800000]); // 1/256
  });
});

it.each([
  undefined,
  {}
])('measures the closer point when the face projection is outside (%j)', async distanceSearch => {
  await withMeshField(
    FACE_PROJECTION_GRID,
    FACE_PROJECTION_MESH,
    async submit => {
      const frame = await submit();
      expect(frame.unsignedDistances).toEqual([1 / 128]);
      expectMeshField(frame, getMeshFieldReference(FACE_PROJECTION_MESH, FACE_PROJECTION_GRID), 1);
    },
    undefined,
    distanceSearch,
    true
  );
});

it('certifies an oblique projection just inside a face edge', async () => {
  const grid: GPURepresentationVolumeGrid = {
    dimensions: [1, 1, 1],
    sampleLocation: 'lattice-point',
    origin: [1, -(2 ** -18), 2 ** -15],
    spacing: [1, 1, 1]
  };
  const mesh: ReferenceMesh = {
    kind: 'triangle-mesh',
    positions: Float32Array.of(0, 0, 0, 4, 0, 0, 0, 4, 4),
    triangles: Uint32Array.of(0, 1, 2)
  };
  // The plane is z=y. The foot has y=z=(2^-15 - 2^-18)/2, inside the face.
  const expected = (2 ** -15 + 2 ** -18) / Math.SQRT2;
  await withMeshField(
    grid,
    mesh,
    async submit => {
      const frame = await submit();
      expect(frame.unsignedDistances[0] / expected).toBeCloseTo(1, 5);
    },
    undefined,
    undefined,
    true
  );
});

it.each([
  undefined,
  {}
])('recovers the positive degenerate segment residual (%j)', async distanceSearch => {
  const expected = 2 ** -25 / Math.sqrt(10);
  await withMeshField(
    SEGMENT_RESIDUAL_GRID,
    SEGMENT_RESIDUAL_MESH,
    async submit => {
      const frame = await submit();
      expect(frame.unsignedDistances[0] / expected).toBeCloseTo(1, 5);
      expect(frame.distances[0] / expected).toBeCloseTo(1, 5);
      expect(frame.windingNumber).toEqual([0]);
      expect(frame.validity).toEqual([1]);
      expect(frame.status).toMatchObject({complete: 1, unresolvedCount: 0});
    },
    undefined,
    distanceSearch,
    true
  );
});

it.each([
  undefined,
  {}
])('preserves no-data when the legacy segment residual cancels (%j)', async distanceSearch => {
  // Both endpoint subtractions round to equal XY components. The direction uses exact ±1.
  await withMeshField(
    EXACT_DIRECTION_SEGMENT_GRID,
    EXACT_DIRECTION_SEGMENT_MESH,
    async submit => {
      const frame = await submit();
      expect(frame.floatWords).toEqual({
        distances: [0x7fc00000],
        unsignedDistances: [0x7fc00000],
        windingNumber: [0]
      });
      expect(frame.validity).toEqual([0]);
      expect(frame.status).toEqual({
        complete: 0,
        unresolvedCount: 1,
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0
      });
    },
    undefined,
    distanceSearch
  );
});

it.each([
  undefined,
  {}
])('preserves the rounded winding band by default and opts into the exact endpoint (%j)', async distanceSearch => {
  const expected = 9 / (8 * Math.PI * 4096 ** 2);
  const parameters = getGPUMeshSignedDistanceFieldParameterValues({
    ...LOWER_WINDING_BAND_GRID,
    windingTolerance: LOWER_WINDING_BAND_TOLERANCE
  });
  const compatibility = await withMeshField(
    LOWER_WINDING_BAND_GRID,
    LOWER_WINDING_BAND_MESH,
    async submit => {
      const frame = await submit({parameters});
      expect(frame.floatWords.distances).toEqual([0x7fc00000]);
      expect(frame.floatWords.unsignedDistances).toEqual([0x45800000]); // 4096
      expect(frame.windingNumber[0] / expected).toBeCloseTo(1, 4);
      expect(frame.validity).toEqual([0]);
      expect(frame.status).toEqual({
        complete: 0,
        unresolvedCount: 1,
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0
      });
      return frame;
    },
    undefined,
    distanceSearch
  );
  await withMeshField(
    LOWER_WINDING_BAND_GRID,
    LOWER_WINDING_BAND_MESH,
    async submit => {
      const frame = await submit({parameters});
      expect(frame.floatWords.windingNumber).toEqual(compatibility.floatWords.windingNumber);
      expect(frame.windingNumber[0]).toBeLessThan(2 ** -25);
      expect(frame.unsignedDistances).toEqual([4096]);
      expect(frame.distances).toEqual([4096]);
      expect(frame.validity).toEqual([1]);
      expect(frame.status).toEqual({
        complete: 1,
        unresolvedCount: 0,
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0
      });
    },
    undefined,
    distanceSearch,
    true
  );
});

it.each([
  {name: 'closed box', mesh: makeCube(), grid: BOX_GRID, iterations: 1},
  {name: 'open box', mesh: makeCube(1, true), grid: OPEN_BOX_GRID, iterations: 1},
  {name: 'thin face', mesh: THIN_FACE, grid: THIN_FACE_GRID, iterations: 1},
  {
    name: 'empty geometry',
    mesh: {
      kind: 'triangle-mesh' as const,
      positions: new Float32Array(),
      triangles: new Uint32Array()
    },
    grid: DISTANCE_SEARCH_POINT_GRID,
    iterations: 0
  },
  {
    name: 'loose triangle box before the closer point',
    mesh: DISTANCE_SEARCH_LOOSE_BOX,
    grid: {...DISTANCE_SEARCH_POINT_GRID, dimensions: [1, 1, 1] as const},
    iterations: 1
  },
  {
    name: 'point degeneracy',
    mesh: makeDistanceSearchPointMesh(32),
    grid: DISTANCE_SEARCH_POINT_GRID,
    iterations: 1
  },
  {
    name: 'triangle 65 in a padded tree',
    mesh: makeLateNearestMesh(),
    grid: DISTANCE_SEARCH_POINT_GRID,
    iterations: 2
  },
  {
    name: 'segment degeneracy',
    mesh: {
      kind: 'triangle-mesh' as const,
      positions: Float32Array.of(0, 0, 0, 26, 14, 0),
      triangles: Uint32Array.of(0, 1, 0)
    },
    grid: {
      dimensions: [1, 2, 1],
      sampleLocation: 'lattice-point',
      origin: [13, 7, 0],
      spacing: [1, 1 / 16, 1]
    } satisfies GPURepresentationVolumeGrid,
    iterations: 1
  }
])('matches exhaustive words and the CPU oracle for $name', async ({mesh, grid, iterations}) => {
  const exhaustive = await withMeshField(grid, mesh, async submit => {
    const frame = await submit();
    expectMeshField(frame, getMeshFieldReference(mesh, grid), iterations);
    return frame;
  });
  await withMeshField(
    grid,
    mesh,
    async submit => {
      const indexed = await submit();
      expect(indexed.floatWords).toEqual(exhaustive.floatWords);
      expect(indexed.validity).toEqual(exhaustive.validity);
      expect(indexed.status).toEqual(exhaustive.status);
    },
    undefined,
    {}
  );
});

it('prunes a separated subtree, retains a tied subtree, and refits and clears flags on replay', async () => {
  const mesh = makeDistanceSearchPointMesh(32);
  await withMeshField(
    DISTANCE_SEARCH_POINT_GRID,
    mesh,
    async submit => {
      const frame = await submit();
      // At x=0 the right pair is visited before the far left subtree and that subtree is pruned.
      // At x=16 the two subtrees tie and the two leaves of the second subtree remain pending.
      expect(frame.unsignedDistances).toEqual(getDistanceSearchPointMagnitudes(32));
      expect(frame.distances).toEqual([0, NaN]);
      expect(frame.windingNumber).toEqual([0, 0]);
      expect(frame.validity).toEqual([1, 0]);
      expect(frame.status).toEqual({
        complete: 0,
        unresolvedCount: 1,
        iterationCount: 1,
        converged: 0,
        iterationLimitReached: 1
      });

      const moved = makeDistanceSearchPointMesh(8);
      const refit = await submit({positions: moved.positions});
      expect(refit.unsignedDistances).toEqual(getDistanceSearchPointMagnitudes(8));
      expectMeshField(refit, getMeshFieldReference(moved, DISTANCE_SEARCH_POINT_GRID), 1);

      const tied = await submit({positions: makeDistanceSearchPointMesh(0).positions});
      // Exact zero cannot justify pruning the other zero-bound subtree. A >= comparison would
      // finish x=0 within the budget and incorrectly certify its signed distance.
      expect(tied.unsignedDistances).toEqual(getDistanceSearchPointMagnitudes(0));
      expect(tied.distances).toEqual([NaN, NaN]);
      expect(tied.status).toMatchObject({
        complete: 0,
        unresolvedCount: 2,
        iterationLimitReached: 1
      });

      const invalidTriangles = moved.triangles.slice();
      invalidTriangles[0] = 99;
      const invalid = await submit({positions: moved.positions, triangles: invalidTriangles});
      expect(invalid.unsignedDistances).toEqual([NaN, NaN]);
      expect(invalid.validity).toEqual([0, 0]);
      expect(invalid.status).toMatchObject({
        complete: 0,
        unresolvedCount: 2,
        iterationLimitReached: 0
      });
      expect(await submit({triangles: moved.triangles})).toEqual(refit);
    },
    undefined,
    {maximumIterations: 5}
  );
});

it('withholds all distances at zero distance budget while publishing the original winding', async () => {
  const mesh = makeCube(1, true);
  const expected = getMeshFieldReference(mesh, OPEN_BOX_GRID);
  await withMeshField(
    OPEN_BOX_GRID,
    mesh,
    async submit => {
      const frame = await submit();
      expect(frame.unsignedDistances).toEqual([NaN, NaN, NaN]);
      expect(frame.distances).toEqual([NaN, NaN, NaN]);
      expectNumbers(frame.windingNumber, expected.windingNumber, 3e-5);
      expect(frame.validity).toEqual([0, 0, 0]);
      expect(frame.status).toEqual({
        complete: 0,
        unresolvedCount: 3,
        iterationCount: 1,
        converged: 0,
        iterationLimitReached: 1
      });
    },
    undefined,
    {maximumIterations: 0}
  );
});

it('keeps winding and indexed distances on the same triangle prefix after a short winding budget', async () => {
  const mesh = makeLateNearestMesh();
  const grid = {...DISTANCE_SEARCH_POINT_GRID, dimensions: [1, 1, 1] as const};
  await withMeshField(
    grid,
    mesh,
    async submit => {
      const frame = await submit();
      expectMeshField(frame, getMeshFieldReference(mesh, grid, {maximumTriangles: 64}), 1, 0);
      expect(frame.unsignedDistances).toEqual([4]);
    },
    1,
    {}
  );
});
