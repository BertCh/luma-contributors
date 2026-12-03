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
} from '../../../src/gpu-spatial-analysis/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  combineCubes,
  makeBudgetMesh,
  makeCube
} from '../../gpu-spatial-analysis/winding-number/winding-number-oracle';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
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
  FLIPPED_BOX_GRID,
  OPEN_BOX_GRID,
  SPHERE_GRID,
  THIN_FACE,
  THIN_FACE_GRID,
  UNIT_SPHERE_MINIMUM_FACET_RADIUS,
  X_PLANE_FACE,
  getBoxDistance,
  getMeshFieldReference,
  makeFlippedBox,
  makeLateNearestMesh,
  makeSphereMesh,
  type ReferenceMesh
} from './mesh-signed-distance-field-oracle';

type Frame = {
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

type Inputs = {parameters: Float32Array; positions: Float32Array; triangles: Uint32Array};
const SENTINEL = 123;

async function withMeshField(
  grid: GPURepresentationVolumeGrid,
  mesh: ReferenceMesh,
  check: (submit: (updates?: Partial<Inputs>) => Promise<Frame>) => Promise<void>,
  maximumIterations?: number
): Promise<void> {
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
    const packed = values instanceof Float32Array
      ? new Float32Array(values.length + wordsPerRow).fill(NaN)
      : new Uint32Array(values.length + wordsPerRow).fill(0xffffffff);
    packed.set(values, wordsPerRow);
    const buffer = createInputBuffer(device, packed);
    buffers.push(buffer);
    const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
    const byteOffset = wordsPerRow * 4;
    return {
      buffer,
      byteOffset,
      view: graph.createDataView(handle, {format, byteOffset, length: values.length / wordsPerRow})
    };
  };
  const output = <Format extends 'float32' | 'uint32'>(id: string, format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length + 2);
    buffers.push(buffer);
    buffer.write(format === 'float32'
      ? new Float32Array(length + 2).fill(SENTINEL)
      : new Uint32Array(length + 2).fill(SENTINEL));
    const handle = graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
    return {
      view: graph.createDataView(handle, {format, length, byteOffset: 4}),
      read: async () => {
        const rows = await (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
        expect([rows[0], rows[length + 1]], id).toEqual([SENTINEL, SENTINEL]);
        return rows.slice(1, length + 1);
      }
    };
  };
  try {
    const parameters = input('parameters', 'float32', getGPUMeshSignedDistanceFieldParameterValues(grid), 1);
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

    graph.add(new GPUMeshSignedDistanceField({
      grid: {...grid, parameters: parameters.view},
      positions: positions.view,
      triangles: triangles.view,
      maximumIterations,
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
    }));
    const compiledGraph = graph.compile();
    compiled = compiledGraph;

    await check(async (updates = {}) => {
      if (updates.parameters) parameters.buffer.write(updates.parameters, parameters.byteOffset);
      if (updates.positions) positions.buffer.write(updates.positions, positions.byteOffset);
      if (updates.triangles) triangles.buffer.write(updates.triangles, triangles.byteOffset);
      submitGraph(device, compiledGraph);
      const [
        distancesRows, unsignedRows, windingRows, validityRows,
        completeRows, unresolvedRows, iterationRows, convergedRows, exhaustedRows
      ] = await Promise.all([
        distances.read(), unsignedDistances.read(), winding.read(), validity.read(),
        complete.read(), unresolved.read(), iterations.read(), converged.read(), exhausted.read()
      ]);
      return {
        distances: distancesRows,
        unsignedDistances: unsignedRows,
        windingNumber: windingRows,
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
  actual: Frame,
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
    if (Number.isFinite(distance)) expect(Math.sign(actual.distances[index])).toBe(Math.sign(distance));
  }
}

it('samples the metric box on unequal axes and keeps a zero on the boundary', async () => {
  const mesh = makeCube();
  const expected = getMeshFieldReference(mesh, BOX_GRID);
  await withMeshField(BOX_GRID, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, expected, 1);
    expectNumbers(field.distances, expected.points.map(point => getBoxDistance(point)), 3e-6);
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
    const parameters = getGPUMeshSignedDistanceFieldParameterValues({...OPEN_BOX_GRID, windingTolerance});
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
        complete: 0, unresolvedCount: 36, iterationCount: 1, converged: 1, iterationLimitReached: 0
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
    await withMeshField(grid, mesh, async submit => {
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
    }, maximumIterations);
  }
});

it('includes triangle 65 only when the distance traversal has a second tile', async () => {
  const mesh = makeLateNearestMesh();
  const grid = {...FLIPPED_BOX_GRID, dimensions: [1, 1, 1] as const};
  await withMeshField(grid, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(mesh, grid, {maximumTriangles: 64}), 1, 0);
    expect(field.unsignedDistances).toEqual([4]);
  }, 1);
  await withMeshField(grid, mesh, async submit => {
    const field = await submit();
    expectMeshField(field, getMeshFieldReference(mesh, grid), 2);
    expect(field.unsignedDistances).toEqual([1]);
  }, 2);
});

it('publishes complete no-data for an empty mesh and retains tiny degenerate-segment distances', async () => {
  const grid = {
    ...FLIPPED_BOX_GRID,
    dimensions: [1, 2, 1] as const,
    origin: [0.25, 0, 0] as const,
    spacing: [1, 2 ** -70, 1] as const
  };
  const empty: ReferenceMesh = {
    kind: 'triangle-mesh', positions: new Float32Array(), triangles: new Uint32Array()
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
  const offSegmentDistance = (13 / 16) / Math.hypot(13, 7);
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

it('lowers the operation form and preserves a nested cavity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const mesh = combineCubes(true);
  const operation = new GPUMeshSignedDistanceFieldOperation({
    grid: {...CAVITY_GRID, parameters: 'grid-values'},
    positions: 'positions',
    triangles: 'triangles',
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
  try {
    const result = await runOperationGraph(device, {
      inputs: {
        'grid-values': {
          format: 'float32', values: getGPUMeshSignedDistanceFieldParameterValues(CAVITY_GRID)
        },
        positions: {format: 'float32x3', values: mesh.positions},
        triangles: {format: 'uint32x3', values: mesh.triangles}
      },
      operations: [operation],
      outputs: [
        'signed', 'unsigned', 'winding', 'validity',
        'complete', 'unresolved', 'iterations', 'converged', 'exhausted'
      ]
    });
    const expected = getMeshFieldReference(mesh, CAVITY_GRID);
    expectMeshField({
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
    }, expected, 1);
    expectNumbers(
      Array.from(result['signed']),
      expected.points.map(point => Math.max(getBoxDistance(point), -getBoxDistance(point, 0.5))),
      3e-6
    );
  } finally {
    operation.destroy();
  }
});
