// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUSplatMeasurement,
  getGPUSplatMeasurementParameterValues,
  type GPUSplatMeasurementOutput,
  type GPUSplatMeasurementQueries
} from '../../../src/splat-analysis/measurement/index';
import {addSplatMeasurementDistanceNodes} from '../../../src/splat-analysis/measurement/splat-measurement-distance-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  getGaussianFixture,
  GRID,
  ISOVALUE,
  PRIMARY_OPACITIES,
  referenceArea,
  referenceComparison,
  referenceCornerTriangleDistance,
  referencePlaneDistance,
  referencePointDistance,
  referenceRectangle,
  referenceSegmentDistance,
  referenceSignedField,
  SECONDARY_OPACITIES,
  type Point3
} from './splat-measurement-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
const TOLERANCE = 3e-5;
const GUARD = 214;

function uploadPositions(fixture: Fixture, points: readonly Point3[]) {
  return fixture.view('float32x3', new Float32Array(points.flat()), 8).view;
}

function uploadScene(
  fixture: Fixture,
  axis: 0 | 1,
  opacities: readonly number[],
  overrideScales?: Point3
) {
  const {center, scales} = getGaussianFixture(axis);
  return uploadGaussians(
    fixture,
    opacities.map(() => center),
    opacities.map(() => overrideScales ?? scales),
    opacities
  );
}

function uploadGaussians(
  fixture: Fixture,
  centers: readonly Point3[],
  scales: readonly Point3[],
  opacities: readonly number[]
) {
  const rotations = fixture.view(
    'float32',
    new Float32Array(opacities.flatMap(() => [1, 0, 0, 0])),
    16
  );
  const weights = fixture.view('float32', new Float32Array(opacities));
  return {
    weights,
    scene: {
      positions: uploadPositions(fixture, centers),
      scales: uploadPositions(fixture, scales),
      rotations: fixture.graph.createDataView(rotations.view.buffer, {
        format: 'float32x4',
        length: opacities.length,
        byteOffset: 16
      }),
      opacities: weights.view
    }
  };
}

function makeDistanceOutput(fixture: Fixture, length: number) {
  const distance = fixture.view('float32', new Float32Array(length + 1).fill(GUARD), 16);
  const validity = fixture.view('uint32', new Uint32Array(length + 1).fill(GUARD), 8);
  return {
    output: {
      distance: fixture.graph.createDataView(distance.view.buffer, {
        format: 'float32',
        length,
        byteOffset: 16
      }),
      validity: fixture.graph.createDataView(validity.view.buffer, {
        format: 'uint32',
        length,
        byteOffset: 8
      })
    },
    readDistances: () => readFloats(distance.buffer, 16),
    async expectDistances(expected: readonly number[], tolerance = TOLERANCE) {
      const actual = await readFloats(distance.buffer, 16);
      const flags = await readIntegers(validity.buffer, 8);
      expect(actual.at(-1)).toBe(GUARD);
      expect(flags).toEqual([...expected.map(value => Number(Number.isFinite(value))), GUARD]);
      expected.forEach((value, index) => {
        if (!Number.isFinite(value)) expect(actual[index]).toBeNaN();
        else
          expect(Math.abs(actual[index] - value), `distance row ${index}`).toBeLessThan(tolerance);
      });
    }
  };
}

function makeStatus(fixture: Fixture) {
  const word = () => fixture.view('uint32', new Uint32Array([GUARD]));
  const invalidCount = word();
  const candidateOverflow = word();
  const unresolvedCount = word();
  const approximation = word();
  const complete = word();
  const invalidParameters = word();
  const status: GPUSplatMeasurementOutput['status'] = {
    invalidCount: invalidCount.view,
    candidateOverflow: candidateOverflow.view,
    unresolvedCount: unresolvedCount.view,
    approximation: approximation.view,
    complete: complete.view,
    invalidParameters: invalidParameters.view
  };
  return {
    status,
    async expectStatus(
      invalid: number,
      overflow: number,
      unresolved: number,
      finished: number,
      invalidFrame = 0
    ) {
      const read = await Promise.all(
        [
          invalidCount,
          candidateOverflow,
          unresolvedCount,
          approximation,
          complete,
          invalidParameters
        ].map(entry => readIntegers(entry.buffer))
      );
      expect(read.flat()).toEqual([invalid, overflow, unresolved, 1, finished, invalidFrame]);
    }
  };
}

it('measures one shared surface from overlapping splats, including x-fastest signed voxel distances', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const primary = uploadScene(fixture, 0, PRIMARY_OPACITIES);
    const secondary = uploadScene(fixture, 0, SECONDARY_OPACITIES);
    const crossing = uploadScene(fixture, 1, PRIMARY_OPACITIES);
    const oracle = referenceRectangle(0, PRIMARY_OPACITIES)!;
    const secondOracle = referenceRectangle(0, SECONDARY_OPACITIES)!;
    const crossingOracle = referenceRectangle(1, PRIMARY_OPACITIES)!;
    const points: Point3[] = [
      [10, -2, 13],
      [8, -4, 15],
      [NaN, 0, 0]
    ];
    const queryResult = makeDistanceOutput(fixture, points.length);
    const comparison = makeDistanceOutput(fixture, 1);
    const perpendicular = makeDistanceOutput(fixture, 1);
    const signed = makeDistanceOutput(fixture, 8);
    const area = fixture.view('float32', new Float32Array([GUARD]));
    const diagnostics = makeStatus(fixture);
    const perpendicularStatus = makeStatus(fixture);
    const parameters = fixture.view(
      'float32',
      getGPUSplatMeasurementParameterValues({isovalue: ISOVALUE}, GRID),
      12
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        scene: primary.scene,
        comparisonScene: secondary.scene,
        queries: {kind: 'point', positions: uploadPositions(fixture, points)},
        grid: GRID,
        parameters: parameters.view,
        output: {
          surfaceArea: area.view,
          queries: queryResult.output,
          comparison: comparison.output,
          signedDistanceField: signed.output,
          status: diagnostics.status
        }
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        id: 'perpendicular',
        scene: primary.scene,
        comparisonScene: crossing.scene,
        grid: GRID,
        parameters: parameters.view,
        output: {comparison: perpendicular.output, status: perpendicularStatus.status}
      })
    );
    async function expectNonempty() {
      expect((await readFloats(area.buffer))[0]).toBeCloseTo(referenceArea(oracle), 5);
      await queryResult.expectDistances([
        referencePointDistance(points[0], oracle),
        referencePointDistance(points[1], oracle),
        NaN
      ]);
      await comparison.expectDistances([referenceComparison(oracle, secondOracle)]);
      await perpendicular.expectDistances([referenceComparison(oracle, crossingOracle)]);
      await signed.expectDistances(referenceSignedField(oracle));
      await diagnostics.expectStatus(1, 0, 0, 1);
      await perpendicularStatus.expectStatus(0, 0, 0, 1);
    }
    async function expectEmpty() {
      expect((await readFloats(area.buffer))[0]).toBe(0);
      await queryResult.expectDistances([NaN, NaN, NaN]);
      await comparison.expectDistances([NaN]);
      await perpendicular.expectDistances([NaN]);
      await signed.expectDistances(new Array<number>(8).fill(NaN));
    }

    await fixture.run();
    await expectNonempty();

    // Every distance and validity destination must replace its live result on an invalid frame.
    parameters.buffer.write(new Float32Array([7, -4, 11, 2, 3, 0]), 12);
    await fixture.run();
    await expectEmpty();
    await diagnostics.expectStatus(1, 0, 0, 0, 1);
    await perpendicularStatus.expectStatus(0, 0, 0, 0, 1);

    parameters.buffer.write(getGPUSplatMeasurementParameterValues({isovalue: ISOVALUE}, GRID), 12);
    await fixture.run();
    await expectNonempty();

    primary.weights.buffer.write(new Float32Array([NaN, PRIMARY_OPACITIES[1]]));
    await fixture.run();
    expect((await readFloats(area.buffer))[0]).toBe(0);
    await queryResult.expectDistances([NaN, NaN, NaN]);
    await diagnostics.expectStatus(2, 0, 0, 1);
    primary.weights.buffer.write(new Float32Array(PRIMARY_OPACITIES));

    // Rewrite the bound parameter view on the same compiled graph. A live level above the
    // density removes all triangles and must clear prior results and certificates correctly.
    parameters.buffer.write(new Float32Array([7, -4, 11, 2, 3, 1.5]), 12);
    await fixture.run();
    await expectEmpty();
    await diagnostics.expectStatus(1, 0, 0, 1);
    await perpendicularStatus.expectStatus(0, 0, 0, 1);
  } finally {
    fixture.destroy();
  }
});

it('uses finite segments and normalized infinite planes, and reports budget and mesh loss separately', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const primary = uploadScene(fixture, 0, PRIMARY_OPACITIES);
    const oracle = referenceRectangle(0, PRIMARY_OPACITIES)!;
    const starts: Point3[] = [
      [8, -2.7, 12.2],
      [10, -5, 11],
      [10, -6, 11],
      [10, -2, 13],
      [8, -4, 12.5]
    ];
    const ends: Point3[] = [
      [10, -2.7, 12.2],
      [10, 0, 11],
      [11, -5, 11],
      [10, -2, 13],
      [10, -4, 12.5]
    ];
    const origins: Point3[] = [
      [11, 0, 0],
      [0, -2, 0],
      [11, -2, 13],
      [0, 0, 0]
    ];
    const normals: Point3[] = [
      [5, 0, 0],
      [0, -7, 0],
      [5, 5, 0],
      [0, 0, 0]
    ];
    const segments: GPUSplatMeasurementQueries = {
      kind: 'segment',
      starts: uploadPositions(fixture, starts),
      ends: uploadPositions(fixture, ends)
    };
    const segmentResult = makeDistanceOutput(fixture, starts.length);
    const planeResult = makeDistanceOutput(fixture, origins.length);
    const exhausted = makeDistanceOutput(fixture, starts.length);
    const segmentStatus = makeStatus(fixture);
    const planeStatus = makeStatus(fixture);
    const exhaustedStatus = makeStatus(fixture);
    const truncatedStatus = makeStatus(fixture);
    const truncatedArea = fixture.view('float32', new Float32Array([GUARD]));

    const common = {scene: primary.scene, grid: GRID, isovalue: ISOVALUE};
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'segment',
        queries: segments,
        output: {queries: segmentResult.output, status: segmentStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'plane',
        queries: {
          kind: 'plane',
          origins: uploadPositions(fixture, origins),
          normals: uploadPositions(fixture, normals)
        },
        output: {queries: planeResult.output, status: planeStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'budget',
        queries: segments,
        maximumVisitedNodes: 1,
        output: {queries: exhausted.output, status: exhaustedStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'triangle-cap',
        maximumTriangles: 1,
        output: {surfaceArea: truncatedArea.view, status: truncatedStatus.status}
      })
    );
    await fixture.run();

    await segmentResult.expectDistances(
      starts.map((start, index) => referenceSegmentDistance(start, ends[index], oracle))
    );
    await planeResult.expectDistances(
      origins.map((origin, index) => referencePlaneDistance(origin, normals[index], oracle))
    );
    await exhausted.expectDistances(starts.map(() => NaN));
    expect((await readFloats(truncatedArea.buffer))[0]).toBeCloseTo(referenceArea(oracle) / 2, 5);
    await segmentStatus.expectStatus(0, 0, 0, 1);
    await planeStatus.expectStatus(1, 0, 0, 1);
    await exhaustedStatus.expectStatus(0, 0, starts.length, 0);
    await truncatedStatus.expectStatus(0, 1, 0, 0);
  } finally {
    fixture.destroy();
  }
});

it('propagates voxel reach loss when clipping a Gaussian footprint creates a false crossing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, 0, PRIMARY_OPACITIES, [8, 2, 2]);
    const grid = {...GRID, dimensions: [4, 2, 2]} as const;
    const full = fixture.view('float32', new Float32Array([GUARD]));
    const limited = fixture.view('float32', new Float32Array([GUARD]));
    const fullStatus = makeStatus(fixture);
    const limitedStatus = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatMeasurement({
        id: 'full-reach',
        scene,
        grid,
        isovalue: ISOVALUE,
        output: {surfaceArea: full.view, status: fullStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        id: 'limited-reach',
        scene,
        grid,
        isovalue: ISOVALUE,
        maximumReachCells: 1,
        output: {surfaceArea: limited.view, status: limitedStatus.status}
      })
    );
    await fixture.run();

    // Even the farthest centres have density 0.9 exp(-0.5 ((6/8)^2 + 0.5)), above the level.
    // Reach one fills x = 0,1 only, leaving a planar crossing between x = 1 and x = 2.
    expect((await readFloats(full.buffer))[0]).toBe(0);
    expect((await readFloats(limited.buffer))[0]).toBeCloseTo(GRID.cellSize ** 2, 5);
    await fullStatus.expectStatus(0, 0, 0, 1);
    await limitedStatus.expectStatus(0, 1, 2, 0);
  } finally {
    fixture.destroy();
  }
});

it('preserves a remote plane offset and withholds an ambiguous long segment distance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const spacing = 2 ** -14;
    const grid = {origin: [0, 2 * spacing, 0], cellSize: spacing, dimensions: [2, 2, 2]} as const;
    const {scene} = uploadGaussians(
      fixture,
      [[spacing / 2, 3 * spacing, spacing]],
      [[spacing / 2, spacing, spacing]],
      [0.9]
    );
    const plane = makeDistanceOutput(fixture, 2);
    const segment = makeDistanceOutput(fixture, 1);
    const planeStatus = makeStatus(fixture);
    const segmentStatus = makeStatus(fixture);
    const common = {scene, grid, isovalue: ISOVALUE};
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'remote-plane',
        queries: {
          kind: 'plane',
          origins: uploadPositions(fixture, [
            [8192, 8192, 0],
            [0, 0, 0]
          ]),
          normals: uploadPositions(fixture, [
            [1, -1, 0],
            [1, -1, 0]
          ])
        },
        output: {queries: plane.output, status: planeStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'long-segment',
        queries: {
          kind: 'segment',
          starts: uploadPositions(fixture, [[-8192, -8192, -8192]]),
          ends: uploadPositions(fixture, [[8192, 8192, 8192]])
        },
        output: {queries: segment.output, status: segmentStatus.status}
      })
    );

    const firstDensity = Math.fround(0.9) * Math.exp(-0.25);
    const lastDensity = Math.fround(0.9) * Math.exp(-2.25);
    const crossing = spacing * (0.5 + (firstDensity - ISOVALUE) / (firstDensity - lastDensity));
    const planeDistance = (2.5 * spacing - crossing) / Math.SQRT2;
    expect(planeDistance).toBeGreaterThan(spacing / Math.SQRT2);
    await fixture.run();
    await plane.expectDistances([planeDistance, planeDistance], 1e-9);
    await planeStatus.expectStatus(0, 0, 0, 1);
    // The line lies on x = y, so its distance has the same positive lower bound.
    await segment.expectDistances([NaN]);
    await segmentStatus.expectStatus(0, 0, 1, 0);
  } finally {
    fixture.destroy();
  }
});

it('publishes a proven intersection when another triangle walk reaches its visit budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const intersecting: Point3[] = [
      [0, 0, 0],
      [2, 0, 0],
      [0, 2, 0]
    ];
    const disjoint: Point3[] = [
      [0, 0, 1],
      [2, 0, 1],
      [0, 2, 1]
    ];
    const otherHalf: Point3[] = [
      [2, 2, 0],
      [0, 2, 0],
      [2, 0, 0]
    ];
    const minimum: Point3 = [0, 0, 0];
    const maximum: Point3 = [2, 2, 0];
    const children = fixture.view(
      'uint32',
      new Uint32Array([1, 2, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff])
    );
    const diagnostics = fixture.view('uint32', new Uint32Array(4));
    const results = makeDistanceOutput(fixture, 1);
    const nodes: GPUCommandNode[] = [];
    // The two leaves have identical bounds. With a two-visit budget a row gets root and
    // the first leaf. The intersecting row proves zero, while the row in z = 1 needs leaf 2.
    addSplatMeasurementDistanceNodes(
      fixture.graph,
      nodes,
      'mixed-comparison',
      {
        positions: uploadPositions(fixture, [...intersecting, ...otherHalf]),
        leafCapacity: 2,
        nodeMinima: uploadPositions(fixture, [minimum, minimum, minimum]),
        nodeMaxima: uploadPositions(fixture, [maximum, maximum, maximum]),
        nodeChildren: fixture.graph.createDataView(children.view.buffer, {
          format: 'uint32x2',
          length: 3
        }),
        leafIds: fixture.view('uint32', new Uint32Array([0, 1])).view
      },
      2,
      diagnostics.view,
      {
        kind: 'comparison',
        length: 2,
        output: results.output,
        mesh: {
          positions: uploadPositions(fixture, [...intersecting, ...disjoint]),
          count: fixture.view('uint32', new Uint32Array([2])).view,
          density: fixture.view('float32', new Float32Array(1)).view
        }
      }
    );
    for (const node of nodes) fixture.graph.add(node);
    await fixture.run();
    await results.expectDistances([0]);
    expect(await readIntegers(diagnostics.buffer)).toEqual([0, 0, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('measures oblique triangles whose boxes would give false contacts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const firstCorner: Point3 = [0.5, 0.5, 0.5];
    const lastCorner: Point3 = [1.5, 1.5, 1.5];
    const scales: Point3 = [0.25, 0.25, 0.25];
    const {scene} = uploadGaussians(fixture, [firstCorner], [scales], [1]);
    const {scene: comparisonScene} = uploadGaussians(fixture, [lastCorner], [scales], [1]);
    const point: Point3 = [1, 1, 1];
    const pointPositions = uploadPositions(fixture, [point]);
    const pointResult = makeDistanceOutput(fixture, 1);
    const segmentResult = makeDistanceOutput(fixture, 1);
    const planeResult = makeDistanceOutput(fixture, 1);
    const scalars = fixture.view('float32', new Float32Array(3).fill(GUARD));
    const area = fixture.graph.createDataView(scalars.view.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 0
    });
    const comparison = fixture.graph.createDataView(scalars.view.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 4
    });
    const comparisonValidity = fixture.view('uint32', new Uint32Array([GUARD]));
    const status = makeStatus(fixture);
    const planeStatus = makeStatus(fixture);
    const segmentStatus = makeStatus(fixture);
    const isovalue = 0.125;
    const common = {scene, grid, isovalue};
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        comparisonScene,
        queries: {kind: 'point', positions: pointPositions},
        output: {
          surfaceArea: area,
          queries: pointResult.output,
          comparison: {distance: comparison, validity: comparisonValidity.view},
          status: status.status
        }
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'oblique-segment',
        queries: {
          kind: 'segment',
          starts: pointPositions,
          ends: uploadPositions(fixture, [[1.125, 1.125, 1.125]])
        },
        output: {queries: segmentResult.output, status: segmentStatus.status}
      })
    );
    fixture.graph.add(
      new GPUSplatMeasurement({
        ...common,
        id: 'oblique-plane',
        queries: {
          kind: 'plane',
          origins: pointPositions,
          normals: uploadPositions(fixture, [[1, 1, 1]])
        },
        output: {queries: planeResult.output, status: planeStatus.status}
      })
    );

    await fixture.run();
    const intercept = 1 - isovalue;
    const pointDistance = referenceCornerTriangleDistance(point, firstCorner, 1, intercept);
    expect(pointDistance).toBeCloseTo((1.5 - intercept) / Math.sqrt(3), 12);
    // The boxes are [0.5, 1.375]^3 and [0.625, 1.5]^3. The triangles lie in parallel
    // planes with overlapping orthogonal projections and strictly positive separation.
    await pointResult.expectDistances([pointDistance]);
    await segmentResult.expectDistances([pointDistance]);
    await planeResult.expectDistances([pointDistance]);
    const [measuredArea, measuredSeparation, untouched] = await readFloats(scalars.buffer);
    expect(measuredSeparation).toBeCloseTo((3 - 2 * intercept) / Math.sqrt(3), 5);
    expect(measuredArea).toBeCloseTo((Math.sqrt(3) * intercept ** 2) / 2, 5);
    expect(untouched).toBe(GUARD);
    expect(await readIntegers(comparisonValidity.buffer)).toEqual([1]);
    await status.expectStatus(0, 0, 0, 1);
    await planeStatus.expectStatus(0, 0, 0, 1);
    await segmentStatus.expectStatus(0, 0, 0, 1);
  } finally {
    fixture.destroy();
  }
});

it('maps an oblique signed field in x-fastest order across unequal axes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const corner: Point3 = [0.5, 0.5, 0.5];
    const {scene} = uploadGaussians(fixture, [corner], [[0.25, 0.5, 0.625]], [1]);
    const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 3, 4]} as const;
    const field = makeDistanceOutput(fixture, 24);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatMeasurement({
        scene,
        grid,
        isovalue: ISOVALUE,
        output: {signedDistanceField: field.output, status: status.status}
      })
    );
    // Only the first sample is above the level. The three adjacent values are unequal:
    // x lies outside support, y has normalized displacement 2, and z has displacement 1.6.
    const intercepts: Point3 = [
      1 - ISOVALUE,
      (1 - ISOVALUE) / (1 - Math.exp(-2)),
      (1 - ISOVALUE) / (1 - Math.exp(-0.5 * 1.6 ** 2))
    ];
    const expected: number[] = [];
    for (const layer of [0, 1, 2, 3]) {
      for (const row of [0, 1, 2]) {
        for (const column of [0, 1]) {
          const distance = referenceCornerTriangleDistance(
            [column + 0.5, row + 0.5, layer + 0.5],
            corner,
            1,
            intercepts
          );
          expected.push(expected.length === 0 ? -distance : distance);
        }
      }
    }
    // Axis geometry distinguishes y/z coordinate swaps, and unequal strides expose index swaps.
    expect(expected[2]).toBeGreaterThan(expected[6]);
    expect(expected[4]).toBeGreaterThan(expected[6]);
    await fixture.run();
    await field.expectDistances(expected);
    await status.expectStatus(0, 0, 0, 1);
  } finally {
    fixture.destroy();
  }
});

it('matches mesh affine evaluation at a voxel exactly equal to the isovalue', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const spacing = 1 + 2 ** -23;
    const grid = {origin: [-1.5, 0, 0], cellSize: spacing, dimensions: [2, 2, 2]} as const;
    const {scene} = uploadGaussians(
      fixture,
      [[3 * 2 ** -24, spacing / 2, spacing / 2]],
      [[spacing / 4, spacing / 4, spacing / 4]],
      [0.5]
    );
    const field = makeDistanceOutput(fixture, 8);
    const status = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatMeasurement({
        scene,
        grid,
        isovalue: 0.5,
        output: {signedDistanceField: field.output, status: status.status}
      })
    );
    await fixture.run();
    const expected = [1, 0, Math.SQRT2, 1, Math.SQRT2, 1, Math.sqrt(3), Math.SQRT2].map(
      distance => distance * spacing
    );
    await field.expectDistances(expected);
    // The exact voxel at (1, 0, 0) is the degenerate isosurface. A separately rounded
    // product would move its field query by 2^-24, below the ordinary test tolerance.
    expect((await field.readDistances())[1]).toBe(0);
    await status.expectStatus(0, 0, 0, 1);
  } finally {
    fixture.destroy();
  }
});

it('rejects live levels below fixed-point resolution and keeps localization loss distinct', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const unitGrid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 2, 2]} as const;
    const {scene, weights} = uploadGaussians(
      fixture,
      [[0.5, 0.5, 0.5]],
      [[0.25, 0.25, 0.25]],
      [2 ** -92]
    );
    const settings = fixture.view(
      'float32',
      getGPUSplatMeasurementParameterValues({isovalue: 2 ** -93}, unitGrid)
    );
    const area = fixture.view('float32', new Float32Array([GUARD]));
    const unlocalizableArea = fixture.view('float32', new Float32Array([GUARD]));
    const status = makeStatus(fixture);
    const unlocalizableStatus = makeStatus(fixture);
    fixture.graph.add(
      new GPUSplatMeasurement({
        scene,
        grid: unitGrid,
        parameters: settings.view,
        output: {surfaceArea: area.view, status: status.status}
      })
    );
    const distant = uploadGaussians(fixture, [[2 ** 120, 0, 0]], [[1, 1, 1]], [1]);
    fixture.graph.add(
      new GPUSplatMeasurement({
        id: 'localization-loss',
        scene: distant.scene,
        grid: {...unitGrid, cellSize: 2 ** -20},
        output: {surfaceArea: unlocalizableArea.view, status: unlocalizableStatus.status}
      })
    );
    await fixture.run();
    expect((await readFloats(area.buffer))[0]).toBeCloseTo(Math.sqrt(3) / 8, 6);
    await status.expectStatus(0, 0, 0, 1);
    expect((await readFloats(unlocalizableArea.buffer))[0]).toBe(0);
    await unlocalizableStatus.expectStatus(0, 0, 1, 0);

    weights.buffer.write(new Float32Array([2 ** -100]));
    settings.buffer.write(new Float32Array([0, 0, 0, 1, 3, 2 ** -101]));
    await fixture.run();
    expect((await readFloats(area.buffer))[0]).toBe(0);
    await status.expectStatus(0, 0, 0, 0, 1);
  } finally {
    fixture.destroy();
  }
});
