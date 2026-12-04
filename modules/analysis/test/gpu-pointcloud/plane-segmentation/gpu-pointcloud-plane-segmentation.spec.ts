// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUPointCloudFeatures} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-features';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD,
  GPUPointCloudPlaneSegmentation,
  GPUPointCloudPlaneSegmentationOperation,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS as PLANE_STATUS,
  getGPUPointCloudPlaneSegmentationParameterValues
} from '../../../src/pointcloud-analysis/plane-segmentation/index';
import {
  GPU_POINT_CLOUD_RULE_CLASS,
  GPUPointCloudRuleClassification,
  getGPUPointCloudRuleClassificationParameterValues
} from '../../../src/pointcloud-analysis/rule-classification/index';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ANALYTIC_ROOF_DISTANCE_THRESHOLD,
  ANALYTIC_ROOF_INLIERS,
  ANALYTIC_ROOF_PLANE,
  ANALYTIC_ROOF_POINTS,
  COLLINEAR_POINTS,
  FAR_ORIGIN_TRIANGLE,
  HORIZONTAL_ROOF_POINTS,
  NOISY_ROOF_DISTANCE_THRESHOLD,
  NOISY_ROOF_POINTS,
  OPEN3D_NOISY_ROOF_POINTS,
  TETRAHEDRON_ERROR_RANKING_SEED,
  TETRAHEDRON_POINTS,
  ZERO_ANGLE_FIXTURES,
  ZERO_ANGLE_SEED
} from './plane-segmentation-fixtures';
import {OPEN3D_ROOF_CAPTURE} from './open3d-roof-capture';
import {
  drawReferenceTriangle,
  fitExhaustivePlane,
  fitReferenceTriangle,
  getAbsolutePlaneResidual,
  type Plane,
  type Point
} from './plane-segmentation-reference';

// Deliberately put the inputs and several outputs at a nonzero word offset.
const VIEW_OFFSET = 4;
const UNWRITTEN_ROW = 0xffffffff;
const STATUS_SENTINEL = 0x9a9a9a9a;

function makePlanePorts(
  fixture: ReturnType<typeof makeSpatialFixture>,
  points: readonly Point[],
  sourceRowCapacity: number
) {
  const positions = fixture.view('float32x3', new Float32Array(points.flat()), VIEW_OFFSET);
  const sourceRows = fixture.view(
    'uint32',
    new Uint32Array(Math.max(1, sourceRowCapacity)).fill(UNWRITTEN_ROW),
    sourceRowCapacity === 0 ? 0 : VIEW_OFFSET
  );
  const sourceRowsView =
    sourceRowCapacity === 0
      ? fixture.graph.createDataView(sourceRows.view.buffer, {
          format: 'uint32',
          length: 0,
          byteOffset: VIEW_OFFSET
        })
      : sourceRows.view;
  const coefficientWords = fixture.view('float32', new Float32Array(4), VIEW_OFFSET);
  const coefficients = fixture.graph.createDataView(coefficientWords.view.buffer, {
    format: 'float32x4',
    length: 1,
    byteOffset: VIEW_OFFSET
  });
  const anchor = fixture.view('float32x3', new Float32Array(3), VIEW_OFFSET);
  const rootMeanSquareError = fixture.view('float32', new Float32Array(1), VIEW_OFFSET);
  const makeStatusWord = () => fixture.view('uint32', new Uint32Array([STATUS_SENTINEL]));
  const validity = makeStatusWord();
  const count = makeStatusWord();
  const requiredCount = makeStatusWord();
  const overflow = makeStatusWord();
  const iterationCount = makeStatusWord();
  const converged = makeStatusWord();
  const iterationLimitReached = makeStatusWord();
  const approximation = makeStatusWord();
  const code = makeStatusWord();
  const status = {
    count,
    requiredCount,
    overflow,
    iterationCount,
    converged,
    iterationLimitReached,
    approximation,
    code
  };
  return {
    positions,
    output: {
      sourceRows: sourceRowsView,
      coefficients,
      anchor: anchor.view,
      rootMeanSquareError: rootMeanSquareError.view,
      validity: validity.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        iterationCount: iterationCount.view,
        converged: converged.view,
        iterationLimitReached: iterationLimitReached.view,
        approximation: approximation.view,
        code: code.view
      }
    },
    prefillStatus() {
      for (const {buffer} of [validity, ...Object.values(status)]) {
        buffer.write(new Uint32Array([STATUS_SENTINEL]));
      }
    },
    async read() {
      const [rows, actualCoefficients, actualAnchor, errors, validities, fields] =
        await Promise.all([
          readIntegers(sourceRows.buffer, VIEW_OFFSET),
          readFloats(coefficientWords.buffer, VIEW_OFFSET),
          readFloats(anchor.buffer, VIEW_OFFSET),
          readFloats(rootMeanSquareError.buffer, VIEW_OFFSET),
          readIntegers(validity.buffer),
          Promise.all(
            Object.entries(status).map(
              async ([name, {buffer}]) => [name, (await readIntegers(buffer))[0]] as const
            )
          )
        ]);
      const [normalX, normalY, normalZ, offset] = actualCoefficients;
      const plane: Plane = [normalX, normalY, normalZ, offset];
      return {
        rows: rows.slice(0, sourceRowCapacity),
        coefficients: plane,
        anchor: actualAnchor,
        rootMeanSquareError: errors[0],
        validity: validities[0],
        status: Object.fromEntries(fields)
      };
    }
  };
}

function expectPlane(actual: Plane, expected: Plane) {
  actual.forEach((value, component) => expect(value).toBeCloseTo(expected[component], 5));
}

it('matches the analytic roof rows and exhaustive binary64 point-to-plane residuals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const distanceThreshold = ANALYTIC_ROOF_DISTANCE_THRESHOLD;
  const maximumIterations = 128;
  const reference = fitExhaustivePlane(ANALYTIC_ROOF_POINTS, {distanceThreshold})!;
  try {
    const all = makePlanePorts(fixture, ANALYTIC_ROOF_POINTS, 12);
    const limited = makePlanePorts(fixture, ANALYTIC_ROOF_POINTS, 5);
    for (const [id, ports] of [
      ['roof', all],
      ['roof-limited', limited]
    ] as const) {
      fixture.graph.add(
        new GPUPointCloudPlaneSegmentation({
          id,
          positions: ports.positions.view,
          distanceThreshold,
          maximumIterations,
          output: ports.output
        })
      );
    }
    await fixture.run();
    const full = await all.read();
    const truncated = await limited.read();
    expect(full.rows.slice(0, full.status['count'])).toEqual(ANALYTIC_ROOF_INLIERS);
    expect(full.rows.slice(full.status['count'])).toEqual(Array(3).fill(UNWRITTEN_ROW));
    expect(full.validity).toBe(1);
    expect(full.status).toEqual({
      count: 9,
      requiredCount: 9,
      overflow: 0,
      iterationCount: maximumIterations,
      converged: 0,
      iterationLimitReached: 1,
      approximation: 1,
      code: PLANE_STATUS.valid
    });
    expect(truncated.rows).toEqual(reference.sourceRows.slice(0, 5));
    expect(truncated.status).toEqual({...full.status, count: 5, overflow: 1});
    expect(truncated.validity).toBe(1);
    expectPlane(full.coefficients, ANALYTIC_ROOF_PLANE);
    expectPlane(truncated.coefficients, reference.coefficients);
    expect(full.rootMeanSquareError).toBeCloseTo(reference.rootMeanSquareError, 6);
    for (const point of ANALYTIC_ROOF_POINTS) {
      expect(getAbsolutePlaneResidual(full.coefficients, point)).toBeCloseTo(
        getAbsolutePlaneResidual(reference.coefficients, point),
        5
      );
    }
  } finally {
    fixture.destroy();
  }
});

it.skipIf(OPEN3D_ROOF_CAPTURE === null)(
  'compares noisy-roof inlier residuals with Open3D 0.19.0',
  async () => {
    const expected = OPEN3D_ROOF_CAPTURE;
    if (!expected) throw new Error('The central Open3D capture is missing');
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeSpatialFixture(device);
    try {
      const ports = makePlanePorts(
        fixture,
        OPEN3D_NOISY_ROOF_POINTS,
        OPEN3D_NOISY_ROOF_POINTS.length
      );
      fixture.graph.add(
        new GPUPointCloudPlaneSegmentation({
          positions: ports.positions.view,
          distanceThreshold: ANALYTIC_ROOF_DISTANCE_THRESHOLD,
          maximumIterations: 256,
          output: ports.output
        })
      );
      await fixture.run();
      const actual = await ports.read();
      expect(expected.version).toBe('0.19.0');
      expect(actual.validity).toBe(1);
      expect(actual.rows.slice(0, actual.status['count'])).toEqual(expected.sourceRows);
      // Open3D refits the inliers; compare residuals in scene units.
      for (const row of expected.sourceRows) {
        const point = OPEN3D_NOISY_ROOF_POINTS[row];
        expect(
          Math.abs(
            getAbsolutePlaneResidual(actual.coefficients, point) -
              getAbsolutePlaneResidual(expected.coefficients, point)
          )
        ).toBeLessThanOrEqual(0.0078125);
      }
    } finally {
      fixture.destroy();
    }
  }
);

it('folds a partial last score tile and includes residuals exactly at the cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const pointCount = 4097;
  const distanceThreshold = NOISY_ROOF_DISTANCE_THRESHOLD;
  const reference = fitExhaustivePlane(NOISY_ROOF_POINTS, {distanceThreshold})!;
  const points = Array.from({length: pointCount}, (_, row) =>
    row === 31 || row === 64
      ? ([0, 0, 4] as const)
      : NOISY_ROOF_POINTS[row % NOISY_ROOF_POINTS.length]
  );
  const expectedRows = points.flatMap((point, row) =>
    getAbsolutePlaneResidual(reference.coefficients, point) <= distanceThreshold ? [row] : []
  );
  const expectedSquaredError = expectedRows.reduce(
    (sum, row) => sum + getAbsolutePlaneResidual(reference.coefficients, points[row]) ** 2,
    0
  );
  try {
    const ports = makePlanePorts(fixture, points, pointCount);
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: ports.positions.view,
        distanceThreshold,
        maximumIterations: 64,
        output: ports.output
      })
    );
    await fixture.run();
    const actual = await ports.read();
    expect(actual.validity).toBe(1);
    expect(actual.status).toMatchObject({
      count: pointCount - 2,
      requiredCount: pointCount - 2,
      overflow: 0
    });
    const actualRows = actual.rows.slice(0, actual.status['count']);
    expect([31, 32, 63, 64].map(row => actualRows.includes(row))).toEqual([
      false,
      true,
      true,
      false
    ]);
    expect(actualRows).toEqual(expectedRows);
    expectPlane(actual.coefficients, reference.coefficients);
    expect(actual.rootMeanSquareError).toBeCloseTo(
      Math.sqrt(expectedSquaredError / expectedRows.length),
      6
    );
  } finally {
    fixture.destroy();
  }
});

it('uses feature normals without orientation and excludes bad feature rows and masked rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const points: readonly Point[] = [
    ...HORIZONTAL_ROOF_POINTS,
    [0, 0, 2.0625],
    [0, 1, 3],
    [0, -1, 3],
    [1, 1, 2]
  ];
  const pointCount = points.length;
  const distanceThreshold = 0.125;
  const maximumNormalAngleDegrees = 5;
  const mask = points.map((_, row) => (row === 4 ? 0 : 1));
  const reference = fitExhaustivePlane(points, {
    distanceThreshold,
    maximumNormalAngleDegrees,
    mask,
    normals: points.map((_, row) => (row >= 9 && row <= 11 ? [1, 0, 0] : [0, 0, -1])),
    normalStatus: points.map((_, row) => (row === 12 ? 2 : 0))
  })!;
  try {
    const ports = makePlanePorts(fixture, points, pointCount);
    const normals = fixture.view('float32x3', new Float32Array(pointCount * 3));
    const eigenvalues = fixture.view('float32x3', new Float32Array(pointCount * 3));
    const shapes = fixture.view('float32x3', new Float32Array(pointCount * 3));
    const normalStatus = fixture.view('uint32', new Uint32Array(pointCount));
    const indices = fixture.view(
      'uint32',
      new Uint32Array(points.flatMap((_, row) => (row >= 9 && row <= 11 ? [9, 10, 11] : [0, 2, 6])))
    );
    const counts = fixture.view(
      'uint32',
      Uint32Array.from(points.map((_, row) => (row === 12 ? 4 : 3)))
    );
    fixture.graph.add(
      new GPUPointCloudFeatures({
        positions: ports.positions.view,
        indices: indices.view,
        counts: counts.view,
        capacity: 3,
        viewpoint: [0, 0, 0],
        output: {
          normals: normals.view,
          eigenvalues: eigenvalues.view,
          shapes: shapes.view,
          status: normalStatus.view
        }
      })
    );
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: ports.positions.view,
        mask: fixture.view('uint32', Uint32Array.from(mask)).view,
        normals: normals.view,
        normalStatus: normalStatus.view,
        distanceThreshold,
        maximumNormalAngleDegrees,
        output: ports.output
      })
    );
    await fixture.run();
    const featureNormals = await readFloats(normals.buffer);
    expect(featureNormals[2]).toBeCloseTo(-1, 6);
    expect(featureNormals[12 * 3 + 2]).toBeCloseTo(-1, 6);
    expect((await readIntegers(normalStatus.buffer))[12]).toBe(2);
    const actual = await ports.read();
    expect(actual.validity).toBe(1);
    expect(actual.status).toMatchObject({count: 8, requiredCount: 8, code: PLANE_STATUS.valid});
    expect(actual.rows.slice(0, actual.status['count'])).toEqual([0, 1, 2, 3, 5, 6, 7, 8]);
    expect(actual.rows.slice(0, actual.status['count'])).toEqual(reference.sourceRows);
    expectPlane(actual.coefficients, reference.coefficients);
    expect(actual.rootMeanSquareError).toBeCloseTo(reference.rootMeanSquareError, 6);
  } finally {
    fixture.destroy();
  }
});

it('accepts exactly parallel and reversed normals at zero degrees and excludes tilted ones', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cases = ZERO_ANGLE_FIXTURES.map(({points, normals, sourceRows}, index) => {
      const ports = makePlanePorts(fixture, points, points.length);
      fixture.graph.add(
        new GPUPointCloudPlaneSegmentation({
          id: `zero-angle-${index}`,
          positions: ports.positions.view,
          normals: fixture.view('float32x3', new Float32Array(normals.flat())).view,
          maximumNormalAngleDegrees: 0,
          seed: ZERO_ANGLE_SEED,
          maximumIterations: 1,
          output: ports.output
        })
      );
      return {ports, sourceRows};
    });
    await fixture.run();
    for (const {ports, sourceRows} of cases) {
      const result = await ports.read();
      expect(result.validity).toBe(1);
      expect(result.status).toMatchObject({
        count: sourceRows.length,
        requiredCount: sourceRows.length
      });
      expect(result.rows.slice(0, result.status['count'])).toEqual(sourceRows);
    }
  } finally {
    fixture.destroy();
  }
});

it('publishes the sampled anchor for tight residuals far from the origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const distanceThreshold = 0.001;
  try {
    const ports = makePlanePorts(fixture, FAR_ORIGIN_TRIANGLE, 3);
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: ports.positions.view,
        distanceThreshold,
        maximumIterations: 1,
        output: ports.output
      })
    );
    await fixture.run();
    const result = await ports.read();
    expect(result.rows).toEqual([0, 1, 2]);
    expect(result.status['requiredCount']).toBe(3);
    expect(result.anchor).toEqual(FAR_ORIGIN_TRIANGLE[0]);
    const residuals = FAR_ORIGIN_TRIANGLE.map(point =>
      Math.abs(
        point.reduce(
          (sum, coordinate, axis) =>
            sum + result.coefficients[axis] * (coordinate - result.anchor[axis]),
          0
        )
      )
    );
    expect(residuals.every(residual => residual <= distanceThreshold)).toBe(true);
    expect(result.rootMeanSquareError).toBeCloseTo(
      Math.hypot(...residuals) / Math.sqrt(residuals.length),
      7
    );
    const roundedNormal = Math.fround(1 / Math.sqrt(2));
    const projectedAnchor = roundedNormal * FAR_ORIGIN_TRIANGLE[0][0];
    expect(Math.abs(projectedAnchor - Math.fround(projectedAnchor))).toBeGreaterThan(
      distanceThreshold
    );
  } finally {
    fixture.destroy();
  }
});

it('lowers named position and normal ports through GPUGraph and publishes the compact result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUPointCloudPlaneSegmentationOperation({
    positions: 'xyz',
    normals: 'normal',
    normalStatus: 'normal-status',
    maximumNormalAngleDegrees: 0,
    maximumIterations: 1,
    sourceRowCapacity: 2,
    output: {
      sourceRows: 'inliers',
      coefficients: 'plane',
      anchor: 'anchor',
      rootMeanSquareError: 'rms',
      validity: 'valid',
      status: {
        count: 'count',
        requiredCount: 'support',
        overflow: 'overflow',
        iterationCount: 'draws',
        converged: 'converged',
        iterationLimitReached: 'exhausted',
        approximation: 'approximation',
        code: 'code'
      }
    }
  });
  const result = await runOperationGraph(device, {
    inputs: {
      xyz: {format: 'float32x3', values: new Float32Array([2, 0, 1, 3, 0, 1, 2, 1, 1])},
      normal: {format: 'float32x3', values: new Float32Array([0, 0, -1, 0, 0, 1, 0, 0, 1])},
      'normal-status': {format: 'uint32', values: new Uint32Array(3)}
    },
    operations: [operation],
    outputs: ['inliers', 'anchor', 'count', 'support', 'overflow']
  });
  expect(result).toMatchObject({
    inliers: new Uint32Array([0, 1]),
    anchor: new Float32Array([2, 0, 1]),
    count: new Uint32Array([2]),
    support: new Uint32Array([3]),
    overflow: new Uint32Array([1])
  });
});

it('selects a later lower-error proposal at equal support, including at the distance limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const cases = [3, GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD].map(
      (distanceThreshold, index) => {
        const ports = makePlanePorts(fixture, TETRAHEDRON_POINTS, 4);
        fixture.graph.add(
          new GPUPointCloudPlaneSegmentation({
            id: `score-tie-${index}`,
            positions: ports.positions.view,
            seed: TETRAHEDRON_ERROR_RANKING_SEED,
            distanceThreshold,
            maximumIterations: 2,
            output: ports.output
          })
        );
        return ports;
      }
    );
    await fixture.run();
    const component = 1 / Math.sqrt(3);
    for (const ports of cases) {
      const result = await ports.read();
      // Draws are [0, 2, 3] then [1, 2, 3], with squared errors 4 and 4/3.
      expect(result.rows).toEqual([0, 1, 2, 3]);
      expect(result.status['requiredCount']).toBe(4);
      expectPlane(result.coefficients, [component, component, component, -2 * component]);
      expect(result.rootMeanSquareError).toBeCloseTo(component, 6);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the earliest tied proposal and republishes status after seed, parameter and position changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const initialSeed = 17;
  const distanceThreshold = 0.125;
  const maximumIterations = 32;
  const initialRows = drawReferenceTriangle(4, initialSeed);
  const replacementSeed = Array.from({length: 32}, (_, seed) => seed).find(seed =>
    drawReferenceTriangle(4, seed).some((row, index) => row !== initialRows[index])
  )!;
  expect(replacementSeed).toBeDefined();
  try {
    const ports = makePlanePorts(fixture, TETRAHEDRON_POINTS, 4);
    const parameters = fixture.view(
      'uint32',
      getGPUPointCloudPlaneSegmentationParameterValues({seed: initialSeed, distanceThreshold}),
      VIEW_OFFSET
    );
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        positions: ports.positions.view,
        maximumIterations,
        parameters: parameters.view,
        output: ports.output
      })
    );
    for (const seed of [initialSeed, initialSeed, replacementSeed]) {
      ports.prefillStatus();
      parameters.buffer.write(
        getGPUPointCloudPlaneSegmentationParameterValues({seed, distanceThreshold}),
        VIEW_OFFSET
      );
      await fixture.run();
      const actual = await ports.read();
      const rows = drawReferenceTriangle(4, seed);
      expect(actual.rows).toEqual([...rows, UNWRITTEN_ROW]);
      expectPlane(
        actual.coefficients,
        fitReferenceTriangle(
          TETRAHEDRON_POINTS[rows[0]],
          TETRAHEDRON_POINTS[rows[1]],
          TETRAHEDRON_POINTS[rows[2]]
        )!
      );
      expect(actual.rootMeanSquareError).toBe(0);
      expect(actual.status).toMatchObject({
        count: 3,
        converged: 0,
        iterationCount: 32,
        iterationLimitReached: 1
      });
    }

    // 0x7b800000 encodes 2^120; a raw view must obey the same bound as the host packer.
    for (const invalidThreshold of [0x7fc00000, 0x7b800000]) {
      ports.prefillStatus();
      parameters.buffer.write(new Uint32Array([initialSeed, invalidThreshold, 0]), VIEW_OFFSET);
      await fixture.run();
      const invalid = await ports.read();
      expect(invalid.validity).toBe(0);
      expect(invalid.coefficients.every(Number.isNaN)).toBe(true);
      expect(invalid.anchor.every(Number.isNaN)).toBe(true);
      expect(invalid.rootMeanSquareError).toBeNaN();
      expect(invalid.status).toEqual({
        code: PLANE_STATUS.invalidParameters,
        count: 0,
        requiredCount: 0,
        overflow: 0,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        approximation: 0
      });
    }

    ports.prefillStatus();
    parameters.buffer.write(
      getGPUPointCloudPlaneSegmentationParameterValues({seed: initialSeed, distanceThreshold}),
      VIEW_OFFSET
    );
    ports.positions.buffer.write(new Float32Array(COLLINEAR_POINTS.flat()), VIEW_OFFSET);
    await fixture.run();
    const degenerate = await ports.read();
    expect(degenerate.validity).toBe(0);
    expect(degenerate.coefficients.every(Number.isNaN)).toBe(true);
    expect(degenerate.status).toMatchObject({
      code: PLANE_STATUS.degenerate,
      count: 0,
      requiredCount: 0,
      iterationCount: 32,
      iterationLimitReached: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('distinguishes invalid planes and passes a count-only plane to its classifier', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const triangle: readonly Point[] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0]
  ];
  try {
    const empty = makePlanePorts(fixture, [], 0);
    const unsupported = makePlanePorts(fixture, triangle, 3);
    const noCapacity = makePlanePorts(fixture, triangle, 0);
    const normals = fixture.view('float32x3', new Float32Array([1, 0, 0, 1, 0, 0, 1, 0, 0]));
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        id: 'empty-roof',
        positions: empty.positions.view,
        output: empty.output
      })
    );
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        id: 'unsupported-roof',
        positions: unsupported.positions.view,
        normals: normals.view,
        maximumNormalAngleDegrees: 0,
        maximumIterations: 1,
        output: unsupported.output
      })
    );
    fixture.graph.add(
      new GPUPointCloudPlaneSegmentation({
        id: 'count-only-roof',
        positions: noCapacity.positions.view,
        maximumIterations: 1,
        output: noCapacity.output
      })
    );
    const {sourceRows} = noCapacity.output;
    expect(sourceRows.length).toBe(0);
    expect(sourceRows.byteOffset).toBe(4);
    expect(sourceRows.buffer.byteLength).toBe(4);
    const unsigned = (...values: number[]) => fixture.view('uint32', Uint32Array.from(values));
    const cleanRows = unsigned(0, 0, 0);
    const classifications = unsigned(UNWRITTEN_ROW, UNWRITTEN_ROW, UNWRITTEN_ROW);
    const classificationValidity = unsigned(0, 0, 0);
    const complete = unsigned(STATUS_SENTINEL);
    const invalidCount = unsigned(STATUS_SENTINEL);
    const inputIncomplete = unsigned(STATUS_SENTINEL);
    const parameters = getGPUPointCloudRuleClassificationParameterValues({
      minimumBuildingPlanarity: 0.75,
      minimumBuildingHeight: 2,
      maximumBuildingReturnNumber: 1,
      minimumPlaneSupport: 3,
      maximumVegetationPlanarity: 0.25,
      minimumVegetationHeight: 2,
      minimumVegetationReturnNumber: 2
    });
    fixture.graph.add(
      new GPUPointCloudRuleClassification({
        returnNumber: unsigned(1, 1, 1).view,
        features: {
          shapes: fixture.view('float32x3', Float32Array.of(0, 1, 0, 0, 1, 0, 0, 1, 0)).view,
          status: cleanRows.view
        },
        height: {
          heights: fixture.view('float32', Float32Array.of(4, 4, 4)).view,
          status: cleanRows.view
        },
        ground: {kind: 'ground', groundMask: cleanRows.view, status: cleanRows.view},
        plane: noCapacity.output,
        parameters: fixture.view('float32', parameters).view,
        output: {
          classifications: classifications.view,
          validity: classificationValidity.view,
          status: {
            complete: complete.view,
            invalidCount: invalidCount.view,
            inputIncomplete: inputIncomplete.view
          }
        }
      })
    );
    await fixture.run();
    const emptyResult = await empty.read();
    expect(emptyResult.validity).toBe(0);
    expect(emptyResult.status).toMatchObject({
      code: PLANE_STATUS.degenerate,
      count: 0,
      iterationCount: 0,
      iterationLimitReached: 0
    });
    const unsupportedResult = await unsupported.read();
    expect(unsupportedResult.validity).toBe(0);
    expect(unsupportedResult.status).toMatchObject({
      code: PLANE_STATUS.insufficientSupport,
      count: 0,
      iterationCount: 1,
      iterationLimitReached: 1
    });
    const countOnlyResult = await noCapacity.read();
    expect(countOnlyResult.validity).toBe(1);
    expect(countOnlyResult.status).toMatchObject({
      code: PLANE_STATUS.valid,
      count: 0,
      requiredCount: 3,
      overflow: 1
    });
    expectPlane(countOnlyResult.coefficients, [0, 0, 1, 0]);
    // Required support equals the entire three-row cloud, so the classifier can recover every
    // membership from the counts while reporting that the compact input omitted rows.
    expect(await readIntegers(classifications.buffer)).toEqual(
      Array(3).fill(GPU_POINT_CLOUD_RULE_CLASS.building)
    );
    expect(await readIntegers(classificationValidity.buffer)).toEqual([1, 1, 1]);
    expect(await readIntegers(complete.buffer)).toEqual([0]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([0]);
    expect(await readIntegers(inputIncomplete.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
