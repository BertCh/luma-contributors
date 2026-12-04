// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUPointCloudICP,
  GPU_POINT_CLOUD_ICP_STATUS_CONVERGED,
  GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE,
  GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES,
  GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE,
  GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT,
  getGPUPointCloudICPParameterValues,
  type GPUPointCloudICPProps
} from '../../src/pointcloud-analysis/operations/gpu-pointcloud-icp';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  AXIS_POINTS,
  evaluateGeneralizedICP,
  ISOTROPIC_COVARIANCE,
  makeCovarianceRotationFixture,
  makePose,
  makeTranslationFixture,
  shiftPoints,
  transformPoint,
  type Covariance,
  type RegistrationFixture
} from './generalized-icp-oracle';

type RunOptions = Pick<
  GPUPointCloudICPProps,
  'initialTransform' | 'parameters' | 'robust' | 'targetGrid'
>;

function addRegistration(
  graphFixture: ReturnType<typeof makeSpatialFixture>,
  values: RegistrationFixture,
  maximumIterations: number,
  options: RunOptions = {}
) {
  const sourceCovariance = graphFixture.view(
    'float32',
    Float32Array.from(values.sourceCovariance.flat()),
    4
  );
  const targetCovarianceStorage = values.targetCovariance.length
    ? graphFixture.view('float32', Float32Array.from(values.targetCovariance.flat()), 8)
    : graphFixture.view('float32', new Float32Array(4));
  const targetCovariance = values.targetCovariance.length
    ? targetCovarianceStorage
    : {
        buffer: targetCovarianceStorage.buffer,
        view: graphFixture.graph.createDataView(targetCovarianceStorage.view.buffer, {
          format: 'float32',
          byteOffset: 16,
          length: 0
        })
      };
  const transform = graphFixture.view('float32', new Float32Array(16).fill(NaN));
  const history = graphFixture.view('float32x3', new Float32Array(maximumIterations * 3).fill(NaN));
  const inlierMask = graphFixture.view('uint32', new Uint32Array(values.source.length).fill(99));
  const status = graphFixture.view('uint32', new Uint32Array([99]));
  graphFixture.graph.add(
    new GPUPointCloudICP({
      metric: 'generalized',
      source: graphFixture.view('float32x3', Float32Array.from(values.source.flat())).view,
      target: graphFixture.view('float32x3', Float32Array.from(values.target.flat())).view,
      sourceCovariance: sourceCovariance.view,
      targetCovariance: targetCovariance.view,
      maximumDistance: values.maximumDistance,
      targetGrid: values.targetGrid,
      maximumIterations,
      translationTolerance: 1e-5,
      rotationTolerance: 1e-5,
      output: {
        transform: transform.view,
        history: history.view,
        inlierMask: inlierMask.view,
        status: status.view
      },
      ...options
    })
  );
  return {sourceCovariance, targetCovariance, transform, history, inlierMask, status};
}

function expectNear(actual: readonly number[], expected: readonly number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value), `nonfinite result at ${index}`).toBe(true);
    expect(Math.abs(value - expected[index]), `result at ${index}`).toBeLessThanOrEqual(tolerance);
  }
}

it('fits a known rotation and translation with covariance rotation, an index, and inter-block moment transfer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    // Each block has one unique source position, so its positional angular terms vanish.
    // The merge must transfer the systems to a common centroid and recover target scatter.
    const anchors = [
      [6, 0, 0],
      [0, 6, 0],
      [0, 0, 6]
    ] as const;
    const sourceCovariance: readonly Covariance[] = [
      [4, 0.8, -0.2, 1, 0.1, 2],
      [1, -0.3, 0.5, 3, 0.1, 2],
      [2, 0.1, 0, 1, -0.3, 4]
    ];
    const initial = makePose(0.35);
    const expected = makePose(0.44, [0.1, -0.2, 0.1]);
    const order = [2, 0, 1];
    const values: RegistrationFixture = {
      source: anchors.flatMap(anchor => Array.from({length: 256}, () => anchor)),
      // This last target lies exactly on the excluded upper X face and would win the
      // first anchor's initial correspondence if the search admitted it.
      target: [
        ...order.map(index => transformPoint(anchors[index], expected)),
        [5.75, 6 * Math.sin(0.35), 0]
      ],
      sourceCovariance: sourceCovariance.flatMap(covariance =>
        Array.from({length: 256}, () => covariance)
      ),
      targetCovariance: [
        [0.4, 0.1, 0, 0.8, -0.1, 0.6],
        [1, -0.2, 0.1, 0.7, 0.1, 0.5],
        [0.7, 0, -0.1, 0.5, 0.1, 1],
        ISOTROPIC_COVARIANCE
      ],
      maximumDistance: 2,
      targetGrid: {origin: [-8.25, -8, -8], cellSize: 2, dimensions: [7, 8, 8]}
    };
    const parameters = graphFixture.view(
      'float32',
      getGPUPointCloudICPParameterValues({
        initialTransform: initial,
        maximumDistance: values.maximumDistance
      })
    );
    const result = addRegistration(graphFixture, values, 8, {parameters: parameters.view});
    await graphFixture.run();
    const transform = await readFloats(result.transform.buffer);
    const history = await readFloats(result.history.buffer);
    const initialOracle = evaluateGeneralizedICP(values, initial);
    expect(
      Math.abs(
        evaluateGeneralizedICP({...values, targetGrid: undefined}, initial).rmse -
          initialOracle.rmse
      )
    ).toBeGreaterThan(1e-3);
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expectNear(transform, expected, 3e-4);
    expect(history[0]).toBe(initialOracle.count);
    expectNear([history[1]], [initialOracle.rmse], 2e-5);
    expectNear(history.slice(-3), [values.source.length, 0, 0], 5e-5);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual(
      evaluateGeneralizedICP(values, expected).mask
    );
  } finally {
    graphFixture.destroy();
  }
});

it('descends along the covariance derivative when the position-only angular RHS is zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const values = makeCovarianceRotationFixture();
    const result = addRegistration(graphFixture, values, 1);
    await graphFixture.run();
    const transform = await readFloats(result.transform.buffer);
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT
    ]);
    // The two X rows each add (1/8)^2 to the Z normal diagonal. The four XY rows
    // each add (5/2)^2. The covariance-derived RHS about Z is -1/8.
    expectNear(transform, makePose(-4 / 801), 2e-6);
    const initial = evaluateGeneralizedICP(values, makePose());
    expect(evaluateGeneralizedICP(values, transform).objective).toBeLessThan(
      initial.objective - 5e-4
    );
  } finally {
    graphFixture.destroy();
  }
});

it.each([
  {name: 'anisotropic', anisotropic: true, robust: undefined, horizontal: 2 / 35},
  {
    name: 'Huber',
    anisotropic: false,
    robust: {method: 'huber', scale: 0.25} as const,
    horizontal: 0.25
  },
  {
    name: 'Tukey',
    anisotropic: false,
    robust: {method: 'tukey', scale: 0.5} as const,
    horizontal: 0.125
  }
])('fits the $name translation with the CPU objective and published inlier mask', async ({
  anisotropic,
  robust,
  horizontal
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const values = makeTranslationFixture(anisotropic);
    const result = addRegistration(graphFixture, values, 12, {robust});
    await graphFixture.run();
    const expected = makePose(0, [horizontal, 0, 0]);
    const actual = await readFloats(result.transform.buffer);
    expectNear(actual, expected, 3e-5);
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    const oracle = evaluateGeneralizedICP(values, expected, robust);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual(oracle.mask);
    const history = await readFloats(result.history.buffer);
    const initial = evaluateGeneralizedICP(values, makePose(), robust);
    expect(history[0]).toBe(initial.count);
    expectNear([history[1]], [initial.rmse], 1e-6);
    expectNear(history.slice(-3), [oracle.count, oracle.rmse, 0], 2e-5);
    expect(
      Math.abs(evaluateGeneralizedICP(values, actual, robust).objective - oracle.objective)
    ).toBeLessThan(1e-7);
  } finally {
    graphFixture.destroy();
  }
});

it('keeps a Tukey inlier with Euclidean residual 1.125 and Mahalanobis norm 0.375', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const values = makeTranslationFixture(false);
    values.targetCovariance = AXIS_POINTS.map((_, index) =>
      index >= 4 ? [8.5, 0, 0, 0.5, 0, 0.5] : ISOTROPIC_COVARIANCE
    );
    const robust = {method: 'tukey', scale: 0.5} as const;
    const result = addRegistration(graphFixture, values, 1, {robust});
    await graphFixture.run();
    const regularWeight = (15 / 16) ** 2;
    const noisyPrecision = (7 / 16) ** 2 / 9;
    const step =
      (4 * regularWeight * 0.125 + 2 * noisyPrecision * 1.125) /
      (4 * regularWeight + 2 * noisyPrecision);
    const initial = evaluateGeneralizedICP(values, makePose(), robust);
    expect(initial.count).toBe(6);
    expectNear(await readFloats(result.history.buffer), [6, initial.rmse, step], 2e-6);
    expectNear(await readFloats(result.transform.buffer), makePose(0, [step, 0, 0]), 2e-6);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
  } finally {
    graphFixture.destroy();
  }
});

it('bounds the angular update and publishes the last transform at the iteration limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const expected = makePose(0.25);
    const targetPose = makePose(0.5);
    const values: RegistrationFixture = {
      source: AXIS_POINTS,
      target: AXIS_POINTS.map(point => transformPoint(point, targetPose)),
      sourceCovariance: AXIS_POINTS.map(() => ISOTROPIC_COVARIANCE),
      targetCovariance: AXIS_POINTS.map(() => ISOTROPIC_COVARIANCE),
      maximumDistance: 3
    };
    // At identity the infinitesimal least-squares step is sin(0.5) > 0.25 radians.
    const result = addRegistration(graphFixture, values, 1);
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT
    ]);
    expectNear(await readFloats(result.transform.buffer), expected, 2e-6);
    expectNear(
      await readFloats(result.history.buffer),
      [6, evaluateGeneralizedICP(values, makePose()).rmse, 0],
      2e-6
    );
  } finally {
    graphFixture.destroy();
  }
});

it('bounds a covariance-amplified translation by the correspondence distance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const covariance: readonly Covariance[] = [
      [4, 1, 0, 0.5, 0, 0.5],
      [4, -1, 0, 0.5, 0, 0.5],
      [50, 0, 0, 50, 0, 0.5]
    ];
    const perPointCovariance = AXIS_POINTS.map((_, index) => covariance[Math.floor(index / 2)]);
    const values: RegistrationFixture = {
      source: AXIS_POINTS,
      target: AXIS_POINTS.map((point, index) => [
        point[0] - 0.1875,
        point[1] + (index < 2 ? 0.5 : index < 4 ? -0.5 : 0),
        point[2]
      ]),
      sourceCovariance: perPointCovariance,
      targetCovariance: perPointCovariance,
      maximumDistance: 0.75
    };
    // Each opposite pair cancels its angular RHS. The summed horizontal precision is
    // 0.25 + 0.25 + 0.01 per sign, and the opposite XY precision terms add -0.5 to
    // the horizontal RHS per sign. The unrestricted translation is -0.1875 - 0.5 / 0.51.
    const expected = makePose(0, [-0.75, 0, 0]);
    const result = addRegistration(graphFixture, values, 1);
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_ITERATION_LIMIT
    ]);
    expectNear(await readFloats(result.transform.buffer), expected, 2e-6);
    expectNear(
      await readFloats(result.history.buffer),
      [6, evaluateGeneralizedICP(values, makePose()).rmse, 0.75],
      2e-6
    );
    const finalMask = [0, 0, 0, 0, 1, 1];
    expect(evaluateGeneralizedICP(values, expected).mask).toEqual(finalMask);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual(finalMask);
  } finally {
    graphFixture.destroy();
  }
});

it('resolves a regularized plane and reports rank loss on collinear support', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const fullPlane = [
      [-5, 0, 0],
      [5, 0, 0],
      [0, -5, 0],
      [0, 5, 0]
    ] as const;
    const line = [
      [-4, -2, 0],
      [4, 2, 0],
      [-8, -4, 0],
      [8, 4, 0]
    ] as const;
    const covariance: Covariance = [3, 0, 0, 4, 0, 0.01];
    const makePlanarFixture = (points: typeof fullPlane | typeof line): RegistrationFixture => ({
      source: points,
      target: shiftPoints(points, [0.125, 0.125, 0.125, 0.125]),
      sourceCovariance: points.map(() => covariance),
      targetCovariance: points.map(() => covariance),
      maximumDistance: 1
    });
    // Run each contributor in its own graph so their default IDs stay unique.
    const degenerateFixture = makeSpatialFixture(device);
    try {
      const planeValues = makePlanarFixture(fullPlane);
      const lineValues = makePlanarFixture(line);
      const plane = addRegistration(graphFixture, planeValues, 4);
      const degenerate = addRegistration(degenerateFixture, lineValues, 4);
      await graphFixture.run();
      await degenerateFixture.run();
      expect(await readIntegers(plane.status.buffer)).toEqual([
        GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
      ]);
      expectNear(await readFloats(plane.transform.buffer), makePose(0, [0.125, 0, 0]), 1e-6);
      expect(await readIntegers(degenerate.status.buffer)).toEqual([
        GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE
      ]);
      expect(await readFloats(degenerate.transform.buffer)).toEqual(makePose());
      const oracle = evaluateGeneralizedICP(lineValues, makePose());
      expect(await readIntegers(degenerate.inlierMask.buffer)).toEqual(oracle.mask);
      expectNear(
        await readFloats(degenerate.history.buffer),
        Array.from({length: 4}, () => [4, oracle.rmse, 0]).flat(),
        1e-6
      );
    } finally {
      degenerateFixture.destroy();
    }
  } finally {
    graphFixture.destroy();
  }
});

it('reports unobservable rotation when all six source points match one target', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const values: RegistrationFixture = {
      source: AXIS_POINTS,
      target: [[0, 0, 0]],
      sourceCovariance: AXIS_POINTS.map(() => ISOTROPIC_COVARIANCE),
      targetCovariance: [ISOTROPIC_COVARIANCE],
      maximumDistance: 6
    };
    // A rotation preserves the radius 5 of every point around this isotropic target.
    expect(evaluateGeneralizedICP(values, makePose(0.3)).objective).toBeCloseTo(150, 10);
    const result = addRegistration(graphFixture, values, 2);
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_DEGENERATE
    ]);
    expect(await readFloats(result.transform.buffer)).toEqual(makePose());
    expectNear(await readFloats(result.history.buffer), [6, 5, 0, 6, 5, 0], 1e-6);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
  } finally {
    graphFixture.destroy();
  }
});

it('excludes pairs above the supported whitened-component range before Huber weighting', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const positionScale = 2 ** 38 / 5;
    const source = AXIS_POINTS.map(
      ([first, second, third]) =>
        [first * positionScale, second * positionScale, third * positionScale] as const
    );
    const variance = 2 ** -65;
    const covariances: Covariance[] = source.map(() => [variance, 0, 0, variance, 0, variance]);
    const values: RegistrationFixture = {
      source,
      target: shiftPoints(
        source,
        source.map(() => 2 ** 34)
      ),
      sourceCovariance: covariances,
      targetCovariance: covariances,
      maximumDistance: 2 ** 35
    };
    const robust = {method: 'huber', scale: 1} as const;
    // The float64 objective sees all six pairs. GPU float32 rejects their 2^66 whitened
    // components before forming the out-of-range squared norm (2^132).
    const oracle = evaluateGeneralizedICP(values, makePose(), robust);
    expect(oracle.count).toBe(6);
    expect(oracle.rmse / 2 ** 66).toBeCloseTo(1, 12);
    const result = addRegistration(graphFixture, values, 1, {robust});
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readFloats(result.transform.buffer)).toEqual(makePose());
    expect(await readFloats(result.history.buffer)).toEqual([0, 0, 0]);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
  } finally {
    graphFixture.destroy();
  }
});

it.each([
  'point-to-point',
  'point-to-plane',
  'trimmed'
] as const)('retains the gridendpoint baseline words for %s ICP at a cancelling cutoff', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const source = graphFixture.view('float32x3', Float32Array.of(-1, 0, 0));
    const target = graphFixture.view('float32x3', Float32Array.of(0, 0, 0));
    const normals = graphFixture.view('float32x3', Float32Array.of(1, 0, 0));
    const transform = graphFixture.view('float32', new Float32Array(16).fill(NaN));
    const history = graphFixture.view('float32x3', new Float32Array(3).fill(NaN));
    const mask = graphFixture.view('uint32', Uint32Array.of(99));
    const status = graphFixture.view('uint32', Uint32Array.of(99));
    graphFixture.graph.add(
      new GPUPointCloudICP({
        source: source.view,
        target: target.view,
        targetGrid: {origin: [-(2 ** -26), 0, 0], cellSize: 2 ** -28, dimensions: [8, 1, 1]},
        maximumDistance: 1,
        maximumIterations: 1,
        ...(mode === 'trimmed' ? {overlapRatio: 1} : {metric: mode}),
        ...(mode === 'point-to-plane' ? {targetNormals: normals.view} : {}),
        output: {
          transform: transform.view,
          history: history.view,
          inlierMask: mask.view,
          status: status.view
        }
      })
    );
    await graphFixture.run();
    // Cell 4 contains the sole match, at distance 1. The pre-gridendpoint query
    // would end at cell 1 and publish zero history and zero mask instead.
    expect(await readIntegers(history.buffer)).toEqual([0x3f800000, 0x3f800000, 0]);
    expect(await readIntegers(mask.buffer)).toEqual([1]);
    expect(await readIntegers(status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    const poseWords = new Uint32Array(Float32Array.from(makePose()).buffer);
    expect(await readIntegers(transform.buffer)).toEqual(Array.from(poseWords));
  } finally {
    graphFixture.destroy();
  }
});

it('rejects invalid source or target covariance on replay and rewrites all outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const source = AXIS_POINTS;
    const values: RegistrationFixture = {
      source,
      target: shiftPoints(source, [0.125, 0.125, 0.125, 0.125, 0.125, 0.125]),
      sourceCovariance: source.map(() => ISOTROPIC_COVARIANCE),
      targetCovariance: source.map(() => ISOTROPIC_COVARIANCE),
      maximumDistance: 1
    };
    const result = addRegistration(graphFixture, values, 4);
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    const invalidCases = [
      // Positive diagonals and positive determinant, but two negative eigenvalues.
      {view: result.sourceCovariance, offset: 4, covariance: [1, 2, 2, 1, 2, 1]},
      {view: result.targetCovariance, offset: 8, covariance: [1, 0, 0, 1, 0, 0]},
      {view: result.targetCovariance, offset: 8, covariance: [1, NaN, 0, 1, 0, 1]}
    ];
    for (const {view, offset, covariance} of invalidCases) {
      // Poison a nonzero row so the check must use both the word stride and the view offset.
      view.buffer.write(Float32Array.from(covariance), offset + 24);
      await graphFixture.run();
      expect(await readIntegers(result.status.buffer)).toEqual([
        GPU_POINT_CLOUD_ICP_STATUS_INVALID_COVARIANCE
      ]);
      expect(await readFloats(result.transform.buffer)).toEqual(makePose());
      expect(await readFloats(result.history.buffer)).toEqual(new Array(12).fill(0));
      expect(await readIntegers(result.inlierMask.buffer)).toEqual(new Array(6).fill(0));
      view.buffer.write(Float32Array.from(ISOTROPIC_COVARIANCE), offset + 24);
    }
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_CONVERGED
    ]);
    expectNear(await readFloats(result.transform.buffer), makePose(0, [0.125, 0, 0]), 1e-6);
    expect(await readIntegers(result.inlierMask.buffer)).toEqual(new Array(6).fill(1));
  } finally {
    graphFixture.destroy();
  }
});

it.each([
  {name: 'the empty target covariance view ends at its buffer boundary', empty: true},
  {name: 'all robust weights are zero', empty: false}
])('reports insufficient matches when $name', async ({empty}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graphFixture = makeSpatialFixture(device);
  try {
    const values: RegistrationFixture = {
      ...makeTranslationFixture(false),
      ...(empty ? {target: [], targetCovariance: []} : {})
    };
    const result = addRegistration(graphFixture, values, 2, {
      robust: {method: 'tukey', scale: 0.05}
    });
    if (empty) {
      expect(result.targetCovariance.view.length).toBe(0);
      expect(result.targetCovariance.view.byteOffset).toBe(
        result.targetCovariance.buffer.byteLength
      );
    }
    await graphFixture.run();
    expect(await readIntegers(result.status.buffer)).toEqual([
      GPU_POINT_CLOUD_ICP_STATUS_INSUFFICIENT_MATCHES
    ]);
    expect(await readFloats(result.transform.buffer)).toEqual(makePose());
    expect(await readFloats(result.history.buffer)).toEqual(new Array(6).fill(0));
    expect(await readIntegers(result.inlierMask.buffer)).toEqual(new Array(6).fill(0));
  } finally {
    graphFixture.destroy();
  }
});
