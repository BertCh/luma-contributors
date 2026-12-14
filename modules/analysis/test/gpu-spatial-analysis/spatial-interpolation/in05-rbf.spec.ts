// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUJacobiPCG} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPULocalRBF} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-rbf';
import {GPULocalKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {
  GPUGlobalRBF,
  getGPUGlobalRBFParameterValues,
  GPU_GLOBAL_RBF_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/global-rbf/index';
import {createVectorView, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createPaddedQueryFixture} from '../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {
  predictIndependentOrdinaryKriging,
  predictNearestRBF,
  predictTwoSampleGlobalRBF,
  ROUNDED_DISTANCE_TIE_HEIGHT,
  type ReferencePoint
} from './in05-rbf-reference';

it('indexes only usable RBF samples and preserves source-row ties across uneven query chunks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const sampleCount = 4097;
  const points = Array.from({length: sampleCount}, (_, row): ReferencePoint => {
    if (row === 0) return [1, ROUNDED_DISTANCE_TIE_HEIGHT];
    return row >= 3 && row < 12 ? [1, 0] : [0, 0];
  });
  // The nine exact copies fill the overfetch list. Row 0 has a larger float32 squared distance
  // but the same float32 distance at the origin, so only the tie fallback can recover it.
  const observations = Array<number>(sampleCount).fill(NaN);
  observations[0] = 5;
  observations[2] = 99;
  observations[3] = 9;
  for (let row = 4; row < 12; row++) observations[row] = 100 + row;
  const diagonals = Array<number>(sampleCount).fill(0);
  diagonals[0] = 0.25;
  diagonals[2] = -1;
  const queryPoints: ReferencePoint[] = [
    [0, 0],
    [1, 0],
    [0, 0],
    [NaN, 0]
  ];
  const queries = [
    input('first-query', 'float32x2', new Float32Array(queryPoints[0])),
    input('other-queries', 'float32x2', new Float32Array(queryPoints.slice(1).flat()))
  ];
  const props = {
    positions: input('positions', 'float32x2', new Float32Array(points.flat())),
    values: input('values', 'float32', new Float32Array(observations)),
    sampleSmoothing: input('sample-smoothing', 'float32', new Float32Array(diagonals)),
    queries: createVectorView('queries', 'float32x2', queries),
    kernel: 'gaussian' as const,
    searchRadius: 3,
    neighborCount: 1
  };
  const addPrediction = (id: string, sampleIndex?: 'brute-force') => {
    const values = [output(`${id}-first`, 'float32x4', 1), output(`${id}-rest`, 'float32x4', 3)];
    const status = [
      output(`${id}-first-status`, 'uint32', 1),
      output(`${id}-rest-status`, 'uint32', 3)
    ];
    const contributor = new GPULocalRBF({
      ...props,
      id,
      sampleIndex,
      output: {
        values: createVectorView('values', 'float32x4', values),
        status: createVectorView('status', 'uint32', status)
      }
    });
    graph.add(contributor);
    return {values, status, route: contributor.sampleIndex};
  };
  const indexed = addPrediction('indexed');
  const scanned = addPrediction('scanned', 'brute-force');
  expect(indexed.route).toBe('grid');
  const compiled = graph.compile();
  try {
    const result = await fixture.submitTwice(compiled, async () => ({
      indexed: await fixture.readRows(indexed.values),
      scanned: await fixture.readRows(scanned.values),
      statuses: await fixture.readRows(indexed.status),
      scannedStatuses: await fixture.readRows(scanned.status)
    }));
    expect(result.statuses).toEqual([0, 0, 0, 1]);
    expect(result.statuses).toEqual(result.scannedStatuses);
    expect(result.indexed).toEqual(result.scanned);
    expect(result.indexed[0]).toBeCloseTo(4 / Math.E, 6);
    expect(result.indexed[4]).toBeCloseTo(9, 6);
    for (let row = 0; row < 3; row++) {
      const expected = predictNearestRBF(points, observations, diagonals, queryPoints[row], 3);
      expect(result.indexed[row * 4]).toBeCloseTo(expected, 6);
      expect(result.indexed[row * 4 + 2]).toBe(1);
    }
    expect(result.indexed[12]).toBeNaN();
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('matches private and tiled kriging on unequal weights, rank failure, and both sides of the pivot cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  // Four separated pairs: a correlated pair, duplicate samples with two noise scales,
  // and an exactly rank-deficient duplicate pair. The query is at the first noiseless site.
  const props = {
    positions: input(
      'positions',
      'float32x2',
      new Float32Array([0, 0, 1, 0, 10, 0, 10, 0, 20, 0, 20, 0, 30, 0, 30, 0])
    ),
    observations: input(
      'observations',
      'float32x4',
      new Float32Array([
        7,
        0,
        0,
        1,
        -3,
        0,
        0,
        1,
        11,
        0,
        0,
        1,
        30,
        2 ** -15,
        0,
        1,
        13,
        0,
        0,
        1,
        40,
        2 ** -11,
        0,
        1,
        17,
        0,
        0,
        1,
        50,
        0,
        0,
        1
      ])
    ),
    supports: input('supports', 'float32x2', new Float32Array([0, 0, 10, 0, 20, 0, 30, 0])),
    mode: 'ordinary' as const,
    neighborCount: 2,
    searchRadius: 2,
    covariance: {model: 'spherical' as const, sill: 1, range: 2}
  };
  const routes = (['private', 'tiled'] as const).map(solver => {
    const outputs = {
      values: output(`${solver}-values`, 'float32x4', 4),
      status: output(`${solver}-status`, 'uint32', 4),
      weights: output(`${solver}-weights`, 'float32', 8)
    };
    graph.add(new GPULocalKriging({...props, id: solver, solver, output: outputs}));
    return outputs;
  });
  const compiled = graph.compile();
  try {
    const results = await fixture.submitTwice(compiled, () =>
      Promise.all(
        routes.map(async route => ({
          values: await fixture.read(route.values),
          status: await fixture.read(route.status),
          weights: await fixture.read(route.weights)
        }))
      )
    );
    for (const result of results) {
      expect(result.status).toEqual([0, 2, 0, 2]);
      // Since c is the first column of C, [1,0] and multiplier 0 solve the augmented equations.
      for (const [row, prediction] of [
        [0, 7],
        [2, 13]
      ]) {
        expect(result.values[row * 4]).toBeCloseTo(prediction, 5);
        expect(result.values[row * 4 + 1]).toBeCloseTo(0, 5);
        expect(result.values[row * 4 + 3]).toBe(2);
        expect(result.weights[row * 2]).toBeCloseTo(1, 5);
        expect(result.weights[row * 2 + 1]).toBeCloseTo(0, 5);
      }
      expect(result.values[4]).toBeNaN();
      expect(result.values[6]).toBeGreaterThan(1e-5);
      expect(result.values[6]).toBeLessThan(1e-4);
      expect(result.values[10]).toBeGreaterThan(1e-4);
      expect(result.values[12]).toBeNaN();
      expect(result.values[14]).toBe(0);
    }
    for (const row of [0, 1, 2]) {
      expect(results[1].values[row * 4 + 2]).toBeCloseTo(results[0].values[row * 4 + 2], 6);
    }
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('swaps the unequal RHS entries with the pivot in both kriging solvers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  // Ruiz scaling leaves the off-diagonal of [[1,4],[4,0]] larger than its first diagonal.
  // The RHS is [5/16, 1], so the solution is weight 1/4 and drift multiplier 1/64.
  const props = {
    positions: input('positions', 'float32x2', new Float32Array([0, 0])),
    observations: input('observations', 'float32x4', new Float32Array([8, 0, 0, 1])),
    supports: input('supports', 'float32x2', new Float32Array([1, 0])),
    sampleDrift: input('sample-drift', 'float32', new Float32Array([4])),
    queryDrift: input('query-drift', 'float32', new Float32Array([1])),
    mode: 'external-drift' as const,
    neighborCount: 1,
    covariance: {model: 'spherical' as const, sill: 1, range: 2}
  };
  const routes = (['private', 'tiled'] as const).map(solver => {
    const outputs = {
      values: output(`${solver}-values`, 'float32x4', 1),
      status: output(`${solver}-status`, 'uint32', 1),
      weights: output(`${solver}-weights`, 'float32', 1)
    };
    graph.add(new GPULocalKriging({...props, id: solver, solver, output: outputs}));
    return outputs;
  });
  const compiled = graph.compile();
  try {
    const results = await fixture.submitTwice(compiled, () =>
      Promise.all(
        routes.map(async route => ({
          values: await fixture.read(route.values),
          status: await fixture.read(route.status),
          weights: await fixture.read(route.weights)
        }))
      )
    );
    for (const result of results) {
      expect(result.status).toEqual([0]);
      expect(result.values[0]).toBeCloseTo(2, 5);
      expect(result.values[1]).toBeCloseTo(29 / 32, 5);
      expect(result.values[3]).toBe(1);
      expect(result.weights[0]).toBeCloseTo(1 / 4, 6);
    }
    expect(results[1].values[2]).toBeCloseTo(results[0].values[2], 6);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it.each([
  33, 48
])('solves ordinary kriging with %i neighbors including the last retained row', async neighborCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const observations = Array<number>(neighborCount).fill(0);
  observations[neighborCount - 1] = neighborCount;
  const positions = Array.from({length: neighborCount}, (_, row) => [row * 2, 0]).flat();
  const outputValues = output('results', 'float32x4', 3);
  const status = output('statuses', 'uint32', 3);
  const weights = output('weights', 'float32', 3 * neighborCount);
  graph.add(
    new GPULocalKriging({
      positions: input(
        'positions',
        'float32x2',
        new Float32Array([...positions, -1000, 0, -1000, 0])
      ),
      observations: input(
        'observations',
        'float32x4',
        new Float32Array([...observations, 2, 3].flatMap(value => [value, 0, 0, 1]))
      ),
      supports: input('supports', 'float32x2', new Float32Array([-1, 0, -1000, 0, NaN, 0])),
      solver: 'tiled',
      mode: 'ordinary',
      sampleIndex: 'grid',
      neighborCount,
      searchRadius: 100,
      covariance: {model: 'spherical', sill: 1, nugget: 0, range: 0.5},
      output: {values: outputValues, status, weights}
    })
  );
  const compiled = graph.compile();
  try {
    const result = await fixture.submitTwice(compiled, async () => ({
      values: await fixture.read(outputValues),
      status: await fixture.read(status),
      weights: await fixture.read(weights)
    }));
    const expected = predictIndependentOrdinaryKriging(observations);
    expect(result.status).toEqual([0, 2, 1]);
    expect(result.values[0]).toBeCloseTo(expected.prediction, 5);
    expect(result.values[1]).toBeCloseTo(expected.variance, 5);
    expect(result.values[2]).toBeGreaterThan(0);
    expect(result.values[3]).toBe(neighborCount);
    expect(result.values[4]).toBeNaN();
    expect(result.values[8]).toBeNaN();
    for (const weight of result.weights.slice(0, neighborCount))
      expect(weight).toBeCloseTo(expected.weight, 6);
    expect(result.weights.slice(neighborCount)).toEqual(Array(2 * neighborCount).fill(0));
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it.each([
  ['gaussian', 1, 1e-12, false],
  ['gaussian', 1, 5, false],
  ['gaussian', 8, 1e-12, false],
  ['gaussian', 8, 1e-12, true],
  ['inverse-quadratic', 8, 1e-12, false],
  ['inverse-multiquadric', 8, 1e-12, false]
] as const)('predicts the %s two-basis result with %i iterations, tolerance %s, defaults=%s', async (kernel, maximumIterations, toleranceSquared, useDefaultParameters) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const predictions = output('predictions', 'float32', 4);
  const validity = output('validity', 'uint32', 4);
  const status = {
    code: output('code', 'uint32', 1),
    complete: output('complete', 'uint32', 1),
    converged: output('converged', 'uint32', 1),
    iterationLimitReached: output('limit', 'uint32', 1)
  };
  const epsilon = useDefaultParameters ? 1 : 0.5;
  const smoothing = useDefaultParameters ? 0 : 0.25;
  graph.add(
    new GPUGlobalRBF({
      positions: input('positions', 'float32x2', new Float32Array([0, 0, 2, 0, 1, 0, 0, 0])),
      values: input('values', 'float32', new Float32Array([2, -1, 99, NaN])),
      mask: input('mask', 'uint32', new Uint32Array([1, 1, 0, 1])),
      queries: input('queries', 'float32x2', new Float32Array([0, 0, 1, 0, 3, 0, NaN, 0])),
      parameters: useDefaultParameters
        ? undefined
        : input('parameters', 'float32', getGPUGlobalRBFParameterValues({epsilon, smoothing})),
      kernel,
      maximumIterations,
      toleranceSquared,
      output: {values: predictions, validity, status}
    })
  );
  const compiled = graph.compile();
  try {
    const result = await fixture.submitTwice(compiled, async () => ({
      values: await fixture.read(predictions),
      validity: await fixture.read(validity),
      status: await fixture.readRows(Object.values(status))
    }));
    // The exact initial residual squared is 2²+(-1)² = 5. The configured PCG gate must
    // publish the zero initial solution when its tolerance is 5, before the first update.
    const initialSolution = toleranceSquared === 5;
    const oneIteration = maximumIterations === 1 && !initialSolution;
    expect(result.status).toEqual(oneIteration ? [0, 0, 0, 1] : [0, 1, 1, 0]);
    expect(result.validity).toEqual([1, 1, 1, 0]);
    for (const [row, query] of [0, 1, 3].entries()) {
      const expected = initialSolution
        ? 0
        : predictTwoSampleGlobalRBF(kernel, query, epsilon, smoothing, oneIteration);
      expect(result.values[row]).toBeCloseTo(expected, 5);
    }
    expect(result.values[3]).toBeNaN();
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});

it('publishes to the scalar arena and replays interpolation, smoothing, invalid parameters, and an empty mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const predictions = output('predictions', 'float32', 2);
  const validity = output('validity', 'uint32', 2);
  const codeReadback = output('readback-code', 'uint32', 1);
  // The public PCG producer exposes a uint32 slot in the graph's shared scalar arena.
  // Its one-row identity system starts at zero and stops before any iteration updates.
  const arenaOwner = new GPUJacobiPCG({
    id: 'arena-owner',
    rowOffsets: input('arena-row-offsets', 'uint32', new Uint32Array([0, 1])),
    columnIndices: input('arena-column-indices', 'uint32', new Uint32Array([0])),
    values: input('arena-matrix', 'float32', new Float32Array([1])),
    rhs: input('arena-right-hand-side', 'float32', new Float32Array([0])),
    solution: input('arena-initial-solution', 'float32', new Float32Array([0])),
    columns: 1,
    iterations: 1
  });
  graph.add(arenaOwner);
  const status = {
    code: arenaOwner.getResult().breakdown.view,
    complete: output('complete', 'uint32', 1),
    converged: output('converged', 'uint32', 1),
    iterationLimitReached: output('limit', 'uint32', 1)
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'rbf-model',
    format: 'float32',
    length: GPU_GLOBAL_RBF_PARAMETER_LENGTH,
    values: getGPUGlobalRBFParameterValues()
  });
  const sampleCount = 33;
  const mask = new GPUParameterBuffer(device, {
    id: 'rbf-mask',
    format: 'uint32',
    length: sampleCount
  });
  const observations = new Float32Array(sampleCount).fill(99);
  observations[32] = 5;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    recordWGSLKernelNodes(graph);
    graph.add(
      new GPUGlobalRBF({
        positions: input('positions', 'float32x2', new Float32Array(sampleCount * 2)),
        values: input('values', 'float32', observations),
        mask: mask.importToGraph(graph),
        queries: input('queries', 'float32x2', new Float32Array([0, 0, 0, 1])),
        parameters: parameters.importToGraph(graph),
        maximumIterations: 4,
        output: {values: predictions, validity, status}
      })
    );
    const diagnostics = getWGSLKernelNodeRecord(graph, 'global-rbf-stage-solver-diagnostics');
    for (const name of ['residualSquared', 'breakdown']) {
      const view = diagnostics?.bindings.find(binding => binding.name === name)?.view;
      expect(view?.buffer).toBe(status.code.buffer);
      expect(Math.floor((view?.byteOffset ?? -1) / 256)).toBe(
        Math.floor(status.code.byteOffset / 256)
      );
    }
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'readback-arena-code',
        operation: 'GPUGlobalRBFTest',
        invocationCount: 1,
        bindings: [
          {name: 'fitCode', view: status.code, type: 'u32', access: 'read'},
          {name: 'result', view: codeReadback, type: 'u32', access: 'read_write'}
        ],
        body: 'result[resultOffset] = fitCode[fitCodeOffset];'
      })
    );
    compiled = graph.compile();
    const frameMask = new Uint32Array(sampleCount);
    const frames = [
      {smoothing: 0, keep: 1, expectedCode: 0},
      {smoothing: -1, keep: 1, expectedCode: 2},
      {smoothing: 0.25, keep: 0, expectedCode: 1},
      {smoothing: 1, keep: 1, expectedCode: 0},
      {smoothing: 0, keep: 1, expectedCode: 0}
    ];
    for (const {smoothing, keep, expectedCode} of frames) {
      parameters.write(new Float32Array([1, smoothing]));
      // Row 32 lives in lane zero's second prediction stride. All earlier rows remain masked.
      frameMask[32] = keep;
      mask.write(frameMask);
      submitGraph(device, compiled, undefined);
      const values = await fixture.read(predictions);
      const statusWords = await fixture.readRows([
        codeReadback,
        status.complete,
        status.converged,
        status.iterationLimitReached
      ]);
      if (expectedCode !== 0) {
        expect(values[0]).toBeNaN();
        expect(values[1]).toBeNaN();
        expect(statusWords).toEqual([expectedCode, 0, 0, 0]);
        expect(await fixture.read(validity)).toEqual([0, 0]);
      } else {
        expect(values[0]).toBe(5 / (1 + smoothing));
        expect(values[1]).toBeCloseTo(5 / (1 + smoothing) / Math.E, 6);
        expect(statusWords).toEqual([0, 1, 1, 0]);
        expect(await fixture.read(validity)).toEqual([1, 1]);
      }
    }
  } finally {
    compiled?.destroy();
    mask.destroy();
    parameters.destroy();
    fixture.destroy();
  }
});

it('marks an inverse-multiquadric prediction invalid when its float32 basis loses a representable contribution', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input, output} = fixture;
  const predictions = output('predictions', 'float32', 2);
  const validity = output('validity', 'uint32', 2);
  const status = {
    code: output('code', 'uint32', 1),
    complete: output('complete', 'uint32', 1),
    converged: output('converged', 'uint32', 1),
    iterationLimitReached: output('limit', 'uint32', 1)
  };
  graph.add(
    new GPUGlobalRBF({
      positions: input('positions', 'float32x2', new Float32Array([0, 0])),
      values: input('values', 'float32', new Float32Array([2 ** 40])),
      queries: input('queries', 'float32x2', new Float32Array([0, 0, 2 ** 70, 0])),
      parameters: input(
        'parameters',
        'float32',
        getGPUGlobalRBFParameterValues({epsilon: 2 ** 60, smoothing: 1})
      ),
      kernel: 'inverse-multiquadric',
      maximumIterations: 2,
      output: {values: predictions, validity, status}
    })
  );
  const compiled = graph.compile();
  try {
    const result = await fixture.submitTwice(compiled, async () => ({
      values: await fixture.read(predictions),
      validity: await fixture.read(validity),
      status: await fixture.readRows(Object.values(status))
    }));
    const coefficient = 2 ** 39;
    expect(Math.fround(coefficient / Math.hypot(1, 2 ** 130))).toBe(2 ** -91);
    expect(result.values[0]).toBe(coefficient);
    expect(result.values[1]).toBeNaN();
    expect(result.validity).toEqual([1, 0]);
    expect(result.status).toEqual([0, 1, 1, 0]);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});
