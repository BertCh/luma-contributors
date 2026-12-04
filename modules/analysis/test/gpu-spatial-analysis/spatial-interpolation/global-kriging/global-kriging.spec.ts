// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUGlobalKrigingParameterValues,
  GPUGlobalKriging,
  GPU_GLOBAL_KRIGING_PARAMETER_LENGTH,
  GPU_GLOBAL_KRIGING_STATUS,
  type GPUGlobalKrigingOutput
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/global-kriging/index';
import {submitGraph} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createPaddedQueryFixture} from '../../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {
  predictDenseSphericalKriging,
  type KrigingReferenceObservation,
  type KrigingReferencePoint
} from './dense-kriging-reference';

function createOutput(
  fixture: ReturnType<typeof createPaddedQueryFixture>,
  queryCount: number
): GPUGlobalKrigingOutput {
  const {output} = fixture;
  return {
    values: output('predictions', 'float32', queryCount + 1),
    validity: output('validity', 'uint32', queryCount + 1),
    residualSquared: output('verified-residual', 'float32', 1),
    status: {
      code: output('code', 'uint32', 1),
      complete: output('complete', 'uint32', 1),
      converged: output('converged', 'uint32', 1),
      iterationLimitReached: output('limit', 'uint32', 1),
      candidateOverflow: output('candidate-overflow', 'uint32', 1)
    }
  };
}

async function readOutput(
  fixture: ReturnType<typeof createPaddedQueryFixture>,
  output: GPUGlobalKrigingOutput
) {
  return {
    predictions: await fixture.read(output.values),
    validity: await fixture.read(output.validity),
    residualSquared: (await fixture.read(output.residualSquared))[0],
    status: await fixture.readRows(Object.values(output.status))
  };
}

function expectPrediction(actual: number, expected: number, tolerance = 2e-4): void {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  }
}

it('matches a full float64 covariance solve on a sparse chain and noisy coincident sites', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  // The far end of the chain at x=2.25 has no covariance with x=0 or the query at x=-1.5.
  // Its influence on that prediction must travel through the training equation at x=1.
  const positions: KrigingReferencePoint[] = [
    [2.25, 0],
    [10, 0],
    [0, 0],
    [1, 0],
    [10, 0],
    [0, 0],
    [0.75, 0],
    [NaN, 0],
    [25.5, 0],
    [27, 0]
  ];
  const observations: KrigingReferenceObservation[] = [
    [11, 0.75],
    [5, 0.5],
    [7, 0.5],
    [3, 0],
    [1, 2],
    [999, 0],
    [999, -1],
    [999, 0],
    [9, 0.125],
    [0, 0]
  ];
  const queries: KrigingReferencePoint[] = [
    [-1.5, 0],
    [0, 0.5],
    [1, 0],
    [10, 0],
    [12, 0],
    [200, 0],
    [26.25, 0],
    [NaN, 0]
  ];
  const mask = [1, 2, 1, 1, 1, 0, 1, 1, 1, 1];
  // With 26 declared sample rows the grid has four columns over [0, 105]. The correlated
  // pair at x=25.5 and x=27 straddles the first cell boundary at x=26.25.
  for (let isolatedSite = 0; isolatedSite < 16; isolatedSite++) {
    positions.push([30 + 5 * isolatedSite, 0]);
    observations.push([3, 0.25]);
    mask.push(1);
  }
  const covariance = {model: 'spherical', range: 2, sill: 2, nugget: 0.5} as const;
  const mean = 3;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const output = createOutput(fixture, queries.length);
    const tail = (await fixture.read(output.values))[queries.length];
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array(positions.flat())),
        observations: input('observations', 'float32x2', new Float32Array(observations.flat())),
        mask: input('mask', 'uint32', new Uint32Array(mask)),
        queries: input('queries', 'float32x2', new Float32Array(queries.flat())),
        covariance,
        mean,
        samplePairCapacity: 8,
        queryPairCapacity: 12,
        maximumIterations: 12,
        toleranceSquared: 1e-8,
        output
      })
    );
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    expect(result.status).toEqual([GPU_GLOBAL_KRIGING_STATUS.success, 1, 1, 0, 0]);
    expect(Number.isFinite(result.residualSquared)).toBe(true);
    expect(result.residualSquared).toBeGreaterThanOrEqual(0);
    expect(result.residualSquared).toBeLessThanOrEqual(Math.fround(1e-8));
    expect(result.validity).toEqual([1, 1, 1, 1, 1, 1, 1, 0, 0xa5a5a5a5]);
    expect(result.predictions[queries.length]).toBe(tail);
    const reference = predictDenseSphericalKriging({
      positions,
      observations,
      queries,
      mask,
      ...covariance,
      mean
    });
    const localOnly = predictDenseSphericalKriging({
      positions: [[0, 0]],
      observations: [[7, 0.5]],
      queries: [queries[0]],
      ...covariance,
      mean
    });
    expect(Math.abs(reference[0] - localOnly[0])).toBeGreaterThan(0.005);
    for (const [row, expected] of reference.entries())
      expectPrediction(result.predictions[row], expected);
    expect(result.predictions[4]).toBe(mean);
    expect(result.predictions[5]).toBe(mean);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  {
    name: 'publishes the last iterate on exhaustion',
    maximumIterations: 1,
    toleranceSquared: 1e-9,
    forceRecursiveConvergence: false,
    status: [0, 0, 0, 1, 0],
    predictions: [19 / 3, 23 / 6],
    residualSquared: 25 / 36
  },
  {
    name: 'honours the initial residual gate',
    maximumIterations: 1,
    toleranceSquared: 16,
    forceRecursiveConvergence: false,
    status: [0, 1, 1, 0, 0],
    predictions: [3, 3],
    residualSquared: 16
  },
  {
    name: 'keeps the last prediction when the verified residual fails the budget',
    maximumIterations: 1,
    toleranceSquared: 0.25,
    forceRecursiveConvergence: true,
    status: [GPU_GLOBAL_KRIGING_STATUS.residualVerificationFailed, 0, 0, 0, 0],
    predictions: [19 / 3, 23 / 6],
    residualSquared: 25 / 36
  },
  {
    name: 'uses training covariance between sites with the same x and different y',
    maximumIterations: 8,
    toleranceSquared: 1e-8,
    forceRecursiveConvergence: false,
    status: [0, 1, 1, 0, 0],
    predictions: [3 + 300 / 91, 3 + 80 / 91],
    residualSquared: 0
  }
])('$name', async testCase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const output = createOutput(fixture, 2);
    // The two sites are one unit apart along y, half the range. A = [[3,5/8],[5/8,5/2]],
    // b = [4,0]. The first step stores [4/3,0] and leaves b-Aα = [0,-5/6]. The full
    // solution is [128/91,-32/91], and the second query sees only the first site's coefficient.
    const contributor = new GPUGlobalKriging({
      positions: input('positions', 'float32x2', new Float32Array([0, 0, 0, 1])),
      observations: input('observations', 'float32x2', new Float32Array([7, 0.5, 3, 0])),
      queries: input('queries', 'float32x2', new Float32Array([0, 0, 0, -1])),
      covariance: {model: 'spherical', sill: 2, nugget: 0.5, range: 2},
      mean: 3,
      samplePairCapacity: 2,
      queryPairCapacity: 4,
      maximumIterations: testCase.maximumIterations,
      toleranceSquared: testCase.toleranceSquared,
      output
    });
    if (testCase.forceRecursiveConvergence) {
      // Force a recursive residual of zero after the real PCG step. Leave the actual Aα,
      // independently reduced residual, and predictions connected to the production graph.
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      const stage = getWGSLKernelNodeRecord(graph, `${contributor.id}-stage-solver-diagnostics`);
      const diagnostics = stage?.bindings.find(binding => binding.name === 'diagnostics')?.view;
      if (!diagnostics) throw new Error('Expected the staged PCG diagnostics binding');
      const recursiveOverride = createWGSLKernelNode(graph, {
        id: 'force-recursive-residual-zero',
        operation: 'GPUGlobalKrigingTest',
        invocationCount: 1,
        bindings: [{name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read_write'}],
        body: 'diagnostics[diagnosticsOffset] = 0u;'
      });
      graph.add(
        nodes.flatMap(node =>
          node.id === `${contributor.id}-classify` ? [recursiveOverride, node] : [node]
        )
      );
    } else {
      graph.add(contributor);
    }
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    expect(result.status).toEqual(testCase.status);
    expect(result.validity.slice(0, 2)).toEqual([1, 1]);
    for (const [row, prediction] of testCase.predictions.entries()) {
      expectPrediction(result.predictions[row], prediction, 2e-6);
    }
    expectPrediction(result.residualSquared, testCase.residualSquared, 2e-6);
    if (testCase.forceRecursiveConvergence) {
      expect(result.residualSquared).toBeGreaterThan(testCase.toleranceSquared);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('refreshes range, means, statuses and outputs across overflow, invalid data and recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const positions = [
    [0, 0],
    [1, 0],
    [2, 0]
  ] as const;
  const observations = [
    [6, 0.25],
    [3, 0],
    [-2, 0.5]
  ] as const;
  const queries = [[-1.5, 0]] as const;
  const output = createOutput(fixture, queries.length);
  const parameters = new GPUParameterBuffer(device, {
    id: 'kriging-model',
    format: 'float32',
    length: GPU_GLOBAL_KRIGING_PARAMETER_LENGTH
  });
  const mask = new GPUParameterBuffer(device, {
    id: 'kriging-mask',
    format: 'uint32',
    length: positions.length
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array(positions.flat())),
        observations: input('observations', 'float32x2', new Float32Array(observations.flat())),
        queries: input('queries', 'float32x2', new Float32Array(queries.flat())),
        parameters: parameters.importToGraph(graph),
        mask: mask.importToGraph(graph),
        samplePairCapacity: 4,
        queryPairCapacity: 1,
        maximumIterations: 8,
        toleranceSquared: 1e-8,
        output
      })
    );
    compiled = graph.compile();
    const frames = [
      // Four training edges and one query edge fit exactly.
      {range: 1.75, mean: 2, selected: [1, 1, 1], code: 0},
      // Six training edges, but still only one query edge.
      {range: 2.25, mean: 2, selected: [1, 1, 1], code: 4},
      // Two training edges fit, but both retained samples touch the query.
      {range: 3, mean: 2, selected: [1, 1, 0], code: 4},
      {range: 1.75, mean: 2, selected: [1, 1, 1], code: 2},
      {range: 1.75, mean: -4, selected: [0, 0, 0], code: 1},
      // Only x=1 is kept, outside the support. The changed mean must reach publication.
      {range: 1, mean: -4, selected: [0, 1, 0], code: 0},
      {range: 1.75, mean: 2, selected: [1, 1, 1], code: 0}
    ];
    for (const {range, mean, selected, code} of frames) {
      const covariance = {model: 'spherical', range, sill: 2, nugget: 0.5} as const;
      const packed = getGPUGlobalKrigingParameterValues({covariance, mean});
      if (code === GPU_GLOBAL_KRIGING_STATUS.invalidInput) packed[4] = 1; // Exponential model code.
      parameters.write(packed);
      mask.write(new Uint32Array(selected));
      submitGraph(device, compiled, undefined);
      const result = await readOutput(fixture, output);
      const success = Number(code === GPU_GLOBAL_KRIGING_STATUS.success);
      expect(result.status).toEqual([
        code,
        success,
        success,
        0,
        Number(code === GPU_GLOBAL_KRIGING_STATUS.candidateOverflow)
      ]);
      expect(result.validity[0]).toBe(success);
      if (success) {
        const [expected] = predictDenseSphericalKriging({
          positions,
          observations,
          queries,
          mask: selected,
          ...covariance,
          mean
        });
        expectPrediction(result.predictions[0], expected);
        expect(Number.isFinite(result.residualSquared)).toBe(true);
        expect(result.residualSquared).toBeLessThanOrEqual(Math.fround(1e-8));
      } else {
        expect(result.predictions[0]).toBeNaN();
        expect(result.residualSquared).toBeNaN();
      }
    }
  } finally {
    compiled?.destroy();
    parameters.destroy();
    mask.destroy();
    fixture.destroy();
  }
});

it.each([
  {observed: 1, mean: 2 ** 25, code: GPU_GLOBAL_KRIGING_STATUS.centeringPrecisionLoss},
  {observed: 2 ** -25, mean: 1, code: GPU_GLOBAL_KRIGING_STATUS.centeringPrecisionLoss},
  {observed: 3, mean: 2 ** 25, code: GPU_GLOBAL_KRIGING_STATUS.centeringPrecisionLoss},
  {observed: 1, mean: 2, code: GPU_GLOBAL_KRIGING_STATUS.success}
])('checks exact noiseless prediction $observed with known mean $mean', async ({
  observed,
  mean,
  code
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const output = createOutput(fixture, 1);
    const [exact] = predictDenseSphericalKriging({
      positions: [[0, 0]],
      observations: [[observed, 0]],
      queries: [[0, 0]],
      sill: 1,
      range: 2,
      nugget: 0,
      mean
    });
    expect(exact).toBe(observed);
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array([0, 0])),
        observations: input('observations', 'float32x2', new Float32Array([observed, 0])),
        queries: input('queries', 'float32x2', new Float32Array([0, 0])),
        covariance: {model: 'spherical', sill: 1, range: 2},
        mean,
        samplePairCapacity: 1,
        queryPairCapacity: 1,
        maximumIterations: 2,
        output
      })
    );
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    const success = Number(code === GPU_GLOBAL_KRIGING_STATUS.success);
    expect(result.status).toEqual([code, success, success, 0, 0]);
    expect(result.validity[0]).toBe(success);
    if (success) {
      expect(result.predictions[0]).toBe(exact);
      expect(result.residualSquared).toBe(0);
    } else {
      expect(result.predictions[0]).toBeNaN();
      expect(result.residualSquared).toBeNaN();
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it.each([
  {observationError: 0, code: GPU_GLOBAL_KRIGING_STATUS.breakdown},
  {observationError: 2 ** -25, code: GPU_GLOBAL_KRIGING_STATUS.observationErrorPrecisionLoss},
  {observationError: 1, code: GPU_GLOBAL_KRIGING_STATUS.success}
])('distinguishes coincident observations with independent error variance $observationError', async ({
  observationError,
  code
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const output = createOutput(fixture, 1);
    // The contrast [1,-1] has eigenvalue equal to the error variance. The latent predictor
    // at the coincident site applies equal covariances to the two opposite coefficients.
    if (observationError > 0) {
      const [expected] = predictDenseSphericalKriging({
        positions: [
          [0, 0],
          [0, 0]
        ],
        observations: [
          [1, observationError],
          [-1, observationError]
        ],
        queries: [[0, 0]],
        sill: 1,
        range: 2,
        nugget: 0,
        mean: 0
      });
      expectPrediction(expected, 0, 1e-6);
    }
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array([0, 0, 0, 0])),
        observations: input(
          'observations',
          'float32x2',
          new Float32Array([1, observationError, -1, observationError])
        ),
        queries: input('queries', 'float32x2', new Float32Array([0, 0])),
        covariance: {model: 'spherical', sill: 1, range: 2},
        samplePairCapacity: 2,
        queryPairCapacity: 2,
        maximumIterations: 2,
        output
      })
    );
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    const success = Number(code === GPU_GLOBAL_KRIGING_STATUS.success);
    expect(result.status).toEqual([code, success, success, 0, 0]);
    expect(result.validity[0]).toBe(success);
    if (success) {
      expectPrediction(result.predictions[0], 0, 0);
      expect(result.residualSquared).toBe(0);
    } else {
      expect(result.predictions[0]).toBeNaN();
      expect(result.residualSquared).toBeNaN();
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
