// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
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
  type GPUGlobalKrigingCovariance
} from '../../../../src/gpu-spatial-analysis/spatial-interpolation/global-kriging/index';
import {
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createPaddedQueryFixture} from '../../linear-referencing/gpu-linear-referencing-chunks.test-utils';
import {predictDenseOrdinaryKriging} from './ordinary-kriging-reference';

const covariance = {model: 'spherical', sill: 2, nugget: 0.5, range: 2} as const;
const status = GPU_GLOBAL_KRIGING_STATUS;

function createOutput(fixture: ReturnType<typeof createPaddedQueryFixture>, queryCount: number) {
  const {output} = fixture;
  return {
    values: output('predictions', 'float32', queryCount + 1),
    validity: output('validity', 'uint32', queryCount + 1),
    mean: output('fitted-mean', 'float32', 1),
    residualSquared: output('verified-residual', 'float32', 1),
    status: {
      code: output('code', 'uint32', 1),
      complete: output('complete', 'uint32', 1),
      converged: output('converged', 'uint32', 1),
      iterationLimitReached: output('limit', 'uint32', 1),
      candidateOverflow: output('overflow', 'uint32', 1)
    }
  };
}

async function readOutput(
  fixture: ReturnType<typeof createPaddedQueryFixture>,
  output: ReturnType<typeof createOutput>
) {
  return {
    predictions: await fixture.read(output.values),
    validity: await fixture.read(output.validity),
    mean: (await fixture.read(output.mean))[0],
    residualSquared: (await fixture.read(output.residualSquared))[0],
    status: await fixture.readRows(Object.values(output.status))
  };
}

function expectAbsoluteError(actual: number, expected: number, tolerance: number) {
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

async function runOrdinaryFixture(
  settings: Pick<
    Parameters<typeof predictDenseOrdinaryKriging>[0],
    'positions' | 'observations' | 'queries'
  > & {
    model: GPUGlobalKrigingCovariance;
    maximumIterations: number;
    toleranceSquared?: number;
  }
) {
  const {positions, observations, queries, model, maximumIterations, toleranceSquared} = settings;
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const output = createOutput(fixture, queries.length);
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array(positions.flat())),
        observations: input('observations', 'float32x2', new Float32Array(observations.flat())),
        queries: input('queries', 'float32x2', new Float32Array(queries.flat())),
        covariance: model,
        meanMode: 'ordinary',
        samplePairCapacity: Math.max(1, positions.length * (positions.length - 1)),
        queryPairCapacity: Math.max(1, positions.length * queries.length),
        maximumIterations,
        toleranceSquared,
        output
      })
    );
    compiled = graph.compile();
    return await fixture.submitTwice(compiled, () => readOutput(fixture, output));
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
}

it('matches the augmented covariance oracle and fits the mean only over admitted samples', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const positions = [
    [0, 0],
    [0, 1],
    [0, 0],
    [0, -1],
    [NaN, 0],
    [0, 0.5]
  ] as const;
  const observations = [
    [7, 0.5],
    [3, 0],
    [999, 0],
    [999, -1],
    [999, 0],
    [NaN, 0]
  ] as const;
  const queries = [
    [0, 0],
    [0, -1],
    [0, 3],
    [100, 0],
    [NaN, 0]
  ] as const;
  const mask = [1, 2, 0, 1, 1, 1];
  const toleranceSquared = 1e-8;
  const output = createOutput(fixture, queries.length);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array(positions.flat())),
        observations: input('observations', 'float32x2', new Float32Array(observations.flat())),
        queries: input('queries', 'float32x2', new Float32Array(queries.flat())),
        mask: input('mask', 'uint32', new Uint32Array(mask)),
        covariance,
        meanMode: 'ordinary',
        samplePairCapacity: 2,
        queryPairCapacity: 6,
        maximumIterations: 8,
        toleranceSquared,
        output
      })
    );
    const tail = (await fixture.read(output.values))[queries.length];
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    const expected = predictDenseOrdinaryKriging({
      positions,
      observations,
      queries,
      mask,
      ...covariance
    });
    expect(result.status).toEqual([status.success, 1, 1, 0, 0]);
    expect(result.validity).toEqual([1, 1, 1, 1, 0, 0xa5a5a5a5]);
    expect(result.residualSquared).toBeGreaterThanOrEqual(0);
    expect(result.residualSquared).toBeLessThanOrEqual(Math.fround(toleranceSquared));
    expectAbsoluteError(result.mean, expected.mean, 2e-5);
    expect(Math.abs(result.mean - 5)).toBeGreaterThan(0.2);
    for (const [index, prediction] of expected.predictions.entries()) {
      if (Number.isNaN(prediction)) expect(result.predictions[index]).toBeNaN();
      else expectAbsoluteError(result.predictions[index], prediction, 2e-5);
    }
    expect(result.predictions[queries.length]).toBe(tail);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('reproduces a constant through packed-parameter replay, candidate loss and recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const positions = [
    [0, 0],
    [1, 0],
    [10, 0]
  ] as const;
  const observations = [
    [-6.25, 0.5],
    [-6.25, 0],
    [-6.25, 1]
  ] as const;
  const queries = [
    [0, 0],
    [0.5, 0],
    [100, 0]
  ] as const;
  const output = createOutput(fixture, queries.length);
  const parameters = new GPUParameterBuffer(device, {
    id: 'model',
    format: 'float32',
    length: GPU_GLOBAL_KRIGING_PARAMETER_LENGTH
  });
  const mask = new GPUParameterBuffer(device, {
    id: 'sample-mask',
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
        meanMode: 'ordinary',
        samplePairCapacity: 6,
        queryPairCapacity: 4,
        maximumIterations: 8,
        toleranceSquared: 1e-8,
        output
      })
    );
    compiled = graph.compile();
    const frames = [
      {range: 2, packedMean: 77, selected: [1, 1, 1], code: status.success},
      {range: 2, packedMean: NaN, selected: [1, 1, 1], code: status.success},
      {range: 20, packedMean: 0, selected: [1, 1, 1], code: status.candidateOverflow},
      {range: 2, packedMean: 0, selected: [0, 0, 0], code: status.noUsableSamples},
      {range: 2, packedMean: -100, selected: [0, 0, 1], code: status.success}
    ];
    for (const {range, packedMean, selected, code} of frames) {
      const model = {...covariance, range};
      const packed = getGPUGlobalKrigingParameterValues({covariance: model});
      packed[1] = packedMean;
      parameters.write(packed);
      mask.write(new Uint32Array(selected));
      submitGraph(device, compiled, undefined);
      const result = await readOutput(fixture, output);
      const success = Number(code === status.success);
      const overflow = Number(code === status.candidateOverflow);
      expect(result.status).toEqual([code, success, success, 0, overflow]);
      expect(result.validity).toEqual([success, success, success, 0xa5a5a5a5]);
      if (success) {
        const expected = predictDenseOrdinaryKriging({
          positions,
          observations,
          queries,
          mask: selected,
          ...model
        });
        expectAbsoluteError(result.mean, -6.25, 2e-5);
        for (const [index, prediction] of expected.predictions.entries()) {
          expectAbsoluteError(result.predictions[index], prediction, 2e-5);
        }
        expect(result.residualSquared).toBeGreaterThanOrEqual(0);
        expect(result.residualSquared).toBeLessThanOrEqual(Math.fround(1e-8));
      } else {
        expect(result.mean).toBeNaN();
        expect(result.residualSquared).toBeNaN();
        for (const prediction of result.predictions.slice(0, queries.length))
          expect(prediction).toBeNaN();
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
  false,
  true
])('diagnoses a failed indicator residual audit with recursive override %s', async forceRecursiveConvergence => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const output = createOutput(fixture, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    // The observation residual is zero from initialization. With one indicator step,
    // p=[1/3,2/5], Ap=[5/4,29/24] and step size 22/27, giving errors [-1/54,5/324].
    const contributor = new GPUGlobalKriging({
      positions: input('positions', 'float32x2', new Float32Array([0, 0, 0, 1])),
      observations: input('observations', 'float32x2', new Float32Array([0, 0.5, 0, 0])),
      queries: input('queries', 'float32x2', new Float32Array([0, 0])),
      covariance,
      meanMode: 'ordinary',
      samplePairCapacity: 2,
      queryPairCapacity: 2,
      maximumIterations: 1,
      toleranceSquared: 1e-6,
      output
    });
    if (forceRecursiveConvergence) {
      recordWGSLKernelNodes(graph);
      const nodes = contributor.getCommandNodes(graph);
      const prefix = `${contributor.id}-internal-ordinary`;
      const stage = getWGSLKernelNodeRecord(graph, `${prefix}-stage-solver-diagnostics`);
      const diagnostics = stage?.bindings.find(binding => binding.name === 'diagnostics')?.view;
      if (!diagnostics) throw new Error('Expected staged indicator solve diagnostics');
      const override = createWGSLKernelNode(graph, {
        id: 'force-indicator-recursive-residual-zero',
        operation: 'GPUGlobalKrigingTest',
        invocationCount: 1,
        bindings: [{name: 'diagnostics', view: diagnostics, type: 'u32', access: 'read_write'}],
        body: 'diagnostics[diagnosticsOffset] = 0u;'
      });
      graph.add(
        nodes.flatMap(node => (node.id === `${prefix}-assess` ? [override, node] : [node]))
      );
    } else {
      graph.add(contributor);
    }
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    expect(result.status).toEqual([
      status.incompleteOrdinarySolve,
      0,
      0,
      Number(!forceRecursiveConvergence),
      0
    ]);
    expect(result.validity[0]).toBe(1);
    expectAbsoluteError(result.mean, 0, 0);
    expectAbsoluteError(result.predictions[0], 0, 0);
    expectAbsoluteError(result.residualSquared, 61 / 104976, 1e-7);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('reproduces a constant when the indicator solve stops at a loose tolerance', async () => {
  const positions = [
    [0, 0],
    [0, 1]
  ] as const;
  const observations = [
    [100, 0.5],
    [100, 0]
  ] as const;
  const queries = [
    [0, 1],
    [100, 0]
  ] as const;
  const result = await runOrdinaryFixture({
    positions,
    observations,
    queries,
    model: covariance,
    maximumIterations: 2,
    toleranceSquared: 0.001
  });
  const expected = predictDenseOrdinaryKriging({positions, observations, queries, ...covariance});
  expect(result.status).toEqual([0, 1, 1, 0, 0]);
  expect(result.validity.slice(0, 2)).toEqual([1, 1]);
  for (const [index, prediction] of expected.predictions.entries()) {
    expectAbsoluteError(result.predictions[index], prediction, 1e-5);
  }
  expect(result.mean).toBe(100);
  expectAbsoluteError(result.residualSquared, 61 / 104976, 1e-7);
});

it('clears convergence when the assembled residual exceeds the two individually accepted residuals', async () => {
  const result = await runOrdinaryFixture({
    positions: [
      [0, 0],
      [0, 1]
    ],
    observations: [
      [0, 0.5],
      [4, 0]
    ],
    queries: [[100, 0]],
    model: covariance,
    maximumIterations: 2,
    toleranceSquared: 0.001
  });
  // The observation solve reaches the exact two-row solution, summing to 608/455.
  // The indicator passes after one step, summing to 242/405. Its remaining residual,
  // scaled by the fitted mean, takes the constrained system out of tolerance.
  const mean = 608 / 455 / (242 / 405);
  expect(result.status).toEqual([9, 0, 0, 0, 0]);
  expect(result.validity[0]).toBe(1);
  expectAbsoluteError(result.predictions[0], mean, 2e-5);
  expectAbsoluteError(result.residualSquared, mean ** 2 * (61 / 104976), 2e-7);
});

it('publishes the nonzero last iterate when only the observation solve exhausts the budget', async () => {
  const result = await runOrdinaryFixture({
    positions: [
      [0, 0],
      [0, 1]
    ],
    observations: [
      [4, 0.5],
      [0, 0]
    ],
    queries: [[100, 0]],
    model: covariance,
    maximumIterations: 1,
    toleranceSquared: 0.001
  });
  // The observation iterate is [4/3, 0]. The indicator iterate sums to 242/405.
  expect(result.status).toEqual([9, 0, 0, 1, 0]);
  expect(result.validity[0]).toBe(1);
  expectAbsoluteError(result.mean, 270 / 121, 2e-5);
  expectAbsoluteError(result.predictions[0], 270 / 121, 2e-5);
});

it('certifies an exactly zero signed numerator at the default tolerance', async () => {
  const positions = [
    [0, 0],
    [3, 0],
    [6, 0]
  ] as const;
  const observations = [
    [-2, 0],
    [0, 0],
    [2, 0]
  ] as const;
  const queries = [...positions, [100, 0]] as const;
  const model = {model: 'spherical', sill: 1, range: 2, nugget: 0} as const;
  const expected = predictDenseOrdinaryKriging({positions, observations, queries, ...model});
  // A = I, reference = 0. The risk screen sees 4 * 2^-20 / 3 > 1e-6,
  // but the signed terms cancel exactly and the constrained training residual also vanishes.
  const result = await runOrdinaryFixture({
    positions,
    observations,
    queries,
    model,
    maximumIterations: 2
  });
  expect(result.status).toEqual([0, 1, 1, 0, 0]);
  expect(result.validity.slice(0, queries.length)).toEqual([1, 1, 1, 1]);
  expect(result.mean).toBe(0);
  expect(result.residualSquared).toBe(0);
  for (const [index, prediction] of expected.predictions.entries()) {
    expectAbsoluteError(result.predictions[index], prediction, 1e-7);
  }
});

it('publishes a mean with empty query and prediction views at their buffer boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const queryBuffer = createOutputBuffer(device, 64);
  const predictionBuffer = createOutputBuffer(device, 64);
  const sentinel = new Uint32Array(64).fill(0xa5a5a5a5);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    predictionBuffer.write(sentinel);
    const queryWords = importGraphBuffer(graph, 'empty-query-backing', queryBuffer, 'uint32');
    const outputWords = importGraphBuffer(
      graph,
      'empty-output-backing',
      predictionBuffer,
      'uint32'
    );
    const queries = graph.createDataView(queryWords.buffer, {
      format: 'float32x2',
      byteOffset: 256,
      length: 0
    });
    const values = graph.createDataView(outputWords.buffer, {
      format: 'float32',
      byteOffset: 256,
      length: 0
    });
    const validity = graph.createDataView(outputWords.buffer, {
      format: 'uint32',
      byteOffset: 256,
      length: 0
    });
    const output = {...createOutput(fixture, 0), values, validity};
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array([0, 0])),
        observations: input('observations', 'float32x2', new Float32Array([7, 0])),
        queries,
        covariance: {model: 'spherical', sill: 1, range: 2},
        meanMode: 'ordinary',
        samplePairCapacity: 1,
        queryPairCapacity: 1,
        maximumIterations: 2,
        output
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await fixture.read(output.mean)).toEqual([7]);
    expect(await fixture.read(output.residualSquared)).toEqual([0]);
    expect(await fixture.readRows(Object.values(output.status))).toEqual([0, 1, 1, 0, 0]);
    expect(await readUint32(predictionBuffer)).toEqual(Array.from(sentinel));
  } finally {
    compiled?.destroy();
    queryBuffer.destroy();
    predictionBuffer.destroy();
    fixture.destroy();
  }
});

it.each([
  {values: [1, 2 ** 26]},
  // The admitted zero makes centering exact. The assembled audit must still detect the loss.
  {values: [1, 2 ** 26, 0]}
])('refuses precision loss for noiseless observations $values at default tolerance', async ({
  values
}) => {
  const positions = values.map((_, row) => [3 * row, 0] as const);
  const observations = values.map(value => [value, 0] as const);
  const queries = [[0, 0]] as const;
  const model = {model: 'spherical', sill: 1, range: 2, nugget: 0} as const;
  const [expected] = predictDenseOrdinaryKriging({
    positions,
    observations,
    queries,
    ...model
  }).predictions;
  expect(expected).toBe(1);
  const result = await runOrdinaryFixture({
    positions,
    observations,
    queries,
    model,
    maximumIterations: 4
  });
  expect(result.status).toEqual([10, 0, 0, 0, 0]);
  expect(result.validity[0]).toBe(0);
  expect(result.predictions[0]).toBeNaN();
  expect(result.mean).toBeNaN();
  expect(result.residualSquared).toBeNaN();
});

it.each([
  {values: [2 ** 25, -(2 ** 25), 1], expected: 1 / 3},
  {values: [2 ** 25, 1, -(2 ** 25)], expected: 1 / 3},
  // An admitted zero makes centering exact. This isolates the numerator diagnostic.
  {values: [2 ** 25, -(2 ** 25), 1, 0], expected: 1 / 4},
  {values: [2 ** 25, 1, -(2 ** 25), 0], expected: 1 / 4}
])('diagnoses an unreliable off-support mean for row order $values', async ({values, expected}) => {
  const positions = values.map((_, row) => [3 * row, 0] as const);
  const observations = values.map(value => [value, 0] as const);
  const queries = [[100, 0]] as const;
  const model = {model: 'spherical', sill: 1, range: 2, nugget: 0} as const;
  const reference = predictDenseOrdinaryKriging({positions, observations, queries, ...model});
  expectAbsoluteError(reference.predictions[0], expected, 2e-9);
  const result = await runOrdinaryFixture({
    positions,
    observations,
    queries,
    model,
    maximumIterations: 4
  });
  expect(result.status).toEqual([10, 0, 0, 0, 0]);
  expect(result.validity[0]).toBe(0);
  expect(result.predictions[0]).toBeNaN();
  expect(result.mean).toBeNaN();
  expect(result.residualSquared).toBeNaN();
});

it.each([
  {mean: 2, predictionWord: 0x3f800000, residualWord: 0x00000000, expectedStatus: [0, 1, 1, 0, 0]},
  {
    mean: 2 ** 25,
    predictionWord: 0x7fc00000,
    residualWord: 0x7fc00000,
    expectedStatus: [6, 0, 0, 0, 0]
  }
])('matches the wave-1 known-mean words with mean $mean', async testCase => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const predictions = createOutputBuffer(device, 1);
  const residual = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const {status: solverStatus, validity} = createOutput(fixture, 1);
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array([0, 0])),
        observations: input('observations', 'float32x2', new Float32Array([1, 0])),
        queries: input('queries', 'float32x2', new Float32Array([0, 0])),
        covariance: {model: 'spherical', sill: 1, range: 2},
        mean: testCase.mean,
        samplePairCapacity: 1,
        queryPairCapacity: 1,
        maximumIterations: 2,
        output: {
          values: importGraphBuffer(graph, 'prediction-words', predictions, 'float32', 1),
          residualSquared: importGraphBuffer(graph, 'residual-words', residual, 'float32', 1),
          status: solverStatus,
          validity
        }
      })
    );
    // The pre-change one-row fit produces exactly 1 with zero residual, or the shared
    // quiet NaN word on a centering refusal. Compare the physical words before JS decodes them.
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    expect(await readUint32(predictions)).toEqual([testCase.predictionWord]);
    expect(await readUint32(residual)).toEqual([testCase.residualWord]);
    expect(await fixture.readRows(Object.values(solverStatus))).toEqual(testCase.expectedStatus);
    expect((await fixture.read(validity))[0]).toBe(testCase.expectedStatus[1]);
  } finally {
    compiled?.destroy();
    predictions.destroy();
    residual.destroy();
    fixture.destroy();
  }
});

it('reports an unusable denominator when tolerance leaves the indicator solution at zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPaddedQueryFixture(device);
  const {graph, input} = fixture;
  const output = createOutput(fixture, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPUGlobalKriging({
        positions: input('positions', 'float32x2', new Float32Array([0, 0, 0, 1])),
        observations: input('observations', 'float32x2', new Float32Array([7, 0.5, 3, 0])),
        queries: input('queries', 'float32x2', new Float32Array([100, 0])),
        covariance,
        meanMode: 'ordinary',
        samplePairCapacity: 2,
        queryPairCapacity: 2,
        maximumIterations: 2,
        toleranceSquared: 64,
        output
      })
    );
    compiled = graph.compile();
    const result = await fixture.submitTwice(compiled, () => readOutput(fixture, output));
    expect(result.status).toEqual([status.unusableMeanDenominator, 0, 0, 0, 0]);
    expect(result.validity[0]).toBe(0);
    expect(result.predictions[0]).toBeNaN();
    expect(result.mean).toBeNaN();
    expect(result.residualSquared).toBeNaN();
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
