// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createGPUSensitivityMorrisDesign,
  createGPUSensitivitySaltelliDesign,
  getGPUSensitivityMorrisParameterValues,
  getGPUSensitivitySobolParameterValues,
  GPUSensitivityIndices,
  runGPUSensitivityDesign,
  type GPUSensitivityModelAdapter
} from '../../../src/dataframe-analysis/sensitivity-indices/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  evaluateDesign,
  evaluateIshigami,
  getReferenceBootstrapRows,
  referenceMorris,
  referenceSobol
} from './sensitivity-reference';

const SEED = [189, 77] as const;

function expectFloatColumns(actual: number[], expected: number[], tolerance: number): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `index ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `index ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `index ${index}`).toBeLessThanOrEqual(tolerance);
    }
  }
}

function createSensitivityFixture(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function bind<Format extends 'float32' | 'uint32' | 'sint32'>(
    name: string,
    format: Format,
    data: number | Float32Array | Uint32Array | Int32Array
  ) {
    const buffer =
      typeof data === 'number' ? createOutputBuffer(device, data) : createInputBuffer(device, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, buffer.byteLength / 4)};
  }
  return {graph, bind, destroy: () => buffers.forEach(buffer => buffer.destroy())};
}

it('matches distinct Sobol cell sensitivities and rewrites completion across replay', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const design = createGPUSensitivitySaltelliDesign({
    baseSampleCount: 16384,
    bounds: [
      [-Math.PI, Math.PI],
      [-Math.PI, Math.PI],
      [-Math.PI, Math.PI],
      [0, 1]
    ],
    seed: SEED
  });
  const columnCount = 2;
  const resampleCount = 8;
  const resultCount = design.parameterCount * columnCount;
  const values = Float32Array.from(
    evaluateDesign(design, columnCount, (parameters, column) =>
      column === 0 ? evaluateIshigami(parameters) : 1024 + 3 * parameters[3]
    )
  );

  const {graph, bind, destroy} = createSensitivityFixture(device);
  const model = bind('model', 'float32', values);
  const seed = bind('seed', 'uint32', getGPUSensitivitySobolParameterValues(SEED));
  const firstOrder = bind('first-order', 'float32', resultCount);
  const totalOrder = bind('total-order', 'float32', resultCount);
  const firstConfidence = bind('first-confidence', 'float32', resultCount);
  const totalConfidence = bind('total-confidence', 'float32', resultCount);
  const confidenceValidity = bind('confidence-validity', 'uint32', resultCount);
  const validity = bind('validity', 'uint32', resultCount);
  const complete = bind('complete', 'uint32', 1);
  graph.add(
    new GPUSensitivityIndices({
      method: 'sobol',
      parameterCount: design.parameterCount,
      columnCount,
      baseSampleCount: design.baseSampleCount,
      resampleCount,
      modelOutputs: model.view,
      parameters: seed.view,
      output: {
        firstOrder: firstOrder.view,
        totalOrder: totalOrder.view,
        firstOrderConfidence: firstConfidence.view,
        totalOrderConfidence: totalConfidence.view,
        confidenceValidity: confidenceValidity.view,
        validity: validity.view,
        status: {complete: complete.view}
      }
    })
  );
  const compiled = graph.compile();
  try {
    async function submitWithSeed(words: readonly [number, number], completeExpected = 1) {
      seed.buffer.write(getGPUSensitivitySobolParameterValues(words));
      submitGraph(device, compiled);
      const expected = referenceSobol(design, values, columnCount, resampleCount, words);
      const [
        first,
        total,
        firstInterval,
        totalInterval,
        actualValidity,
        actualConfidenceValidity,
        completion
      ] = await Promise.all([
        readFloat32(firstOrder.buffer),
        readFloat32(totalOrder.buffer),
        readFloat32(firstConfidence.buffer),
        readFloat32(totalConfidence.buffer),
        readUint32(validity.buffer),
        readUint32(confidenceValidity.buffer),
        readUint32(complete.buffer)
      ]);
      // Fixed float32-versus-float64 absolute tolerance for all point estimates and half-widths.
      expectFloatColumns(first, expected.firstOrder, 5e-5);
      expectFloatColumns(total, expected.totalOrder, 5e-5);
      expectFloatColumns(firstInterval, expected.firstOrderConfidence, 5e-5);
      expectFloatColumns(totalInterval, expected.totalOrderConfidence, 5e-5);
      expect(actualValidity).toEqual(expected.validity);
      expect(actualConfidenceValidity).toEqual(expected.confidenceValidity);
      expect(completion).toEqual([completeExpected]);
      return {first, total, firstInterval, totalInterval};
    }

    const initial = await submitWithSeed(SEED);
    const replay = await submitWithSeed(SEED);
    expect(replay).toEqual(initial);
    const newSeed = await submitWithSeed([190, 77]);
    expect(newSeed.first).toEqual(initial.first);
    expect(newSeed.total).toEqual(initial.total);
    expect(newSeed.firstInterval).not.toEqual(initial.firstInterval);
    const analyticFirst = [0.313905, 0.442411, 0, 0];
    const analyticTotal = [0.557589, 0.442411, 0.243684, 0];
    for (let parameter = 0; parameter < design.parameterCount; parameter++) {
      const index = parameter * columnCount;
      expect(Math.abs(initial.first[index] - analyticFirst[parameter])).toBeLessThan(0.035);
      expect(Math.abs(initial.total[index] - analyticTotal[parameter])).toBeLessThan(0.035);
      const linearIndex = index + 1;
      const expectedLinear = Number(parameter === 3);
      expect(Math.abs(initial.first[linearIndex] - expectedLinear)).toBeLessThan(0.035);
      expect(Math.abs(initial.total[linearIndex] - expectedLinear)).toBeLessThan(0.035);
    }
    expect(initial.first[6]).toBe(0);
    expect(initial.total[6]).toBe(0);
    expect(initial.first[1]).toBe(0);
    expect(initial.total[1]).toBe(0);

    // A nonfinite hybrid observation invalidates its whole Sobol column.
    values[columnCount] = NaN;
    model.buffer.write(values);
    await submitWithSeed(SEED, 0);
  } finally {
    compiled.destroy();
    destroy();
  }
}, 30_000);

it('publishes the centered Sobol hand case and reports underflow after a unit change', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, bind, destroy} = createSensitivityFixture(device);
  const values = Float32Array.of(1, 3, 3, 2, 4, 4);
  const model = bind('model', 'float32', values);
  const seed = bind('seed', 'uint32', getGPUSensitivitySobolParameterValues(SEED));
  const first = bind('first', 'float32', 1);
  const total = bind('total', 'float32', 1);
  const firstConfidence = bind('first-confidence', 'float32', 1);
  const totalConfidence = bind('total-confidence', 'float32', 1);
  const confidenceValidity = bind('confidence-validity', 'uint32', 1);
  const validity = bind('validity', 'uint32', 1);
  const complete = bind('complete', 'uint32', 1);
  graph.add(
    new GPUSensitivityIndices({
      method: 'sobol',
      baseSampleCount: 2,
      parameterCount: 1,
      columnCount: 1,
      resampleCount: 0,
      modelOutputs: model.view,
      parameters: seed.view,
      output: {
        firstOrder: first.view,
        totalOrder: total.view,
        firstOrderConfidence: firstConfidence.view,
        totalOrderConfidence: totalConfidence.view,
        confidenceValidity: confidenceValidity.view,
        validity: validity.view,
        status: {complete: complete.view}
      }
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    expectFloatColumns(await readFloat32(first.buffer), [16 / 15], 1e-6);
    expectFloatColumns(await readFloat32(total.buffer), [8 / 5], 1e-6);
    expectFloatColumns(await readFloat32(firstConfidence.buffer), [NaN], 0);
    expectFloatColumns(await readFloat32(totalConfidence.buffer), [NaN], 0);
    expect(await readUint32(confidenceValidity.buffer)).toEqual([0]);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    // The responses stay normal in float32, but their variance underflows.
    model.buffer.write(values.map(value => value * 2 ** -80));
    submitGraph(device, compiled);
    expectFloatColumns(await readFloat32(first.buffer), [NaN], 0);
    expectFloatColumns(await readFloat32(total.buffer), [NaN], 0);
    expect(await readUint32(validity.buffer)).toEqual([0]);
    expect(await readUint32(complete.buffer)).toEqual([0]);
  } finally {
    compiled.destroy();
    destroy();
  }
});

it('runs a caller model in batches and estimates signed and nonlinear Morris effects per cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const design = createGPUSensitivityMorrisDesign({
    bounds: [
      [-1, 3],
      [10, 12],
      [-7, 7]
    ],
    trajectoryCount: 17,
    levelCount: 6,
    delta: 0.4,
    seed: SEED
  });
  const columnCount = 2;
  const elementCount = design.sampleCount * columnCount;
  const modelOutputs = createOutputBuffer(device, elementCount + 1);
  modelOutputs.write(Float32Array.of(991), elementCount * 4);

  const modelParameters = new GPUParameterBuffer(device, {
    id: 'morris-linear-model-parameters',
    format: 'float32',
    length: 3
  });
  let graphCount = 0;
  const visited: number[] = [];
  const adapter: GPUSensitivityModelAdapter = {
    addNodes(graph, sampleOutput) {
      graphCount++;
      const weights = modelParameters.importToGraph(graph);
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'morris-model',
          operation: 'SensitivityTestModel',
          bindings: [
            getWGSLKernelBinding('weights', weights),
            getWGSLKernelBinding('outputValues', sampleOutput, 'read_write')
          ],
          invocationCount: 1,
          body: /* wgsl */ `
  let first = weights[weightsOffset];
  let second = weights[weightsOffset + 1u];
  outputValues[outputValuesOffset] = -2.0 * first + 3.0 * second;
  outputValues[outputValuesOffset + 1u] = first * second;
`
        })
      );
    },
    setParameters(values, sampleIndex) {
      visited.push(sampleIndex);
      modelParameters.write(Float32Array.from(values));
    }
  };

  const {graph, bind, destroy} = createSensitivityFixture(device);
  const resultCount = design.parameterCount * columnCount;
  const mu = bind('mu', 'float32', resultCount);
  const muStar = bind('mu-star', 'float32', resultCount);
  const sigma = bind('sigma', 'float32', resultCount);
  const validity = bind('validity', 'uint32', resultCount);
  const complete = bind('complete', 'uint32', 1);
  const steps = bind('steps', 'sint32', design.steps);
  const delta = bind('delta', 'float32', getGPUSensitivityMorrisParameterValues(design.delta));
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    await runGPUSensitivityDesign({
      device,
      design,
      adapter,
      columnCount,
      maximumSampleCount: design.sampleCount,
      batchSize: 7,
      modelOutputs
    });
    expect(graphCount).toBe(1);
    expect(visited).toEqual(Array.from({length: design.sampleCount}, (_, index) => index));
    const modelReference = evaluateDesign(design, columnCount, (values, column) =>
      column === 0 ? -2 * values[0] + 3 * values[1] : values[0] * values[1]
    );
    expectFloatColumns(await readFloat32(modelOutputs), [...modelReference, 991], 1e-5);

    const modelView = importGraphBuffer(
      graph,
      'batched-model-results',
      modelOutputs,
      'float32',
      elementCount
    );
    graph.add(
      new GPUSensitivityIndices({
        method: 'morris',
        modelOutputs: modelView,
        trajectoryCount: design.trajectoryCount,
        parameterCount: design.parameterCount,
        columnCount,
        steps: steps.view,
        parameters: delta.view,
        output: {
          mu: mu.view,
          muStar: muStar.view,
          sigma: sigma.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const expected = referenceMorris(design, modelReference, columnCount);
    const signed = await readFloat32(mu.buffer);
    const absolute = await readFloat32(muStar.buffer);
    const deviation = await readFloat32(sigma.buffer);
    expectFloatColumns(signed, expected.mu, 2e-5);
    expectFloatColumns(absolute, expected.muStar, 2e-5);
    expectFloatColumns(deviation, expected.sigma, 2e-5);
    expectFloatColumns([signed[0], signed[2], signed[4]], [-8, 6, 0], 2e-5);
    expectFloatColumns([absolute[0], absolute[2], absolute[4]], [8, 6, 0], 2e-5);
    expect(deviation[1]).toBeGreaterThan(0);
    expect(await readUint32(validity.buffer)).toEqual(expected.validity);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    steps.buffer.write(Int32Array.of(0));
    submitGraph(device, compiled);
    expectFloatColumns(await readFloat32(mu.buffer), Array(6).fill(NaN), 0);
    expect(await readUint32(validity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readUint32(complete.buffer)).toEqual([0]);

    steps.buffer.write(design.steps);
    // Every code remains in range. Parameter 0 duplicates parameter 1's absolute step.
    steps.buffer.write(Int32Array.of(-design.steps[1]));
    submitGraph(device, compiled);
    expectFloatColumns(await readFloat32(mu.buffer), Array(6).fill(NaN), 0);
    expect(await readUint32(validity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readUint32(complete.buffer)).toEqual([0]);

    steps.buffer.write(design.steps);
    submitGraph(device, compiled);
    expect(await readUint32(validity.buffer)).toEqual([1, 1, 1, 1, 1, 1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    steps.buffer.write(design.steps);
    delta.buffer.write(Float32Array.of(0));
    submitGraph(device, compiled);
    expect(await readUint32(validity.buffer)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(await readUint32(complete.buffer)).toEqual([0]);
  } finally {
    compiled?.destroy();
    modelParameters.destroy();
    modelOutputs.destroy();
    destroy();
  }
}, 30_000);

it('applies the normalized Sobol variance cutoff when large hybrids dominate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, bind, destroy} = createSensitivityFixture(device);
  const values = Float32Array.of(0, 0, 67108880, 0, 1, 1, 67108880, 1);
  const model = bind('model', 'float32', values);
  const seed = bind('seed', 'uint32', getGPUSensitivitySobolParameterValues(SEED));
  const first = bind('first', 'float32', 2);
  const total = bind('total', 'float32', 2);
  const validity = bind('validity', 'uint32', 2);
  const complete = bind('complete', 'uint32', 1);
  graph.add(
    new GPUSensitivityIndices({
      method: 'sobol',
      baseSampleCount: 2,
      parameterCount: 2,
      columnCount: 1,
      resampleCount: 0,
      modelOutputs: model.view,
      parameters: seed.view,
      output: {
        firstOrder: first.view,
        totalOrder: total.view,
        validity: validity.view,
        firstOrderConfidence: bind('first-confidence', 'float32', 2).view,
        totalOrderConfidence: bind('total-confidence', 'float32', 2).view,
        confidenceValidity: bind('confidence-validity', 'uint32', 2).view,
        status: {complete: complete.view}
      }
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    const reference = referenceSobol(
      {baseSampleCount: 2, parameterCount: 2, sampleCount: 8},
      values,
      1,
      0,
      SEED
    );
    const [unusedFirst, hybridFirst] = await readFloat32(first.buffer);
    const [unusedTotal, hybridTotal] = await readFloat32(total.buffer);
    expect(unusedFirst).toBe(0);
    expect(unusedTotal).toBe(0);
    expectFloatColumns(
      [hybridFirst / reference.firstOrder[1], hybridTotal / reference.totalOrder[1]],
      [1, 1],
      5e-7
    );
    expect(await readUint32(validity.buffer)).toEqual([1, 1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    // The same raw A/B variance now falls below the cutoff after full-column normalization.
    model.buffer.write(Float32Array.of(0, 0, 2 ** 30, 0, 1, 1, 2 ** 30, 1));
    submitGraph(device, compiled);
    expect(await readFloat32(first.buffer)).toEqual([0, 0]);
    expect(await readFloat32(total.buffer)).toEqual([0, 0]);
    expect(await readUint32(validity.buffer)).toEqual([1, 1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    compiled.destroy();
    destroy();
  }
});

it('preserves Morris sigma for close effects and the signed mean after cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {graph, bind, destroy} = createSensitivityFixture(device);
  const model = bind(
    'model',
    'float32',
    Float32Array.of(0, 16777216, 0, 16777218, 0, 16777218, 0, 16777218)
  );
  const steps = bind('steps', 'sint32', Int32Array.of(1, 1, 1, 1));
  const delta = bind('delta', 'float32', getGPUSensitivityMorrisParameterValues(1));
  const mu = bind('mu', 'float32', 1);
  const muStar = bind('mu-star', 'float32', 1);
  const sigma = bind('sigma', 'float32', 1);
  const validity = bind('validity', 'uint32', 1);
  const complete = bind('complete', 'uint32', 1);
  graph.add(
    new GPUSensitivityIndices({
      method: 'morris',
      modelOutputs: model.view,
      trajectoryCount: 4,
      parameterCount: 1,
      columnCount: 1,
      steps: steps.view,
      parameters: delta.view,
      output: {
        mu: mu.view,
        muStar: muStar.view,
        sigma: sigma.view,
        validity: validity.view,
        status: {complete: complete.view}
      }
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    // The exact mean is 16777217.5 and the four squared deviations sum to 3.
    expect(await readFloat32(mu.buffer)).toEqual([16777218]);
    expect(await readFloat32(muStar.buffer)).toEqual([16777218]);
    expectFloatColumns(await readFloat32(sigma.buffer), [1], 1e-6);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);

    const magnitude = 2 ** 26;
    model.buffer.write(Float32Array.of(0, magnitude, 0, -magnitude, 0, 1, 0, 1));
    submitGraph(device, compiled);
    expect(await readFloat32(mu.buffer)).toEqual([0.5]);
    expect(await readFloat32(muStar.buffer)).toEqual([Math.fround((magnitude + 1) / 2)]);
    const [mixedSigma] = await readFloat32(sigma.buffer);
    expectFloatColumns([mixedSigma / Math.sqrt((2 * magnitude ** 2 + 1) / 3)], [1], 1e-6);
    expect(await readUint32(validity.buffer)).toEqual([1]);
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    compiled.destroy();
    destroy();
  }
});

it('includes finite zero-variance draws in the Sobol intervals and keeps completion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resampleCount = 8;
  const draws = getReferenceBootstrapRows(2, resampleCount, SEED);
  expect(draws.some(([first, second]) => first === second)).toBe(true);
  expect(draws.some(([first, second]) => first !== second)).toBe(true);
  const {graph, bind, destroy} = createSensitivityFixture(device);
  const model = bind('model', 'float32', Float32Array.of(1, 3, 3, 2, 4, 4));
  const seed = bind('seed', 'uint32', getGPUSensitivitySobolParameterValues(SEED));
  const first = bind('first', 'float32', 1);
  const total = bind('total', 'float32', 1);
  const firstConfidence = bind('first-confidence', 'float32', 1);
  const totalConfidence = bind('total-confidence', 'float32', 1);
  const confidenceValidity = bind('confidence-validity', 'uint32', 1);
  // The certificate may share an aligned buffer with point validity, which its reduction does not read.
  const pointAndCompletion = bind('point-and-completion', 'uint32', 65);
  const validity = graph.createDataView(pointAndCompletion.view.buffer, {
    format: 'uint32',
    length: 1
  });
  const complete = graph.createDataView(pointAndCompletion.view.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  graph.add(
    new GPUSensitivityIndices({
      method: 'sobol',
      baseSampleCount: 2,
      parameterCount: 1,
      columnCount: 1,
      resampleCount,
      modelOutputs: model.view,
      parameters: seed.view,
      output: {
        firstOrder: first.view,
        totalOrder: total.view,
        validity,
        firstOrderConfidence: firstConfidence.view,
        totalOrderConfidence: totalConfidence.view,
        confidenceValidity: confidenceValidity.view,
        status: {complete}
      }
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    expect(await readUint32(confidenceValidity.buffer)).toEqual([1]);
    expect((await readUint32(pointAndCompletion.buffer))[64]).toBe(1);

    // Full pooled A/B variance is 1/4; resamples repeating only one base row have zero variance.
    const values = Float32Array.of(0, 0, 0, 1, 1.5, 1);
    model.buffer.write(values);
    submitGraph(device, compiled);
    const pointAndComplete = await readUint32(pointAndCompletion.buffer);
    expect(pointAndComplete[0]).toBe(1);
    expect(pointAndComplete[64]).toBe(1);
    expect(await readUint32(confidenceValidity.buffer)).toEqual([1]);
    expectFloatColumns(await readFloat32(first.buffer), [5 / 12], 1e-6);
    expectFloatColumns(await readFloat32(total.buffer), [1 / 4], 1e-6);
    const expected = referenceSobol(
      {baseSampleCount: 2, parameterCount: 1, sampleCount: values.length},
      values,
      1,
      resampleCount,
      SEED
    );
    expectFloatColumns(
      await readFloat32(firstConfidence.buffer),
      expected.firstOrderConfidence,
      1e-6
    );
    expectFloatColumns(
      await readFloat32(totalConfidence.buffer),
      expected.totalOrderConfidence,
      1e-6
    );
  } finally {
    compiled.destroy();
    destroy();
  }
});
