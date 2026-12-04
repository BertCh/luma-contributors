// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  CPUKrigingMutualInformationOperation,
  GPUKrigingMutualInformation,
  GPUKrigingMutualInformationOperation,
  getGPUKrigingMutualInformationParameterValues,
  GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
  type KrigingMutualInformationOperationProps
} from '../../../../src/gpu-spatial-analysis/variance-reduction-design/mutual-information/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {
  runOperationGraph,
  type OperationGraphInput
} from '../../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  CORRELATED_TARGETS_DESIGN,
  DIFFERENT_OBJECTIVE_DESIGN,
  EXACT_REVELATION_DESIGN,
  NOISELESS_FINITE_DESIGN,
  PLANAR_REVELATION_DESIGN,
  makeKnownTargetDesign,
  makeWeakGaussianDesign,
  REDUNDANT_AND_INDEPENDENT_DESIGN,
  SMALL_PIVOT_DESIGN,
  refactorMutualInformationDesign,
  type MutualInformationDesign
} from './mutual-information-reference';

const UNWRITTEN_GAIN = -777;
const UNWRITTEN_ROW = 123456;
const MISSING_ROW = 0xffffffff;
const GAIN_TOLERANCE_NATS = 2e-5;

function packParameters(design: MutualInformationDesign): Float32Array {
  return getGPUKrigingMutualInformationParameterValues(
    {model: design.model ?? 'spherical', range: 1, sill: 1, nugget: design.nugget},
    design.measurementErrorVariance
  );
}

function createGraphFixture(
  device: Device,
  design: MutualInformationDesign,
  positionByteOffset = 0
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function bind<Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    byteOffset = 0
  ) {
    const buffer = createOutputBuffer(device, values.length + byteOffset / 4);
    buffers.push(buffer);
    if (values.length) {
      buffer.write(values, byteOffset);
    }
    const components = format === 'float32x2' ? 2 : 1;
    const length = values.length / components;
    const packed = importGraphBuffer(graph, name, buffer, format, length);
    const view = byteOffset
      ? graph.createDataView(packed.buffer, {format, length, byteOffset})
      : packed;
    return {buffer, view};
  }

  const observations = bind(
    'observations',
    'float32x2',
    Float32Array.from(design.observations.flat())
  );
  const candidates = bind(
    'candidates',
    'float32x2',
    Float32Array.from(design.candidates.flat()),
    positionByteOffset
  );
  const targets = bind(
    'targets',
    'float32x2',
    Float32Array.from(design.targets.flat()),
    positionByteOffset
  );
  const initial = bind(
    'initial',
    'float32',
    new Float32Array(design.candidates.length + 1).fill(UNWRITTEN_GAIN)
  );
  const selected = bind(
    'selected',
    'uint32',
    new Uint32Array(design.maximumIterations + 1).fill(UNWRITTEN_ROW)
  );
  const gains = bind(
    'gains',
    'float32',
    new Float32Array(design.maximumIterations + 1).fill(UNWRITTEN_GAIN)
  );
  const validity = bind('validity', 'uint32', new Uint32Array(1));
  const iterations = bind('iterations', 'uint32', new Uint32Array(1));
  const converged = bind('converged', 'uint32', new Uint32Array(1));
  const limit = bind('limit', 'uint32', new Uint32Array(1));
  const parameters = new GPUParameterBuffer(device, {
    id: 'information-parameters',
    format: 'float32',
    length: GPU_KRIGING_MUTUAL_INFORMATION_PARAMETER_LENGTH,
    values: packParameters(design)
  });

  try {
    graph.add(
      new GPUKrigingMutualInformation({
        observationPositions: observations.view,
        candidatePositions: candidates.view,
        targetPositions: targets.view,
        parameters: parameters.importToGraph(graph),
        maximumIterations: design.maximumIterations,
        output: {
          mutualInformation: initial.view,
          selectedCandidateRows: selected.view,
          selectedMutualInformation: gains.view,
          validity: validity.view,
          status: {
            iterationCount: iterations.view,
            converged: converged.view,
            iterationLimitReached: limit.view
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      observations: observations.buffer,
      parameters,
      async submit() {
        submitGraph(device, compiled, undefined);
        return {
          initial: await readFloat32(initial.buffer),
          selected: await readUint32(selected.buffer),
          gains: await readFloat32(gains.buffer),
          validity: (await readUint32(validity.buffer))[0],
          iterations: (await readUint32(iterations.buffer))[0],
          converged: (await readUint32(converged.buffer))[0],
          limit: (await readUint32(limit.buffer))[0]
        };
      },
      destroy() {
        compiled.destroy();
        parameters.destroy();
        for (const buffer of buffers) {
          buffer.destroy();
        }
      }
    };
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) {
      buffer.destroy();
    }
    throw error;
  }
}

function expectFiniteGains(actual: ArrayLike<number>, expected: number[]): void {
  for (const [index, expectedGain] of expected.entries()) {
    expect(Number.isFinite(actual[index])).toBe(true);
    expect(Math.abs(actual[index] - expectedGain)).toBeLessThanOrEqual(GAIN_TOLERANCE_NATS);
    if (expectedGain === 0) {
      expect(actual[index]).toBe(0);
    }
  }
}

function expectDeterminantResult(
  result: Awaited<ReturnType<ReturnType<typeof createGraphFixture>['submit']>>,
  design: MutualInformationDesign
): void {
  const expected = refactorMutualInformationDesign(design);
  expectFiniteGains(result.initial, expected.initialGains);
  expectFiniteGains(result.gains, expected.selectedGains);
  const unused = design.maximumIterations - expected.selectedRows.length;
  expect(result.selected).toEqual([
    ...expected.selectedRows,
    ...new Array(unused).fill(MISSING_ROW),
    UNWRITTEN_ROW
  ]);
  expect(result.gains.slice(expected.selectedRows.length, design.maximumIterations)).toEqual(
    new Array(unused).fill(NaN)
  );
  expect(result.initial[design.candidates.length]).toBe(UNWRITTEN_GAIN);
  expect(result.gains[design.maximumIterations]).toBe(UNWRITTEN_GAIN);
  expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
    1,
    expected.selectedRows.length,
    Number(expected.converged),
    Number(!expected.converged)
  ]);
}

it.each([
  {name: 'redundant and independent sites', design: REDUNDANT_AND_INDEPENDENT_DESIGN},
  {name: 'correlated targets and a covariance nugget', design: CORRELATED_TARGETS_DESIGN},
  {name: 'finite gains and duplicate candidates without noise', design: NOISELESS_FINITE_DESIGN},
  {name: 'distinct information and variance rankings', design: DIFFERENT_OBJECTIVE_DESIGN},
  {
    name: 'zero picks without existing observations',
    design: {...REDUNDANT_AND_INDEPENDENT_DESIGN, observations: [], maximumIterations: 0}
  }
])('matches dense float64 determinants at every pick for $name', async ({design}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, design);
  try {
    expectDeterminantResult(await fixture.submit(), design);
  } finally {
    fixture.destroy();
  }
});

it('handles exact target revelation, duplicate known sites, and noiseless ties', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, EXACT_REVELATION_DESIGN);
  try {
    const result = await fixture.submit();
    expect(result.initial).toEqual([Infinity, Infinity, 0, 0, UNWRITTEN_GAIN]);
    expect(result.selected).toEqual([0, MISSING_ROW, MISSING_ROW, MISSING_ROW, UNWRITTEN_ROW]);
    expect(result.gains).toEqual([Infinity, NaN, NaN, NaN, UNWRITTEN_GAIN]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 1, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('retains a small positive information gain when noise dominates the latent variance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const design: MutualInformationDesign = {
    observations: [],
    candidates: [[0, 0]],
    targets: [[0, 0]],
    maximumIterations: 1,
    measurementErrorVariance: 1e12
  };
  const fixture = createGraphFixture(device, design);
  try {
    const result = await fixture.submit();
    const expected = 0.5 * Math.log1p(1 / design.measurementErrorVariance);
    for (const gain of [result.initial[0], result.gains[0]]) {
      expect(gain).toBeGreaterThan(0);
      expect(Math.abs(gain / expected - 1)).toBeLessThan(2e-6);
    }
    expect(result.selected).toEqual([0, UNWRITTEN_ROW]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 1, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'candidate', design: SMALL_PIVOT_DESIGN},
  {
    name: 'target during initial conditioning',
    design: {
      ...SMALL_PIVOT_DESIGN,
      observations: [],
      candidates: SMALL_PIVOT_DESIGN.targets,
      targets: [[0, 0], ...SMALL_PIVOT_DESIGN.candidates]
    } satisfies MutualInformationDesign
  }
])('rejects an unresolved distinct $name pivot without treating it as an exact repeat', async ({
  design
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, design);
  try {
    const result = await fixture.submit();
    expect(result.initial).toEqual([NaN, UNWRITTEN_GAIN]);
    expect(result.selected).toEqual([MISSING_ROW, UNWRITTEN_ROW]);
    expect(result.gains).toEqual([NaN, UNWRITTEN_GAIN]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      0, 0, 0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('rewrites statuses and re-arms GPU rounds on replay after invalid data and parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const original = REDUNDANT_AND_INDEPENDENT_DESIGN;
  const modified = {...original, measurementErrorVariance: 0.25};
  const fixture = createGraphFixture(device, original);
  try {
    expectDeterminantResult(await fixture.submit(), original);
    fixture.observations.write(Float32Array.of(NaN, 0));
    const badPositions = await fixture.submit();
    expect(badPositions.initial).toEqual([NaN, NaN, NaN, NaN, NaN, UNWRITTEN_GAIN]);
    expect(badPositions.selected).toEqual([
      MISSING_ROW,
      MISSING_ROW,
      MISSING_ROW,
      MISSING_ROW,
      MISSING_ROW,
      UNWRITTEN_ROW
    ]);
    expect([
      badPositions.validity,
      badPositions.iterations,
      badPositions.converged,
      badPositions.limit
    ]).toEqual([0, 0, 0, 0]);
    fixture.observations.write(Float32Array.from(original.observations.flat()));
    fixture.parameters.write(Float32Array.of(1, 1, 1, 0, 0, 0, 0, 1));
    const badParameters = await fixture.submit();
    expect(badParameters).toEqual(badPositions);
    fixture.parameters.write(packParameters(modified));
    expectDeterminantResult(await fixture.submit(), modified);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'valid design', design: REDUNDANT_AND_INDEPENDENT_DESIGN, expectedValidity: 1},
  {
    name: 'invalid parameters',
    design: CORRELATED_TARGETS_DESIGN,
    parameters: new Float32Array(8),
    expectedValidity: 0
  },
  {
    name: 'packed normalization boundary',
    design: {
      observations: [],
      candidates: [[0, 0]],
      targets: [[0, 0]],
      maximumIterations: 1,
      measurementErrorVariance: 4.1e-7
    } satisfies MutualInformationDesign,
    parameters: Float32Array.of(1, 4.1e-7, 1, 0, 0, 0, 1, 1),
    expectedValidity: 1
  }
])('can substitute the CPU operation for the GPU operation with $name', async ({
  design,
  parameters,
  expectedValidity
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: KrigingMutualInformationOperationProps = {
    observationPositions: 'observations',
    candidatePositions: 'candidates',
    targetPositions: 'targets',
    parameters: 'parameters',
    observationCount: design.observations.length,
    candidateCount: design.candidates.length,
    targetCount: design.targets.length,
    maximumIterations: design.maximumIterations,
    output: {
      mutualInformation: 'initial',
      selectedCandidateRows: 'selected',
      selectedMutualInformation: 'gains',
      validity: 'validity',
      status: {iterationCount: 'iterations', converged: 'converged', iterationLimitReached: 'limit'}
    }
  };
  const inputs: Record<string, OperationGraphInput> = {
    observations: {format: 'float32x2', values: Float32Array.from(design.observations.flat())},
    candidates: {format: 'float32x2', values: Float32Array.from(design.candidates.flat())},
    targets: {format: 'float32x2', values: Float32Array.from(design.targets.flat())},
    parameters: {
      format: 'float32',
      values: parameters ?? packParameters(design)
    }
  };
  const outputs = ['initial', 'selected', 'gains', 'validity', 'iterations', 'converged', 'limit'];
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUKrigingMutualInformationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUKrigingMutualInformationOperation(props)]
  });
  expect(cpu['validity'][0]).toBe(expectedValidity);
  expect(gpu['validity'][0]).toBe(expectedValidity);
  for (const name of outputs) {
    const expected = cpu[name];
    const actual = gpu[name];
    expect(actual).toHaveLength(expected.length);
    for (const [index, value] of expected.entries()) {
      if (expected instanceof Float32Array && Number.isFinite(value)) {
        expect(Number.isFinite(actual[index])).toBe(true);
        expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(GAIN_TOLERANCE_NATS);
      } else {
        expect(actual[index]).toBe(value);
      }
    }
  }
});

it('converges before the first pick with 32 independent candidates and a full budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const design: MutualInformationDesign = {
    observations: [],
    targets: [[0, 0]],
    candidates: Array.from({length: 32}, (_, row) => [row + 2, 0] as const),
    measurementErrorVariance: 0,
    maximumIterations: 32
  };
  const fixture = createGraphFixture(device, design);
  try {
    const result = await fixture.submit();
    expect(result.initial).toEqual([...new Array(32).fill(0), UNWRITTEN_GAIN]);
    expect(result.selected).toEqual([...new Array(32).fill(MISSING_ROW), UNWRITTEN_ROW]);
    expect(result.gains).toEqual([...new Array(32).fill(NaN), UNWRITTEN_GAIN]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 0, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  false,
  true
])('publishes exact zero for an observed target (reverse: %s)', async reverse => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, makeKnownTargetDesign(1 / 128, reverse));
  try {
    const result = await fixture.submit();
    expect(result.initial).toEqual([0, UNWRITTEN_GAIN]);
    expect(result.selected).toEqual([MISSING_ROW, UNWRITTEN_ROW]);
    expect(result.gains).toEqual([NaN, UNWRITTEN_GAIN]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 0, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([2, 3])('preserves the weak Gaussian gain at lag %s', async distance => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, makeWeakGaussianDesign(distance));
  try {
    const result = await fixture.submit();
    const expected = -0.5 * Math.log1p(-Math.exp(-6 * distance ** 2));
    for (const gain of [result.initial[0], result.gains[0]]) {
      expect(gain).toBeGreaterThan(0);
      expect(Math.abs(gain / expected - 1)).toBeLessThan(2e-5);
    }
    expect(result.selected).toEqual([0, UNWRITTEN_ROW]);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 1, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it('reads offset planar coordinates and continues picking after exact revelation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createGraphFixture(device, PLANAR_REVELATION_DESIGN, 8);
  try {
    const result = await fixture.submit();
    const correlation = 1 - 1.5 * 0.25 + 0.5 * 0.25 ** 3;
    const expected = -0.5 * Math.log1p(-(correlation ** 2));
    expect(result.initial[0]).toBe(Infinity);
    expect(result.initial[1]).toBeCloseTo(expected, 5);
    expect(result.selected).toEqual([0, 1, UNWRITTEN_ROW]);
    expect(result.gains[0]).toBe(Infinity);
    expect(result.gains[1]).toBeCloseTo(expected, 5);
    expect([result.validity, result.iterations, result.converged, result.limit]).toEqual([
      1, 2, 1, 0
    ]);
  } finally {
    fixture.destroy();
  }
});
