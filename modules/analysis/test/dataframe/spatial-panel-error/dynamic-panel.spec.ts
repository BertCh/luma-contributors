// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUDynamicSpatialPanelRegressionOperation,
  DYNAMIC_PANEL_STATUS,
  GPUDynamicSpatialPanelRegression,
  GPUDynamicSpatialPanelRegressionOperation,
  type CPUDynamicSpatialPanelRegressionInput,
  type DynamicPanelOptions
} from '../../../src/gpu-spatial-analysis/spatial-regression/dynamic-panel/index';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {
  computeDynamicPanelCovarianceOracle,
  createDynamicPanelCovarianceFixture,
  createDynamicPanelCovarianceOverflowFixture,
  createDynamicPanelExactFitFixture
} from './dynamic-panel-covariance-oracle';
import {
  computeDynamicPanelFixtureOracle,
  createAllIslandDynamicPanelFixture,
  createDynamicPanelFixture,
  createPanelRankCounterexample,
  DYNAMIC_PANEL_OPERATION_NAMES,
  makeCorrelatedDynamicPanelInstruments,
  makeDuplicateDynamicPanelInstruments,
  makeUnidentifiedDynamicPanelInstruments
} from './dynamic-panel-oracle';

function expectCoefficients(actual: ArrayLike<number>, expected: number[]) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, column) => {
    expect(Number.isFinite(actual[column])).toBe(true);
    expect(Math.abs(actual[column] - value)).toBeLessThanOrEqual(2e-4);
  });
}

function expectCovariance(actual: ArrayLike<number>, expected: number[]) {
  expect(actual.length).toBe(expected.length);
  for (const [entry, value] of expected.entries()) {
    expect(Number.isFinite(actual[entry])).toBe(true);
    expect(Math.abs(actual[entry] - value)).toBeLessThanOrEqual(
      2e-4 * Math.max(1, Math.abs(value))
    );
  }
}

function runPanelOperation(
  device: Device,
  Operation:
    | typeof GPUDynamicSpatialPanelRegressionOperation
    | typeof CPUDynamicSpatialPanelRegressionOperation,
  input: CPUDynamicSpatialPanelRegressionInput,
  options: DynamicPanelOptions,
  withCovariance = true
) {
  const props = {
    ...options,
    ...DYNAMIC_PANEL_OPERATION_NAMES,
    predictors: input.predictors ? DYNAMIC_PANEL_OPERATION_NAMES.predictors : undefined,
    output: {
      ...DYNAMIC_PANEL_OPERATION_NAMES.output,
      ...(withCovariance
        ? {clusteredCovariance: {matrix: 'covariance', validity: 'covarianceValidity'}}
        : {})
    }
  };
  const inputs = {
    response: {format: 'float32', values: input.response},
    ...(input.predictors
      ? {predictors: {format: 'float32' as const, values: input.predictors}}
      : {}),
    instruments: {format: 'float32', values: input.instruments},
    offsets: {format: 'uint32', values: input.weights.offsets},
    neighbors: {format: 'uint32', values: input.weights.neighbors},
    weights: {format: 'float32', values: input.weights.weights},
    complete: {format: 'uint32', values: Uint32Array.of(1)}
  } as const;
  const outputs = ['coefficients', 'rowCount', 'code', 'validity'];
  if (withCovariance) outputs.push('covariance', 'covarianceValidity');
  return runOperationGraph(device, {inputs, outputs, operations: [new Operation(props)]});
}

it('matches the independent difference-IV oracle through GPU and CPU operation forms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [periodCount, correlated] of [
    [2, false],
    [3, false],
    [4, false],
    [4, true]
  ] as const) {
    const {input, options} = createDynamicPanelFixture(periodCount);
    const props = {...options, ...DYNAMIC_PANEL_OPERATION_NAMES};
    const inputs = {
      response: {format: 'float32', values: input.response},
      predictors: {format: 'float32', values: input.predictors!},
      instruments: {
        format: 'float32',
        values: correlated
          ? makeCorrelatedDynamicPanelInstruments(input.instruments)
          : input.instruments
      },
      offsets: {format: 'uint32', values: input.weights.offsets},
      neighbors: {format: 'uint32', values: input.weights.neighbors},
      weights: {format: 'float32', values: input.weights.weights},
      complete: {format: 'uint32', values: Uint32Array.of(1)}
    } as const;
    const outputs = ['coefficients', 'rowCount', 'code', 'validity'];
    for (const Operation of [
      GPUDynamicSpatialPanelRegressionOperation,
      CPUDynamicSpatialPanelRegressionOperation
    ]) {
      const result = await runOperationGraph(device, {
        inputs,
        outputs,
        operations: [new Operation(props)]
      });
      expect([...result['rowCount']]).toEqual([(periodCount - 2) * 3]);
      if (periodCount === 2) {
        expect([...result['code']]).toEqual([DYNAMIC_PANEL_STATUS.INSUFFICIENT_PERIODS]);
        expect([...result['validity']]).toEqual([0]);
        expect([...result['coefficients']].every(Number.isNaN)).toBe(true);
      } else {
        expect([...result['code']]).toEqual([DYNAMIC_PANEL_STATUS.OK]);
        expect([...result['validity']]).toEqual([1]);
        expectCoefficients(
          result['coefficients'],
          computeDynamicPanelFixtureOracle(periodCount).coefficients
        );
      }
    }
  }
});

it('fits only the two lag coefficients when there are no predictors', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = createDynamicPanelFixture(3);
  const props = {
    ...options,
    ...DYNAMIC_PANEL_OPERATION_NAMES,
    predictorCount: 0,
    predictors: undefined,
    instrumentCount: 2
  };
  const values = Float32Array.of(...new Array<number>(12).fill(NaN), 1, 0, 0, 1, 0, 0);
  const inputs = {
    response: {format: 'float32', values: input.response},
    instruments: {format: 'float32', values},
    offsets: {format: 'uint32', values: input.weights.offsets},
    neighbors: {format: 'uint32', values: input.weights.neighbors},
    weights: {format: 'float32', values: input.weights.weights},
    complete: {format: 'uint32', values: Uint32Array.of(1)}
  } as const;
  const outputs = ['coefficients', 'rowCount', 'code', 'validity'];
  for (const Operation of [
    GPUDynamicSpatialPanelRegressionOperation,
    CPUDynamicSpatialPanelRegressionOperation
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      outputs,
      operations: [new Operation(props)]
    });
    // Z selects the first two equations: 2a + 8r = 3 and -a - 0.5r = 4.
    expectCoefficients(result['coefficients'], [-67 / 14, 11 / 7]);
    expect([...result['rowCount']]).toEqual([3]);
    expect([...result['code']]).toEqual([DYNAMIC_PANEL_STATUS.OK]);
    expect([...result['validity']]).toEqual([1]);
  }
});

it('matches the independent CR0 on four entities and three coefficients before and after reordering', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const oracle = computeDynamicPanelCovarianceOracle();
  for (const [reordered, periodCount] of [
    [false, 4],
    [true, 4],
    [false, 2]
  ] as const) {
    const {input, options} =
      periodCount === 4
        ? createDynamicPanelCovarianceFixture(reordered)
        : createDynamicPanelFixture(periodCount);
    const valid = periodCount === 4;
    for (const Operation of [
      GPUDynamicSpatialPanelRegressionOperation,
      CPUDynamicSpatialPanelRegressionOperation
    ]) {
      const result = await runPanelOperation(device, Operation, input, options);
      expect([...result['rowCount']]).toEqual([valid ? 8 : 0]);
      expect([...result['code']]).toEqual([
        valid ? DYNAMIC_PANEL_STATUS.OK : DYNAMIC_PANEL_STATUS.INSUFFICIENT_PERIODS
      ]);
      expect([...result['validity']]).toEqual([Number(valid)]);
      expect([...result['covarianceValidity']]).toEqual([Number(valid)]);
      if (valid) {
        expectCoefficients(result['coefficients'], oracle.coefficients);
        expectCovariance(result['covariance'], oracle.covariance);
      } else {
        expect([...result['coefficients']]).toHaveLength(3);
        expect([...result['covariance']]).toHaveLength(9);
        expect([...result['coefficients']].every(Number.isNaN)).toBe(true);
        expect([...result['covariance']].every(Number.isNaN)).toBe(true);
      }
    }
  }
});

it('withholds cancellation-dominated GPU covariance on an exact fit with zero binary64 CR0', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options, coefficients} = createDynamicPanelExactFitFixture();
  for (const Operation of [
    GPUDynamicSpatialPanelRegressionOperation,
    CPUDynamicSpatialPanelRegressionOperation
  ]) {
    const result = await runPanelOperation(device, Operation, input, options);
    expect([...result['rowCount']]).toEqual([4]);
    expect([...result['code']]).toEqual([DYNAMIC_PANEL_STATUS.OK]);
    expect([...result['validity']]).toEqual([1]);
    expect(result['coefficients']).toHaveLength(2);
    coefficients.forEach((expected, column) => {
      expect(Math.abs(result['coefficients'][column] - expected)).toBeLessThanOrEqual(
        4e-6 * Math.max(1, Math.abs(expected))
      );
    });
    const covariance = [...result['covariance']];
    expect(covariance).toHaveLength(4);
    if (Operation === CPUDynamicSpatialPanelRegressionOperation) {
      expect([...result['covarianceValidity']]).toEqual([1]);
      for (const value of covariance) expect(Math.abs(value)).toBeLessThanOrEqual(1e-10);
    } else {
      expect([...result['covarianceValidity']]).toEqual([0]);
      expect(covariance.every(Number.isNaN)).toBe(true);
    }
  }
});

it('withholds GPU covariance before squaring an oversized influence and preserves the fitted coefficients', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = createDynamicPanelCovarianceOverflowFixture();
  const result = await runPanelOperation(
    device,
    GPUDynamicSpatialPanelRegressionOperation,
    input,
    options
  );
  expect([...result['rowCount']]).toEqual([147]);
  expect([...result['code']]).toEqual([DYNAMIC_PANEL_STATUS.OK]);
  expect([...result['validity']]).toEqual([1]);
  expect(result['coefficients']).toHaveLength(3);
  expect([...result['coefficients']].every(Number.isFinite)).toBe(true);
  // In the independent predictor block, beta is q'y / (2^-32 * 0.0104).
  const predictorCoefficient = (131072 * 13) / Math.SQRT2 / (2 ** -32 * 0.0104);
  expect(Math.abs(result['coefficients'][2] / predictorCoefficient - 1)).toBeLessThanOrEqual(0.005);
  expect([...result['covarianceValidity']]).toEqual([0]);
  expect(result['covariance']).toHaveLength(9);
  expect([...result['covariance']].every(Number.isNaN)).toBe(true);
});

it.each([
  {
    mode: 'GPU without covariance',
    Operation: GPUDynamicSpatialPanelRegressionOperation,
    withCovariance: false,
    rangeFirstCode: DYNAMIC_PANEL_STATUS.NUMERICAL_FAILURE,
    rangeFirstRowCount: 3
  },
  {
    mode: 'GPU with covariance',
    Operation: GPUDynamicSpatialPanelRegressionOperation,
    withCovariance: true,
    rangeFirstCode: DYNAMIC_PANEL_STATUS.INVALID_INPUT,
    rangeFirstRowCount: 0
  },
  {
    mode: 'CPU without covariance',
    Operation: CPUDynamicSpatialPanelRegressionOperation,
    withCovariance: false,
    rangeFirstCode: DYNAMIC_PANEL_STATUS.INVALID_INPUT,
    rangeFirstRowCount: 0
  },
  {
    mode: 'CPU with covariance',
    Operation: CPUDynamicSpatialPanelRegressionOperation,
    withCovariance: true,
    rangeFirstCode: DYNAMIC_PANEL_STATUS.INVALID_INPUT,
    rangeFirstRowCount: 0
  }
])('reports the mixed instrument faults in $mode', async ({
  Operation,
  withCovariance,
  rangeFirstCode,
  rangeFirstRowCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = createDynamicPanelFixture(3);
  for (const [row, code, rowCount] of [
    [[65537, NaN, 0], rangeFirstCode, rangeFirstRowCount],
    [[NaN, 65537, 0], DYNAMIC_PANEL_STATUS.INVALID_INPUT, 0]
  ] as const) {
    const instruments = input.instruments.slice();
    instruments.set(row, 18);
    const result = await runPanelOperation(
      device,
      Operation,
      {...input, instruments},
      options,
      withCovariance
    );
    expect([...result['rowCount']]).toEqual([rowCount]);
    expect([...result['code']]).toEqual([code]);
    expect([...result['validity']]).toEqual([0]);
    expect(result['coefficients']).toHaveLength(3);
    expect([...result['coefficients']].every(Number.isNaN)).toBe(true);
    if (withCovariance) {
      expect([...result['covarianceValidity']]).toEqual([0]);
      expect(result['covariance']).toHaveLength(9);
      expect([...result['covariance']].every(Number.isNaN)).toBe(true);
    }
  }
});

type PanelFrame = {
  code: number;
  rows: number;
  coefficients?: number[];
  covariance?: number[];
  response?: Float32Array;
  predictors?: Float32Array;
  instruments?: Float32Array;
  offsets?: Uint32Array;
  complete?: number;
  requiredCount?: number;
  count?: number;
  invalidCount?: number;
};

async function checkDirectFrames(
  device: Device,
  input: CPUDynamicSpatialPanelRegressionInput,
  options: DynamicPanelOptions,
  frames: readonly PanelFrame[],
  statusFields: readonly ('complete' | 'requiredCount' | 'count' | 'invalidCount')[] = [],
  withCovariance = false
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const inputView = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = values.length
      ? createInputBuffer(device, values)
      : createOutputBuffer(device, 0);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  };
  const outputView = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 1);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length + 1).fill(42));
    const imported = importGraphBuffer(graph, name, buffer, format, length + 1);
    const view = graph.createDataView(imported.buffer, {format, length, byteOffset: 4});
    return {buffer, view};
  };
  try {
    const response = inputView('response', 'float32', input.response);
    const predictors = inputView('predictors', 'float32', input.predictors!);
    const instruments = inputView('instruments', 'float32', input.instruments);
    const offsets = inputView('offsets', 'uint32', input.weights.offsets);
    const neighbors = inputView('neighbors', 'uint32', input.weights.neighbors);
    const weights = inputView('weights', 'float32', input.weights.weights);
    const statusInputs = statusFields.map(field => ({
      field,
      ...inputView(field, 'uint32', Uint32Array.of(0))
    }));
    const coefficientCount = options.predictorCount + 2;
    const coefficients = outputView('coefficients', 'float32', coefficientCount);
    const rowCount = outputView('row-count', 'uint32', 1);
    const code = outputView('code', 'uint32', 1);
    const validity = outputView('validity', 'uint32', 1);
    const covarianceLength = coefficientCount ** 2;
    const covariance = withCovariance
      ? outputView('covariance', 'float32', covarianceLength)
      : undefined;
    const covarianceValidity = withCovariance
      ? outputView('covariance-validity', 'uint32', 1)
      : undefined;
    graph.add(
      new GPUDynamicSpatialPanelRegression({
        ...options,
        response: response.view,
        predictors: predictors.view,
        instruments: instruments.view,
        weights: {
          offsets: offsets.view,
          neighbors: neighbors.view,
          weights: weights.view,
          status: Object.fromEntries(statusInputs.map(({field, view}) => [field, view]))
        },
        output: {
          coefficients: coefficients.view,
          rowCount: rowCount.view,
          status: {code: code.view, validity: validity.view},
          ...(covariance && covarianceValidity
            ? {clusteredCovariance: {matrix: covariance.view, validity: covarianceValidity.view}}
            : {})
        }
      })
    );
    const compiled = graph.compile();
    try {
      const retained = input.weights.offsets[input.weights.offsets.length - 1];
      const defaultStatus = {
        complete: 1,
        requiredCount: retained,
        count: retained,
        invalidCount: 0
      };
      for (const frame of frames) {
        response.buffer.write(frame.response ?? input.response);
        predictors.buffer.write(frame.predictors ?? input.predictors!);
        instruments.buffer.write(frame.instruments ?? input.instruments);
        offsets.buffer.write(frame.offsets ?? input.weights.offsets);
        for (const {field, buffer} of statusInputs) {
          buffer.write(Uint32Array.of(frame[field] ?? defaultStatus[field]));
        }
        submitGraph(device, compiled, undefined);
        const coefficientWords = await readUint32(coefficients.buffer, coefficientCount + 1);
        const actual = (await readFloat32(coefficients.buffer, coefficientCount + 1)).slice(1);
        const isValid = frame.code === DYNAMIC_PANEL_STATUS.OK;
        expect(coefficientWords[0]).toBe(42);
        expect(await readUint32(code.buffer, 2)).toEqual([42, frame.code]);
        expect(await readUint32(rowCount.buffer, 2)).toEqual([42, frame.rows]);
        expect(await readUint32(validity.buffer, 2)).toEqual([42, Number(isValid)]);
        if (isValid) expectCoefficients(actual, frame.coefficients!);
        else expect(actual.every(Number.isNaN)).toBe(true);
        if (covariance && covarianceValidity) {
          const words = await readUint32(covariance.buffer, covarianceLength + 1);
          const matrix = (await readFloat32(covariance.buffer, covarianceLength + 1)).slice(1);
          expect(words[0]).toBe(42);
          expect(await readUint32(covarianceValidity.buffer, 2)).toEqual([
            42,
            Number(Boolean(frame.covariance))
          ]);
          if (frame.covariance) expectCovariance(matrix, frame.covariance);
          else expect(matrix.every(Number.isNaN)).toBe(true);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('rewrites clustered covariance on invalid replays and respects both output view offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = createDynamicPanelCovarianceFixture(true);
  const success = {
    code: DYNAMIC_PANEL_STATUS.OK,
    rows: 8,
    ...computeDynamicPanelCovarianceOracle()
  };
  await checkDirectFrames(
    device,
    input,
    options,
    [
      success,
      {
        code: DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS,
        rows: 8,
        instruments: makeDuplicateDynamicPanelInstruments(input.instruments)
      },
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, complete: 0},
      success
    ],
    ['complete'],
    true
  );
});

it('rewrites coefficients and every status when instruments or CSR become unusable on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {input, options} = createDynamicPanelFixture();
  const first = {
    code: DYNAMIC_PANEL_STATUS.OK,
    rows: 6,
    coefficients: computeDynamicPanelFixtureOracle(4).coefficients
  };
  const badResponse = input.response.slice();
  badResponse[6] = NaN;
  const badPredictors = input.predictors!.slice();
  badPredictors[6] = NaN;
  await checkDirectFrames(
    device,
    input,
    options,
    [
      first,
      {
        code: DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS,
        rows: 6,
        instruments: makeDuplicateDynamicPanelInstruments(input.instruments)
      },
      {
        code: DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED,
        rows: 6,
        instruments: makeUnidentifiedDynamicPanelInstruments()
      },
      {
        code: DYNAMIC_PANEL_STATUS.NUMERICAL_FAILURE,
        rows: 6,
        instruments: input.instruments.map(value => value * 1e20)
      },
      {code: DYNAMIC_PANEL_STATUS.INVALID_INPUT, rows: 0, response: badResponse},
      {code: DYNAMIC_PANEL_STATUS.INVALID_INPUT, rows: 0, predictors: badPredictors},
      {code: DYNAMIC_PANEL_STATUS.INVALID_INPUT, rows: 0, offsets: Uint32Array.of(0, 1, 3, 2)},
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, complete: 0},
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, requiredCount: 3},
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, invalidCount: 1},
      first
    ],
    ['complete', 'requiredCount', 'invalidCount']
  );
  await checkDirectFrames(
    device,
    input,
    options,
    [
      first,
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, count: 1},
      {code: DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, rows: 0, count: 3},
      first
    ],
    ['count']
  );
});

it('distinguishes the two exact rank failures and treats empty and padded islands alike', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [fixture, code] of [
    [createPanelRankCounterexample('design'), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED],
    [createPanelRankCounterexample('instruments'), DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS],
    [createAllIslandDynamicPanelFixture(false), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED],
    [createAllIslandDynamicPanelFixture(true), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED]
  ] as const) {
    await checkDirectFrames(device, fixture.input, fixture.options, [{code, rows: 3}]);
  }
});
