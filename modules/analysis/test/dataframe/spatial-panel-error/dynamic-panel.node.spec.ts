// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph, type GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  CPUDynamicSpatialPanelRegressionOperation,
  DYNAMIC_PANEL_STATUS,
  GPUDynamicSpatialPanelRegression,
  GPUDynamicSpatialPanelRegressionOperation,
  computeDynamicSpatialPanelRegressionOnCPU,
  type DynamicSpatialPanelRegressionOperationProps,
  type GPUDynamicSpatialPanelRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression/dynamic-panel/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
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

function makeViews() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let sequence = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `dynamic-panel-${sequence++}`, format, length);
  const props: GPUDynamicSpatialPanelRegressionProps = {
    ...createDynamicPanelFixture().options,
    response: view('float32', 12),
    predictors: view('float32', 12),
    instruments: view('float32', 48),
    weights: {
      offsets: view('uint32', 4), neighbors: view('uint32', 3), weights: view('float32', 3),
      status: {complete: view('uint32', 1)}
    },
    output: {
      coefficients: view('float32', 3),
      rowCount: view('uint32', 1),
      status: {code: view('uint32', 1), validity: view('uint32', 1)}
    }
  };
  return {graph, props, view};
}

it('refuses unsupported dimensions, bindings and destinations at construction', () => {
  const {props, view} = makeViews();
  const reject = (changes: Partial<GPUDynamicSpatialPanelRegressionProps>, message: string) =>
    expect(() => new GPUDynamicSpatialPanelRegression({...props, ...changes, id: 'dynamic-test'}))
      .toThrow(`dynamic-test ${message}`);

  reject({periodCount: 17}, 'periodCount must be an integer in [1, 16]');
  reject({predictorCount: -1}, 'predictorCount must be an integer in [0, 4]');
  reject({instrumentCount: 2}, 'instrumentCount must be an integer in [3, 8]');
  reject({instrumentCount: 9}, 'instrumentCount must be an integer in [3, 8]');
  reject({weights: {...props.weights, offsets: view('uint32', 130)}}, 'entityCount * periodCount must be at most 512');
  reject({weights: {...props.weights, neighbors: view('uint32', 2049), weights: view('float32', 2049)}},
    'weights.neighbors length must be at most 2048');
  reject({weights: {...props.weights, weights: view('float32', 2)}},
    'weights.weights length must equal neighbors length');
  reject({weights: {...props.weights, status: {complete: view('uint32', 2)}}},
    'weights.status complete must contain one uint32 row');
  for (const field of ['converged', 'iterationLimitReached', 'unresolvedCount'] as const) {
    reject({weights: {...props.weights, status: {[field]: view('uint32', 1)}}},
      `weights.status.${field} must be omitted`);
  }
  reject({predictors: undefined}, 'predictors must be supplied exactly when predictorCount is positive');
  reject({predictorCount: 0}, 'predictors must be supplied exactly when predictorCount is positive');
  reject({response: view('float32', 11)}, 'response must have 12 rows');
  reject({predictors: view('float32', 11)}, 'predictors must have 12 rows');
  reject({instruments: view('float32', 47)}, 'instruments must have 48 rows');
  reject({instruments: view('uint32', 48) as unknown as GraphDataView<'float32'>},
    'instruments must be packed, uint32-aligned float32 GPU data');
  reject({output: {...props.output, coefficients: view('float32', 4)}},
    'output.coefficients must have 3 rows');
  reject({output: {...props.output, rowCount: view('uint32', 2)}}, 'output.rowCount must have 1 rows');
  for (const field of ['code', 'validity'] as const) {
    reject({output: {...props.output, status: {...props.output.status, [field]: view('uint32', 2)}}},
      `output.status.${field} must have 1 rows`);
  }
  const unsupported = {...props.output.status, complete: view('uint32', 1)};
  expect(() => new GPUDynamicSpatialPanelRegression({
    ...props, output: {...props.output, status: unsupported}
  })).toThrow(/dynamic-spatial-panel-regression.*output.status.complete/);
  reject({output: {...props.output, rowCount: props.weights.status!.complete!}},
    'outputs must not share buffers with inputs');
  reject({weights: {...props.weights, status: {invalidCount: props.output.status.code}}},
    'outputs must not share buffers with inputs');
  reject({weights: {...props.weights, distances: props.output.coefficients}},
    'outputs must not share buffers with inputs');
  reject({weights: {...props.weights, neighbors: view('uint32', 0)}},
    'weights.weights must have 0 rows');
  expect(() => new GPUDynamicSpatialPanelRegression({
    ...props, output: {...props.output, rowCount: props.output.status.code}
  })).toThrow(/dynamic-spatial-panel-regression.*overlap/);
});

it('captures dimensions and status views, with bounded fit and a separate equation dispatch', () => {
  const {graph, props, view} = makeViews();
  const originalComplete = props.weights.status!.complete;
  const originalCode = props.output.status.code;
  const contributor = new GPUDynamicSpatialPanelRegression(props);
  props.periodCount = 2;
  props.weights.status!.complete = view('uint32', 1);
  props.output.status.code = view('uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(4);
  const uses = nodes.flatMap(node => node.resources ?? []);
  expect(uses.some(use =>
    'buffer' in use && use.buffer === originalComplete && use.usage === 'storage-read'
  )).toBe(true);
  expect(uses.some(use =>
    'buffer' in use && use.buffer === originalCode && use.usage === 'storage-read-write'
  )).toBe(true);
  expect(uses.some(use => 'buffer' in use &&
    (use.buffer === props.weights.status!.complete || use.buffer === props.output.status.code)
  )).toBe(false);
  const sources = [...getParsedKernelSources(nodes).values()];
  expect(sources.some(source => source.includes('equation + 2u * ENTITY_COUNT'))).toBe(true);
  expect(sources.some(source => source.includes('EQUATION_COUNT: u32 = 6u'))).toBe(true);
  expect(sources.some(source => source.includes('factorPanelColumns'))).toBe(true);
  expect(sources.some(source => source.includes('factorDenseLU_3'))).toBe(true);
  expect(sources.every(source => getStorageBindingCount(source) <= 8)).toBe(true);
});

it('audits the expanded shader at the maximum row, edge and column counts', () => {
  const {graph, props, view} = makeViews();
  props.periodCount = 16;
  props.predictorCount = 4;
  props.instrumentCount = 8;
  props.response = view('float32', 512);
  props.predictors = view('float32', 512 * 4);
  props.instruments = view('float32', 512 * 8);
  props.weights.offsets = view('uint32', 33);
  props.weights.neighbors = view('uint32', 2048);
  props.weights.weights = view('float32', 2048);
  props.weights.status!.count = view('uint32', 1);
  props.weights.status!.invalidCount = view('uint32', 1);
  props.output.coefficients = view('float32', 6);
  const contributor = new GPUDynamicSpatialPanelRegression(props);
  const kernels = getParsedKernelSources(contributor.getCommandNodes(graph));
  for (const kernel of kernels.configurations) {
    expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
  }
});

it('checks graph-operation names before resolving any data', () => {
  for (const Operation of [GPUDynamicSpatialPanelRegressionOperation, CPUDynamicSpatialPanelRegressionOperation]) {
    const props = {...createDynamicPanelFixture().options, ...DYNAMIC_PANEL_OPERATION_NAMES};
    expect(() => new Operation({...props, instruments: ''}))
      .toThrow(/dynamic-spatial-panel-regression.*inputs.instruments.*non-empty/);
    expect(() => new Operation({...props, output: {...props.output, rowCount: props.response}}))
      .toThrow(/dynamic-spatial-panel-regression.*rowCount/);
    for (const field of ['code', 'validity'] as const) {
      const status: Partial<typeof props.output.status> = {...props.output.status};
      delete status[field];
      expect(() => new Operation({
        ...props,
        output: {...props.output, status: status as DynamicSpatialPanelRegressionOperationProps['output']['status']}
      })).toThrow(`dynamic-spatial-panel-regression outputs.${field}.value must be a non-empty graph value name`);
    }
  }
});

it('refuses producer stopping evidence across packed and graph forms', () => {
  const {input, options} = createDynamicPanelFixture();
  const packedStatus = {overflow: 0, iterationLimitReached: 1};
  const inheritedStatus = new (class {
    readonly overflow = 0;
    get iterationLimitReached() {
      return 1;
    }
  })();
  for (const status of [packedStatus, inheritedStatus]) {
    expect(() => computeDynamicSpatialPanelRegressionOnCPU({
      ...input, weights: {...input.weights, status}
    }, options)).toThrow(
      'dynamic-spatial-panel-regression weights.status.iterationLimitReached must be omitted'
    );
  }
  expect(computeDynamicSpatialPanelRegressionOnCPU({
    ...input, weights: {...input.weights, status: {overflow: 0}}
  }, options).code[0]).toBe(DYNAMIC_PANEL_STATUS.OK);

  const {props, view} = makeViews();
  const viewStatus = {overflow: view('uint32', 1), iterationLimitReached: view('uint32', 1)};
  expect(() => new GPUDynamicSpatialPanelRegression({
    ...props, weights: {...props.weights, status: viewStatus}
  })).toThrow(
    'dynamic-spatial-panel-regression weights.status.iterationLimitReached must be omitted'
  );
  const operationProps = {...options, ...DYNAMIC_PANEL_OPERATION_NAMES};
  const namedStatus = {overflow: 'overflow', iterationLimitReached: 'iteration-limit-reached'};
  for (const Operation of [GPUDynamicSpatialPanelRegressionOperation, CPUDynamicSpatialPanelRegressionOperation]) {
    expect(() => new Operation({
      ...operationProps, weights: {...operationProps.weights, status: namedStatus}
    })).toThrow(/dynamic-spatial-panel-regression weights.status.iterationLimitReached/);
  }
});

it('matches the hand solution at t=2 and the independent overidentified system at t=2–3', () => {
  const first = computeDynamicPanelFixtureOracle(3);
  expect(first.design).toEqual([[2, 8, 0], [-1, -0.5, 1], [3, 0, 2]]);
  expect(first.dependent).toEqual([3, 4, -1]);
  first.coefficients.forEach((value, column) => {
    expect(value).toBeCloseTo([-75 / 38, 33 / 38, 187 / 76][column], 12);
  });
  const pooled = computeDynamicPanelFixtureOracle(4);
  const expectedNormal = [[16, 20.5, 8], [20.5, 72.25, 5.5], [8, 5.5, 9.5]];
  pooled.normal.flat().forEach((value, index) => {
    expect(value).toBeCloseTo(expectedNormal.flat()[index], 12);
  });
  pooled.right.forEach((value, index) => expect(value).toBeCloseTo([3, 30, 8][index], 12));
  expect(Math.abs(pooled.coefficients[0] - first.coefficients[0])).toBeGreaterThan(0.1);
  for (const periodCount of [3, 4] as const) {
    const {input, options} = createDynamicPanelFixture(periodCount);
    const result = computeDynamicSpatialPanelRegressionOnCPU(input, options);
    const expected = computeDynamicPanelFixtureOracle(periodCount);
    expect(result.code[0]).toBe(DYNAMIC_PANEL_STATUS.OK);
    expect(result.validity[0]).toBe(1);
    expect(result.rowCount[0]).toBe((periodCount - 2) * 3);
    expect([...result.coefficients]).toEqual(expected.coefficients.map(Math.fround));
  }
  const {input, options} = createDynamicPanelFixture();
  const correlated = computeDynamicSpatialPanelRegressionOnCPU({
    ...input, instruments: makeCorrelatedDynamicPanelInstruments(input.instruments)
  }, options);
  expect(correlated.code[0]).toBe(DYNAMIC_PANEL_STATUS.OK);
  expect([...correlated.coefficients]).toEqual(pooled.coefficients.map(Math.fround));
});

it('distinguishes short panels, deficient instruments, unidentified regressors and invalid data', () => {
  const short = createDynamicPanelFixture(2);
  const {input, options} = createDynamicPanelFixture();
  const cases = [
    [short.input, short.options, DYNAMIC_PANEL_STATUS.INSUFFICIENT_PERIODS, 0],
    [{...input, instruments: makeDuplicateDynamicPanelInstruments(input.instruments)},
      options, DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS, 6],
    [{...input, instruments: makeUnidentifiedDynamicPanelInstruments()}, options, DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED, 6],
    [{...input, weights: {...input.weights, offsets: Uint32Array.of(0, 1, 3, 2)}},
      options, DYNAMIC_PANEL_STATUS.INVALID_INPUT, 0],
    [{...input, weights: {...input.weights, status: {complete: 0}}},
      options, DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, 0],
    [{...input, weights: {...input.weights, status: {requiredCount: 3}}},
      options, DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, 0],
    [{...input, weights: {...input.weights, status: {count: 1}}},
      options, DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, 0],
    [{...input, weights: {...input.weights, status: {count: 3}}},
      options, DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, 0],
    [{...input, weights: {...input.weights, status: {invalidCount: 1}}},
      options, DYNAMIC_PANEL_STATUS.INPUT_INCOMPLETE, 0]
  ] as const;
  for (const [values, settings, code, rowCount] of cases) {
    const result = computeDynamicSpatialPanelRegressionOnCPU(values, settings);
    expect(result.code[0]).toBe(code);
    expect(result.rowCount[0]).toBe(rowCount);
    expect(result.validity[0]).toBe(0);
    expect([...result.coefficients].every(Number.isNaN)).toBe(true);
  }
});

it('rejects exact dependencies in either matrix and accepts both all-island layouts', () => {
  const cases = [
    [createPanelRankCounterexample('design'), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED],
    [createPanelRankCounterexample('instruments'), DYNAMIC_PANEL_STATUS.RANK_DEFICIENT_INSTRUMENTS],
    [createAllIslandDynamicPanelFixture(false), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED],
    [createAllIslandDynamicPanelFixture(true), DYNAMIC_PANEL_STATUS.UNDERIDENTIFIED]
  ] as const;
  for (const [{input, options}, code] of cases) {
    const result = computeDynamicSpatialPanelRegressionOnCPU(input, options);
    expect(result.code[0]).toBe(code);
    expect(result.rowCount[0]).toBe(3);
    expect(result.validity[0]).toBe(0);
    expect([...result.coefficients].every(Number.isNaN)).toBe(true);
  }
});

it('fits a host panel with five predictors and nine explicit instruments', () => {
  const entityCount = 9;
  const response = new Float32Array(3 * entityCount);
  response.set([0.5, 0.5, -0.25], entityCount);
  response.set([1.5, 1.5, -0.25], 2 * entityCount);
  const predictors = new Float32Array(3 * entityCount * 5);
  const instruments = new Float32Array(3 * entityCount * 9);
  for (let column = 0; column < 5; column++) {
    predictors[(2 * entityCount + 3 + column) * 5 + column] = 1;
  }
  for (let entity = 0; entity < entityCount; entity++) {
    instruments[(2 * entityCount + entity) * 9 + entity] = 1;
  }
  const result = computeDynamicSpatialPanelRegressionOnCPU({
    response, predictors, instruments,
    weights: {
      offsets: Uint32Array.of(0, 0, 0, 1, 1, 1, 1, 1, 1, 1),
      neighbors: Uint32Array.of(0),
      weights: Float32Array.of(1)
    }
  }, {periodCount: 3, predictorCount: 5, instrumentCount: 9});
  // Δy = (1,1,0,...) = 2(0.5,0.5,-0.25,...) + 0.5(0,0,1,...).
  expect(result.code[0]).toBe(DYNAMIC_PANEL_STATUS.OK);
  expect(result.rowCount[0]).toBe(9);
  result.coefficients.forEach((value, column) => {
    expect(value).toBeCloseTo([2, 0.5, 0, 0, 0, 0, 0][column], 6);
  });
});
