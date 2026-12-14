// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer, Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getGPUCoregionalizationFitParameterValues} from '../../../src/dataframe-analysis/pair-statistics/coregionalization-parameters';
import {GPUCoregionalizationFit} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit';
import {
  GPUCoregionalizationFitOperation,
  type CoregionalizationFitOperationProps
} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit-operation';
import {
  GPULocalKriging,
  type GPULocalKrigingProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {
  GPULocalKrigingOperation,
  type LocalKrigingOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging-operation';
import {getGPULocalKrigingParameterValues} from '../../../src/gpu-spatial-analysis/spatial-interpolation/prediction-covariance';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphRows} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  getCokrigingFitFixture,
  getCokrigingFixture,
  getIllConditionedCokrigingFixture,
  getLegacyCokrigingFixture,
  orderCokrigingObservations,
  solveCokrigingOnCPU,
  type CokrigingOracleInput
} from './extended-local-cokriging-oracle';

type SuppliedFixture = ReturnType<typeof getCokrigingFixture>;

function packPredictionInputs({observations, supports}: CokrigingOracleInput) {
  return {
    positions: {
      format: 'float32x2' as const,
      values: Float32Array.from(observations.flatMap(row => row.position))
    },
    observations: {
      format: 'float32x4' as const,
      values: Float32Array.from(
        observations.flatMap(row => [row.value, row.error, row.variable, 1])
      )
    },
    supports: {
      format: 'float32x4' as const,
      values: Float32Array.from(supports.flatMap(row => [...row.position, row.weight, 0]))
    }
  };
}

function createReplayViews(device: Device, fixture: CokrigingOracleInput) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ): {view: GraphDataView<Format>; buffer: Buffer} => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    const components = format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1;
    return {
      view: importGraphBuffer(graph, name, buffer, format, values.length / components),
      buffer
    };
  };
  const packed = packPredictionInputs(fixture);
  const neighborCount = fixture.observations.length;
  const outputValues = createOutputBuffer(device, 4);
  const outputStatus = createOutputBuffer(device, 1);
  const outputWeights = createOutputBuffer(device, neighborCount);
  buffers.push(outputValues, outputStatus, outputWeights);
  return {
    graph,
    input,
    ports: {
      positions: input('positions', packed.positions.format, packed.positions.values).view,
      observations: input('observations', packed.observations.format, packed.observations.values)
        .view,
      supports: input('supports', packed.supports.format, packed.supports.values).view,
      output: {
        values: importGraphBuffer(graph, 'prediction', outputValues, 'float32x4', 1),
        status: importGraphBuffer(graph, 'prediction-status', outputStatus, 'uint32', 1),
        weights: importGraphBuffer(
          graph,
          'prediction-weights',
          outputWeights,
          'float32',
          neighborCount
        )
      }
    },
    async read() {
      return {
        values: await readFloat32(outputValues, 4),
        statuses: await readUint32(outputStatus, 1),
        weights: await readFloat32(outputWeights, neighborCount)
      };
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function getPredictionProps(
  fixture: CokrigingOracleInput,
  options: Pick<LocalKrigingOperationProps, 'layout' | 'solver' | 'coKrigingMean'>
): LocalKrigingOperationProps {
  return {
    ...options,
    mode: 'co-kriging',
    variableCount: fixture.variableCount,
    covarianceStructureCount: fixture.structures.length,
    targetVariable: fixture.targetVariable,
    means: fixture.means,
    neighborCount: fixture.observations.length,
    supportCount: fixture.supports.length,
    queryCount: 1,
    positions: 'positions',
    observations: 'observations',
    supports: 'supports',
    output: {values: 'prediction', status: 'predictionStatus', weights: 'predictionWeights'}
  };
}

function expectPrediction(
  values: OperationGraphRows | readonly number[],
  statuses: OperationGraphRows | readonly number[],
  weights: OperationGraphRows | readonly number[],
  fixture: CokrigingOracleInput,
  tolerance = 3e-5
) {
  const observations = orderCokrigingObservations(fixture.observations, fixture.supports);
  const expected = solveCokrigingOnCPU({...fixture, observations});
  expect(Array.from(statuses)).toEqual([expected.status]);
  if (expected.status !== 0) {
    expect(Number.isNaN(values[0])).toBe(true);
    expect(Number.isNaN(values[1])).toBe(true);
    expect(values[3]).toBe(0);
    expect(weights.every(value => value === 0)).toBe(true);
    return;
  }
  // Absolute tolerance covers the float32 factorization and block quadrature on this scale.
  expect(Math.abs(values[0] - expected.prediction)).toBeLessThan(tolerance);
  expect(Math.abs(values[1] - expected.variance)).toBeLessThan(tolerance);
  expect(Number.isFinite(values[2]) && values[2] > 0).toBe(true);
  expect(values[3]).toBe(observations.length);
  expect(weights).toHaveLength(expected.weights.length);
  expected.weights.forEach((weight, index) =>
    expect(Math.abs(weights[index] - weight)).toBeLessThan(tolerance)
  );
}

async function runPackedPrediction(
  device: Device,
  fixture: SuppliedFixture,
  options: Pick<GPULocalKrigingProps, 'layout' | 'solver' | 'coKrigingMean'>
) {
  const props = getPredictionProps(fixture, options);
  const parameters = getGPULocalKrigingParameterValues({
    layout: options.layout,
    variableCount: fixture.variableCount,
    coregionalizationModels: fixture.structures
  });
  return runOperationGraph(device, {
    inputs: {...packPredictionInputs(fixture), model: {format: 'float32', values: parameters}},
    operations: [new GPULocalKrigingOperation({...props, parameters: 'model'})],
    outputs: ['prediction', 'predictionStatus', 'predictionWeights']
  });
}

function getOutputWords(values: OperationGraphRows): Uint32Array {
  return new Uint32Array(values.buffer, values.byteOffset, values.length);
}

it.each([
  ['known', 'private'],
  ['ordinary', 'private'],
  ['ordinary', 'tiled']
] as const)('predicts with eight variables and eight structures (%s means, %s solve)', async (coKrigingMean, solver) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCokrigingFixture();
  const result = await runPackedPrediction(device, fixture, {
    layout: 'extended',
    coKrigingMean,
    solver
  });
  expect(result['predictionStatus']).toEqual(Uint32Array.of(0));
  expectPrediction(result['prediction'], result['predictionStatus'], result['predictionWeights'], {
    ...fixture,
    ordinary: coKrigingMean === 'ordinary'
  });
  // An omitted eighth structure changes the block variance.
  const smaller = solveCokrigingOnCPU({
    ...fixture,
    ordinary: coKrigingMean === 'ordinary',
    structures: fixture.structures.slice(0, -1)
  });
  expect(smaller.status).toBe(0);
  expect(Math.abs(result['prediction'][1] - smaller.variance)).toBeGreaterThan(1e-3);
});

it.each([
  'duplicate',
  'missing-target'
] as const)('publishes the dense oracle singular status for %s', async kind => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCokrigingFixture();
  const last = {...fixture.observations[15], error: 0};
  const observations =
    kind === 'duplicate'
      ? [...fixture.observations.slice(0, -2), last, {...last, value: -3}]
      : fixture.observations.filter(row => row.variable !== fixture.targetVariable);
  const scene = {...fixture, observations};
  const expected = solveCokrigingOnCPU({...scene, ordinary: true});
  expect(expected.status).toBe(2);
  const result = await runPackedPrediction(device, scene, {
    layout: 'extended',
    coKrigingMean: 'ordinary'
  });
  expectPrediction(result['prediction'], result['predictionStatus'], result['predictionWeights'], {
    ...scene,
    ordinary: true
  });
});

it('drops absent secondary constraints while retaining the eighth variable constraint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCokrigingFixture();
  const scene = {
    ...fixture,
    observations: fixture.observations.filter(row => row.variable !== 3 && row.variable !== 6)
  };
  const result = await runPackedPrediction(device, scene, {
    layout: 'extended',
    coKrigingMean: 'ordinary'
  });
  expect(result['predictionStatus']).toEqual(Uint32Array.of(0));
  expectPrediction(result['prediction'], result['predictionStatus'], result['predictionWeights'], {
    ...scene,
    ordinary: true
  });
});

it('keeps all four-by-four prediction and weight words bit-identical with the default solver', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCokrigingFixture(4, 4);
  const standard = await runPackedPrediction(device, fixture, {coKrigingMean: 'ordinary'});
  const extended = await runPackedPrediction(device, fixture, {
    layout: 'extended',
    coKrigingMean: 'ordinary'
  });
  expect(standard['predictionStatus']).toEqual(Uint32Array.of(0));
  for (const output of ['prediction', 'predictionWeights']) {
    expect(getOutputWords(standard[output])).toEqual(getOutputWords(extended[output]));
  }
  expect(standard['predictionStatus']).toEqual(extended['predictionStatus']);
});

it('matches the independent default-layout output words at an exact dyadic solution', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getLegacyCokrigingFixture();
  const result = await runPackedPrediction(device, fixture, {});
  expect(result['predictionStatus']).toEqual(Uint32Array.of(0));
  expect(getOutputWords(result['prediction'])).toEqual(getOutputWords(fixture.legacyValues));
  expect(getOutputWords(result['predictionWeights'])).toEqual(
    getOutputWords(fixture.legacyWeights)
  );
});

it('rejects a fractional model code, overflowing total sill and infinite range on packed-parameter replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getLegacyCokrigingFixture();
  const replay = createReplayViews(device, fixture);
  const {graph, input, ports} = replay;
  try {
    const packed = input('model', 'float32', fixture.legacyParameters);
    graph.add(
      new GPULocalKriging({
        ...ports,
        layout: 'extended',
        mode: 'co-kriging',
        variableCount: 4,
        covarianceStructureCount: 4,
        targetVariable: 3,
        neighborCount: 1,
        means: fixture.means,
        parameters: packed.view
      })
    );
    const fractionalCode = fixture.legacyParameters.slice();
    fractionalCode[4] = 0.5;
    const overflowingSill = fixture.legacyParameters.slice();
    overflowingSill.set([2e38, 2e38], 5);
    const infiniteRange = fixture.legacyParameters.slice();
    infiniteRange[19] = Infinity; // Range of the fourth structure, which supplies the target variance.
    const compiled = graph.compile();
    try {
      for (const parameters of [
        fixture.legacyParameters,
        fractionalCode,
        fixture.legacyParameters,
        overflowingSill,
        fixture.legacyParameters,
        infiniteRange,
        fixture.legacyParameters
      ]) {
        packed.buffer.write(parameters);
        submitGraph(device, compiled, undefined);
        const {values, statuses, weights} = await replay.read();
        if (parameters === fixture.legacyParameters) {
          expect(statuses).toEqual([0]);
          expect(values).toEqual(Array.from(fixture.legacyValues));
          expect(weights).toEqual([0.5]);
        } else {
          expect(statuses).toEqual([1]);
          expect(Number.isNaN(values[0]) && Number.isNaN(values[1])).toBe(true);
          expect(values.slice(2)).toEqual([0, 0]);
          expect(weights).toEqual([0]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    replay.destroy();
  }
});

it('flags a solvable system below the GPU pivot-ratio floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getIllConditionedCokrigingFixture();
  const expected = solveCokrigingOnCPU(fixture);
  expect(expected.status).toBe(0);
  expect(expected.prediction).toBeCloseTo(4, 4);
  // Unit process covariance gives second pivot 1 + e - 1 / (1 + e), about 2e-5.
  // On this symmetric system the relative pivot remains below 1e-4 after equilibration.
  const result = await runPackedPrediction(device, fixture, {layout: 'extended'});
  expect(result['predictionStatus']).toEqual(Uint32Array.of(2));
  expect(Number.isNaN(result['prediction'][0]) && Number.isNaN(result['prediction'][1])).toBe(true);
  expect(result['prediction'][3]).toBe(0);
  expect(result['predictionWeights']).toEqual(Float32Array.of(0, 0));
});

it.each([
  32, 0
])('consumes a live extended fit through named operations with a %i-sweep budget', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = getCokrigingFitFixture();
  const fit: CoregionalizationFitOperationProps = {
    layout: 'extended',
    variableCount: 8,
    structureCount: 8,
    maximumIterations,
    distances: 'distances',
    semivariances: 'semivariances',
    pairCounts: 'pairCounts',
    parameters: 'models',
    output: {
      matrices: 'fitMatrices',
      loadings: 'fitLoadings',
      diagnostics: 'fitDiagnostics',
      status: {
        validity: 'fitValidity',
        converged: 'fitConverged',
        iterationCount: 'fitIterations',
        iterationLimitReached: 'fitLimit',
        invalidCount: 'fitInvalid'
      }
    }
  };
  const result = await runOperationGraph(device, {
    inputs: {
      ...packPredictionInputs(fixture),
      distances: {format: 'float32', values: fixture.distances},
      semivariances: {format: 'float32', values: fixture.semivariances},
      pairCounts: {format: 'uint32', values: fixture.pairCounts},
      models: {
        format: 'float32',
        values: getGPUCoregionalizationFitParameterValues(
          fixture.structures,
          1e-5,
          undefined,
          'extended'
        )
      }
    },
    operations: [
      new GPUCoregionalizationFitOperation(fit),
      new GPULocalKrigingOperation({
        ...getPredictionProps(fixture, {layout: 'extended', coKrigingMean: 'ordinary'}),
        variableCount: undefined,
        covarianceStructureCount: undefined,
        coregionalizationFit: fit
      })
    ],
    outputs: [
      'fitValidity',
      'fitConverged',
      'fitLimit',
      'prediction',
      'predictionStatus',
      'predictionWeights'
    ]
  });
  expect(result['fitValidity']).toEqual(Uint32Array.of(1));
  expect(result['fitConverged']).toEqual(Uint32Array.of(Number(maximumIterations > 0)));
  expect(result['fitLimit']).toEqual(Uint32Array.of(Number(maximumIterations === 0)));
  if (maximumIterations > 0) {
    expectPrediction(
      result['prediction'],
      result['predictionStatus'],
      result['predictionWeights'],
      {...fixture, ordinary: true},
      3e-4
    );
  } else {
    expect(result['predictionStatus']).toEqual(Uint32Array.of(1));
    expect(Number.isNaN(result['prediction'][0])).toBe(true);
    expect(Number.isNaN(result['prediction'][1])).toBe(true);
    expect(result['predictionWeights'].every(weight => weight === 0)).toBe(true);
  }
});

it('replays a six-variable, eight-structure fit with a new family and signed cross coefficient', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const first = getCokrigingFitFixture(6);
  const second = getCokrigingFitFixture(6, 'exponential');
  const {targetVariable, variableCount} = first;
  const observations: CokrigingOracleInput['observations'] = [
    {position: [0, 0], value: 10, variable: 0, error: 0.25},
    {position: [1, 0], value: 6, variable: targetVariable, error: 0.25}
  ];
  const supports: CokrigingOracleInput['supports'] = [
    {position: [0.5, 0], weight: 1},
    {position: [0.75, 0], weight: 3}
  ];
  const initial = {...first, observations, supports};
  const changed = {...second, observations, supports};
  const initialExpected = solveCokrigingOnCPU(initial);
  const changedExpected = solveCokrigingOnCPU(changed);
  expect(Math.abs(initialExpected.prediction - changedExpected.prediction)).toBeGreaterThan(0.1);
  expect(Math.abs(initialExpected.variance - changedExpected.variance)).toBeGreaterThan(0.01);
  const staleMatrices = solveCokrigingOnCPU({
    ...changed,
    structures: changed.structures.map((structure, index) => ({
      ...structure,
      matrix: initial.structures[index].matrix
    }))
  });
  const sphericalOnly = solveCokrigingOnCPU({
    ...changed,
    structures: changed.structures.map(structure => ({...structure, model: 'spherical' as const}))
  });
  expect(Math.abs(changedExpected.prediction - staleMatrices.prediction)).toBeGreaterThan(0.1);
  expect(Math.abs(changedExpected.prediction - sphericalOnly.prediction)).toBeGreaterThan(0.1);
  const replay = createReplayViews(device, initial);
  const {graph, input, ports} = replay;
  const structureCount = initial.structures.length;
  const matrixLength = structureCount * variableCount ** 2;
  const packModel = (frame: typeof initial) =>
    getGPUCoregionalizationFitParameterValues(frame.structures, 1e-5, undefined, 'extended');
  try {
    const pairCounts = input('counts', 'uint32', initial.pairCounts);
    const semivariances = input('semivariances', 'float32', initial.semivariances);
    const parameters = input('fit-models', 'float32', packModel(initial));
    const fit = new GPUCoregionalizationFit({
      layout: 'extended',
      variableCount,
      structureCount,
      maximumIterations: 32,
      distances: input('lags', 'float32', initial.distances).view,
      semivariances: semivariances.view,
      pairCounts: pairCounts.view,
      parameters: parameters.view,
      output: {
        matrices: createTransientView(graph, 'matrices', 'float32', matrixLength),
        loadings: createTransientView(graph, 'loadings', 'float32', matrixLength),
        diagnostics: createTransientView(graph, 'fit-diagnostics', 'float32x4', 1),
        status: {
          validity: createTransientView(graph, 'fit-validity', 'uint32', 1),
          converged: createTransientView(graph, 'fit-converged', 'uint32', 1),
          iterationCount: createTransientView(graph, 'fit-iterations', 'uint32', 1),
          iterationLimitReached: createTransientView(graph, 'fit-limit', 'uint32', 1),
          invalidCount: createTransientView(graph, 'fit-invalid', 'uint32', 1)
        }
      }
    });
    graph.add(fit);
    graph.add(
      new GPULocalKriging({
        ...ports,
        layout: 'extended',
        mode: 'co-kriging',
        targetVariable,
        means: initial.means,
        neighborCount: 2,
        supportCount: 2,
        solver: 'tiled',
        // CSR plus weights forces the tiled solver to pack observations and fit parameters together.
        neighborhoods: input('neighbors', 'uint32', Uint32Array.of(1, 0)).view,
        neighborhoodOffsets: input('neighbor-offsets', 'uint32', Uint32Array.of(0, 2)).view,
        coregionalizationFit: fit.props
      })
    );
    const compiled = graph.compile();
    try {
      for (const frame of [initial, undefined, changed]) {
        pairCounts.buffer.write(frame?.pairCounts ?? Uint32Array.of(0, 0));
        if (frame) {
          semivariances.buffer.write(frame.semivariances);
          parameters.buffer.write(packModel(frame));
        }
        submitGraph(device, compiled, undefined);
        const {values, statuses, weights} = await replay.read();
        if (frame) {
          expectPrediction(values, statuses, weights, frame, 3e-4);
        } else {
          expect(statuses).toEqual([1]);
          expect(Number.isNaN(values[0]) && Number.isNaN(values[1])).toBe(true);
          expect(values.slice(2)).toEqual([0, 0]);
          expect(weights).toEqual([0, 0]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    replay.destroy();
  }
});
