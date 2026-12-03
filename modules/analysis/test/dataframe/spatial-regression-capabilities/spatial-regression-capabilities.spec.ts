// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPULocalRegressionPrediction,
  GPUSpatialLaggedRegression,
  type GPUSpatialLaggedRegressionModel
} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/index';
import {GPUGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-geographically-weighted-regression';
import {getGPUGeographicallyWeightedRegressionParameterValues} from '../../../src/gpu-spatial-analysis/spatial-regression/geographically-weighted-regression-parameters';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-regression/ordinary-least-squares-parameters';
import {GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-regression/spatial-maximum-likelihood-parameters';
import {fitOrdinaryLeastSquaresOnCPU} from '../../gpu-spatial-analysis/spatial-regression/ordinary-least-squares-oracle';
import {
  fitSpatialErrorMaximumLikelihoodOnCPU,
  fitSpatialLagMaximumLikelihoodOnCPU
} from '../../reference/spatial-maximum-likelihood-cpu';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createLaggedRegressionScene,
  fitMultiscaleSweepsOnCPU,
  lagDesignOnCPU,
  predictSingleScaleOnCPU
} from './spatial-regression-capabilities-oracle';

async function createFixture() {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  return {
    graph,
    input<Format extends 'float32' | 'float32x2' | 'uint32'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array
    ) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
    },
    output<Format extends 'float32' | 'uint32'>(name: string, format: Format, length: number) {
      const buffer = createOutputBuffer(device, length);
      buffers.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
    },
    submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      buffers.forEach(buffer => buffer.destroy());
    }
  };
}

function pointPairs(positions: readonly number[]) {
  return Float32Array.from(positions.flatMap(position => [position, 0]));
}

function expectNumbers(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < actual.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index], `index ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `index ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `index ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

it('takes the GWR bandwidth from the fit and predicts from training-only neighbors at new locations', async () => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const locations = [0, 1, 2, 3, 4, 5];
    const values = [0, 1, 2, 3, 4, 5];
    const responses = [1, 4, 6, 13, 20, 29];
    const positions = input('positions', 'float32x2', pointPairs([...locations, 1.25]));
    const predictors = input('predictors', 'float32', Float32Array.from([...values, 999]));
    const response = input('response', 'float32', Float32Array.from([...responses, -1000]));
    const mask = input('mask', 'uint32', Uint32Array.of(1, 1, 1, 1, 1, 1, 0));
    const parameters = input(
      'parameters',
      'float32',
      getGPUGeographicallyWeightedRegressionParameterValues(
        {
          kernel: 'bisquare',
          bandwidths: [0.25, 3.25]
        },
        2
      )
    );
    const queryPositions = input('query-positions', 'float32x2', pointPairs([1.25, 3.5, 30, 2.5]));
    const queryPredictors = input('query-predictors', 'float32', Float32Array.of(2.5, -1, 5, NaN));
    const selected = output('selected', 'float32', 2);
    const coefficients = output('coefficients', 'float32', 14);
    graph.add(
      new GPUGeographicallyWeightedRegression({
        positions: positions.view,
        predictors: predictors.view,
        response: response.view,
        mask: mask.view,
        predictorCount: 1,
        parameters: parameters.view,
        maximumBandwidthCount: 2,
        refinement: false,
        indexGridSize: false,
        output: {coefficients: coefficients.view, selectedBandwidth: selected.view}
      })
    );
    const predicted = output('predictions', 'float32', 4);
    const validityAndLimit = output('validity-and-limit', 'uint32', 5);
    const validity = graph.createDataView(validityAndLimit.view.buffer, {
      format: 'uint32',
      length: 4
    });
    const limit = graph.createDataView(validityAndLimit.view.buffer, {
      format: 'uint32',
      byteOffset: 16,
      length: 1
    });
    validityAndLimit.buffer.write(Uint32Array.of(9), 16);
    graph.add(
      new GPULocalRegressionPrediction({
        positions: positions.view,
        predictors: predictors.view,
        predictorCount: 1,
        queryPositions: queryPositions.view,
        queryPredictors: queryPredictors.view,
        model: {
          kind: 'gwr',
          response: response.view,
          mask: mask.view,
          parameters: parameters.view,
          selectedBandwidth: selected.view
        },
        output: {predictions: predicted.view, validity, status: {iterationLimitReached: limit}}
      })
    );
    fixture.submit();
    expect(await readFloat32(selected.buffer)).toEqual([1, 3.25]);
    expect(await readUint32(validityAndLimit.buffer)).toEqual([1, 1, 0, 0, 0]);
    expectNumbers(
      await readFloat32(predicted.buffer),
      [
        predictSingleScaleOnCPU(locations, values, responses, 1.25, 2.5, 3.25, 'bisquare'),
        predictSingleScaleOnCPU(locations, values, responses, 3.5, -1, 3.25, 'bisquare'),
        NaN,
        NaN
      ],
      3e-4
    );

    // Change both the kernel and bandwidth mode on the compiled graph. A masked observation at
    // the query position must not move the adaptive fourth-nearest distance.
    parameters.buffer.write(
      getGPUGeographicallyWeightedRegressionParameterValues(
        {
          kernel: 'gaussian',
          bandwidthMode: 'adaptive',
          bandwidths: [0, 4]
        },
        2
      )
    );
    fixture.submit();
    const actual = await readFloat32(predicted.buffer);
    const [first, second] = [1.25, 3.5].map((position, index) => {
      const distances = locations
        .map(training => Math.abs(training - position))
        .sort((left, right) => left - right);
      return predictSingleScaleOnCPU(
        locations,
        values,
        responses,
        position,
        [2.5, -1][index],
        distances[3] * 1.00001,
        'gaussian'
      );
    });
    expectNumbers(actual.slice(0, 2), [first, second], 4e-4);
    expect((await readUint32(validityAndLimit.buffer)).slice(0, 2)).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    indexGridSize: false as const,
    tolerance: 1e-12,
    maximumIterations: 2,
    exhausted: 1,
    expectedSweeps: 2
  },
  {
    indexGridSize: [4, 2] as const,
    tolerance: 1e6,
    maximumIterations: 3,
    exhausted: 0,
    expectedSweeps: 1
  }
])('extends the last MGWR component updates with grid $indexGridSize', async ({
  indexGridSize,
  tolerance,
  maximumIterations,
  exhausted,
  expectedSweeps
}) => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const locations = [0, 1, 2, 3, 4, 5];
    const values = [0, 1, 2, 3, 4, 5];
    const responses = [3, 1, 2, 6, 4, 9];
    const bandwidth = [0.9, 1.8] as const;
    const positions = input('positions', 'float32x2', pointPairs([...locations, 6]));
    const predictors = input('predictors', 'float32', Float32Array.from([...values, 10]));
    const response = input('response', 'float32', Float32Array.from([...responses, 900]));
    const mask = input('mask', 'uint32', Uint32Array.of(1, 1, 1, 1, 1, 1, 0));
    const parameters = input('parameters', 'float32', Float32Array.of(tolerance, ...bandwidth));
    const queryPositions = input('query-positions', 'float32x2', pointPairs([1.25, 4.25]));
    const queryPredictors = input('query-predictors', 'float32', Float32Array.of(4, -1));
    const selected = output('selected-bandwidths', 'float32', 2);
    const partial = output('partial-responses', 'float32', 14);
    const coefficients = output('coefficients', 'float32', 14);
    const fitted = output('fitted', 'float32', 7);
    const codes = output('codes', 'uint32', 7);
    const iterations = output('iterations', 'uint32', 1);
    const controls = output('control-coefficients', 'float32', 14);
    const controlFitted = output('control-fitted', 'float32', 7);
    const controlCodes = output('control-codes', 'uint32', 7);
    const controlIterations = output('control-iterations', 'uint32', 1);
    // An explicit cutoff keeps Gaussian grid traversal enabled while covering every training row.
    const gaussianCutoff = indexGridSize ? 10 : undefined;
    const fitInputs = {
      positions: positions.view,
      predictors: predictors.view,
      response: response.view,
      mask: mask.view,
      predictorCount: 1,
      parameters: parameters.view,
      maximumIterations,
      indexGridSize,
      gaussianCutoff
    };
    graph.add(
      new GPUMultiscaleGeographicallyWeightedRegression({
        ...fitInputs,
        output: {
          coefficients: coefficients.view,
          fitted: fitted.view,
          selectedBandwidths: selected.view,
          status: {codes: codes.view, iterationCount: iterations.view},
          partialResponses: partial.view
        }
      })
    );
    graph.add(
      new GPUMultiscaleGeographicallyWeightedRegression({
        ...fitInputs,
        id: 'control-mgwr',
        output: {
          coefficients: controls.view,
          fitted: controlFitted.view,
          status: {codes: controlCodes.view, iterationCount: controlIterations.view}
        }
      })
    );
    const predicted = output('predictions', 'float32', 2);
    const validity = output('validity', 'uint32', 2);
    const limit = output('iteration-limit', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    graph.add(
      new GPULocalRegressionPrediction({
        positions: positions.view,
        predictors: predictors.view,
        predictorCount: 1,
        gaussianCutoff,
        queryPositions: queryPositions.view,
        queryPredictors: queryPredictors.view,
        model: {
          kind: 'mgwr',
          selectedBandwidths: selected.view,
          partialResponses: partial.view,
          codes: codes.view
        },
        output: {
          predictions: predicted.view,
          validity: validity.view,
          status: {
            iterationLimitReached: limit.view,
            approximation: approximation.view
          }
        }
      })
    );
    fixture.submit();
    const reference = fitMultiscaleSweepsOnCPU(
      locations,
      values,
      responses,
      bandwidth,
      expectedSweeps
    );
    if (expectedSweeps === 2) {
      const first = fitMultiscaleSweepsOnCPU(locations, values, responses, bandwidth, 1);
      for (const column of [0, 1]) {
        expect(
          reference.partialResponses.some(
            (value, index) =>
              index % 2 === column && Math.abs(value - first.partialResponses[index]) > 1e-3
          )
        ).toBe(true);
      }
    }
    expect(await readUint32(iterations.buffer)).toEqual([expectedSweeps]);
    expect(await readUint32(codes.buffer)).toEqual([...new Array(6).fill(exhausted ? 3 : 0), 1]);
    expect(await readUint32(validity.buffer)).toEqual([1, 1]);
    expect(await readUint32(limit.buffer)).toEqual([exhausted]);
    expect(await readUint32(approximation.buffer)).toEqual([indexGridSize ? 1 : 0]);
    expect(await readUint32(coefficients.buffer)).toEqual(await readUint32(controls.buffer));
    expect(await readUint32(fitted.buffer)).toEqual(await readUint32(controlFitted.buffer));
    expect(await readUint32(codes.buffer)).toEqual(await readUint32(controlCodes.buffer));
    expect(await readUint32(iterations.buffer)).toEqual(await readUint32(controlIterations.buffer));
    expectNumbers(
      await readFloat32(partial.buffer),
      [...reference.partialResponses, NaN, NaN],
      2e-4
    );
    expectNumbers(
      await readFloat32(predicted.buffer),
      [reference.predict(1.25, 4), reference.predict(4.25, -1)],
      4e-4
    );

    // A failed fit rewrites partials and validity on the same compiled graph.
    parameters.buffer.write(Float32Array.of(1e-12, 0, 1.8));
    fixture.submit();
    expect(await readFloat32(partial.buffer)).toEqual(new Array(14).fill(NaN));
    expect(await readFloat32(predicted.buffer)).toEqual([NaN, NaN]);
    expect(await readUint32(validity.buffer)).toEqual([0, 0]);
    expect(await readUint32(limit.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'slx',
  'durbin',
  'sdem'
] as const)('matches CPU lag design and regression for %s', async kind => {
  const fixture = await createFixture();
  try {
    const {graph, input, output} = fixture;
    const scene = createLaggedRegressionScene(kind === 'slx');
    const predictorCount = kind === 'slx' ? 2 : 1;
    const values = kind === 'slx' ? scene.predictorColumns : scene.first;
    const laggedPredictorColumns = kind === 'slx' ? [1, 0] : [0];
    const lag = lagDesignOnCPU(scene.weights, values, predictorCount);
    const design = scene.first.flatMap((_, row) => [
      ...values.slice(row * predictorCount, (row + 1) * predictorCount),
      ...laggedPredictorColumns.map(column => lag[row * predictorCount + column])
    ]);
    const designColumnCount = predictorCount + laggedPredictorColumns.length;
    const overflow = input('weights-overflow', 'uint32', Uint32Array.of(0));
    const weights = {
      offsets: input('offsets', 'uint32', scene.csr.offsets).view,
      neighbors: input('neighbors', 'uint32', scene.csr.neighbors).view,
      weights: input('weights', 'float32', scene.csr.weights).view,
      status: {overflow: overflow.view}
    };
    const predictors = input('predictors', 'float32', Float32Array.from(values));
    const response = input('response', 'float32', scene.response);
    const lags = output('lags', 'float32', lag.length);
    const augmented = output('design', 'float32', design.length);
    const coefficients = output('coefficients', 'float32', designColumnCount + 1);
    const table = output('table', 'float32', (designColumnCount + 2) * 4);
    const status = output('solver-code', 'uint32', 1);
    const maximumPower = 64;
    const model: GPUSpatialLaggedRegressionModel =
      kind === 'slx'
        ? {
            kind,
            output: {
              coefficients: coefficients.view,
              standardErrors: output('standard-errors', 'float32', designColumnCount + 1).view,
              tStatistics: output('t-statistics', 'float32', designColumnCount + 1).view,
              summary: output('ols-summary', 'float32', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH)
                .view,
              status: {code: status.view}
            }
          }
        : {
            kind,
            maximumPower,
            traceMode: 'exact',
            output: {
              table: table.view,
              summary: output(
                'ml-summary',
                'float32',
                GPU_SPATIAL_MAXIMUM_LIKELIHOOD_SUMMARY_LENGTH
              ).view,
              status: {code: status.view}
            }
          };
    graph.add(
      new GPUSpatialLaggedRegression({
        weights,
        predictorCount,
        laggedPredictorColumns,
        model,
        predictors: predictors.view,
        response: response.view,
        output: {laggedPredictors: lags.view, design: augmented.view}
      })
    );
    fixture.submit();
    if (kind === 'slx') expect((await readFloat32(lags.buffer)).slice(0, 2)).toEqual([1.25, -2.5]);
    expectNumbers(await readFloat32(lags.buffer), lag, 0);
    expectNumbers(await readFloat32(augmented.buffer), design, 0);
    expect(await readUint32(status.buffer)).toEqual([0]);
    if (kind === 'slx') {
      const reference = fitOrdinaryLeastSquaresOnCPU({
        predictors: Float32Array.from(design),
        response: scene.response,
        predictorCount: designColumnCount
      });
      expect(reference.status).toBe(0);
      expectNumbers(await readFloat32(coefficients.buffer), reference.coefficients, 3e-4);
    } else {
      const cpu =
        kind === 'durbin'
          ? fitSpatialLagMaximumLikelihoodOnCPU
          : fitSpatialErrorMaximumLikelihoodOnCPU;
      const reference = cpu(scene.csr, design, scene.response, designColumnCount, {maximumPower});
      expect(reference).not.toBeNull();
      const estimates = (await readFloat32(table.buffer)).filter((_, index) => index % 4 === 0);
      expectNumbers(estimates, reference!.coefficients, 1e-2);
    }

    overflow.buffer.write(Uint32Array.of(1));
    fixture.submit();
    expect(await readFloat32(lags.buffer)).toEqual(new Array(lag.length).fill(NaN));
    expect((await readUint32(status.buffer))[0]).not.toBe(0);
  } finally {
    fixture.destroy();
  }
});
