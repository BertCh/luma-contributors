// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  computeLocalRegressionPredictionOnCPU,
  GPULocalRegressionPrediction,
  GPULocalRegressionPredictionOperation,
  GPUSpatialLaggedRegression,
  type GPULocalRegressionPredictionProps,
  type GPUSpatialLaggedRegressionProps
} from '../../../src/gpu-spatial-analysis/spatial-regression-capabilities/index';
import {GPUMultiscaleGeographicallyWeightedRegression} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-multiscale-geographically-weighted-regression';
import {GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH} from '../../../src/gpu-spatial-analysis/spatial-regression/ordinary-least-squares-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  fitMultiscaleSweepsOnCPU,
  lagDesignOnCPU,
  predictSingleScaleOnCPU
} from './spatial-regression-capabilities-oracle';

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let index = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `gap-stats-view-${index++}`, format, length);
  return {device, graph, view};
}

it('distinguishes local slopes, one-sweep partial responses, and directed unnormalized spatial lags', () => {
  const positions = [0, 1, 4, 5];
  const predictors = [0, 2, 0, 2];
  const response = [1, 5, 10, 12];
  expect(
    predictSingleScaleOnCPU(positions, predictors, response, 0.5, 3, 2, 'bisquare')
  ).toBeCloseTo(7, 12);
  expect(
    predictSingleScaleOnCPU(positions, predictors, response, 4.5, 3, 2, 'bisquare')
  ).toBeCloseTo(13, 12);
  expect(predictSingleScaleOnCPU(positions, predictors, response, 8, 3, 2, 'bisquare')).toBeNaN();

  // Constant x is used only in the separate intercept component. All predictors are distinct in
  // this two-row global fit: y = 1 + 2x. Every partial and smoother value then has a closed form.
  const fit = fitMultiscaleSweepsOnCPU([0, 1], [1, 2], [3, 5], [1, 2]);
  expect(fit.partialResponses).toEqual([1, 2, 1, 4]);
  expect(fit.predict(0.5, 3)).toBe(7);

  expect(
    lagDesignOnCPU(
      [
        [0, 2, 0],
        [0, 0, 0],
        [0.5, 0, 0]
      ],
      [1, 2, 3, 5, 7, 11],
      2
    )
  ).toEqual([6, 10, 0, 0, 0.5, 1]);
});

it('checks prediction formats, shapes, work caps, model-specific options and status destinations', () => {
  const {device, graph, view} = createFixture();
  const model = {
    kind: 'gwr' as const,
    response: view('float32', 4),
    parameters: view('float32', 5),
    mask: view('uint32', 4),
    selectedBandwidth: view('float32', 2)
  };
  const output = {
    predictions: view('float32', 2),
    validity: view('uint32', 2),
    status: {approximation: view('uint32', 1), iterationLimitReached: view('uint32', 1)}
  };
  const props: GPULocalRegressionPredictionProps = {
    positions: view('float32x2', 4),
    predictors: view('float32', 4),
    predictorCount: 1,
    queryPositions: view('float32x2', 2),
    queryPredictors: view('float32', 2),
    model,
    output
  };
  const reject = (overrides: Partial<GPULocalRegressionPredictionProps>, message: string) =>
    expect(() => new GPULocalRegressionPrediction({...props, ...overrides})).toThrow(
      `local-regression-prediction ${message}`
    );
  try {
    reject({predictorCount: 12}, 'predictorCount must be an integer in [1, 11]');
    reject(
      {positions: view('float32x2', 4097)},
      'positions.length must be an integer in [1, 4096]'
    );
    reject(
      {queryPositions: view('float32x2', 65537)},
      'queryPositions.length must be an integer in [1, 65536]'
    );
    reject(
      {positions: view('float32x2', 4096), queryPositions: view('float32x2', 2049)},
      'positions.length * queryPositions.length'
    );
    reject({gaussianCutoff: 0}, 'gaussianCutoff');
    for (const sphereRadius of [1e40, 1e-100]) {
      reject(
        {
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            sphereRadius
          }
        },
        'spatialContext.sphereRadius'
      );
    }
    reject({model: {...model, kind: 'unknown' as 'gwr'}}, 'model.kind must be gwr, mgwr or gtwr');
    reject({predictors: view('float32', 3)}, 'predictors must have 4 rows');
    reject(
      {positions: view('float32', 4) as unknown as GraphDataView<'float32x2'>},
      'positions must be packed'
    );
    reject({queryPredictors: view('float32', 3)}, 'queryPredictors must have 2 rows');
    reject({model: {...model, response: view('float32', 3)}}, 'model.response must have 4 rows');
    reject({model: {...model, mask: view('uint32', 3)}}, 'model.mask must have 4 rows');
    reject({model: {...model, parameters: view('float32', 3)}}, 'model.parameters.length');
    reject(
      {model: {...model, selectedBandwidth: view('float32', 1)}},
      'model.selectedBandwidth.length'
    );
    reject(
      {model: {...model, maximumNeighborCount: 129}},
      'model.maximumNeighborCount must be an integer in [1, 128]'
    );
    reject(
      {output: {...output, predictions: view('float32', 1)}},
      'output.predictions must have 2 rows'
    );
    reject({output: {...output, validity: view('uint32', 1)}}, 'output.validity must have 2 rows');
    reject(
      {output: {...output, predictions: props.queryPredictors}},
      'outputs must not share buffers with inputs'
    );
    reject(
      {output: {...output, status: {approximation: view('uint32', 2)}}},
      'output.status.approximation must have 1 rows'
    );
    const unsupported = {...output.status, complete: view('uint32', 1)};
    reject({output: {...output, status: unsupported}}, 'output.status.complete has no writer');

    const packed = view('uint32', 2);
    const statusWord = graph.createDataView(packed.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 1
    });
    const queryValidity = graph.createDataView(packed.buffer, {
      format: 'uint32',
      byteOffset: 0,
      length: 1
    });
    const singleQuery = {
      ...props,
      id: 'packed-single-query-prediction',
      queryPositions: view('float32x2', 1),
      queryPredictors: view('float32', 1),
      output: {
        predictions: view('float32', 1),
        validity: queryValidity,
        status: {iterationLimitReached: statusWord}
      }
    };
    expect(new GPULocalRegressionPrediction(singleQuery).getCommandNodes(graph)).toHaveLength(3);
    expect(
      () =>
        new GPULocalRegressionPrediction({
          ...singleQuery,
          output: {...singleQuery.output, status: {iterationLimitReached: queryValidity}}
        })
    ).toThrow('logical byte ranges must not overlap');
    expect(
      () =>
        new GPULocalRegressionPrediction({
          ...singleQuery,
          output: {
            ...singleQuery.output,
            validity: view('uint32', 1),
            status: {approximation: queryValidity, iterationLimitReached: statusWord}
          }
        })
    ).toThrow('aligned binding byte ranges must not overlap');

    const multiscale = {
      kind: 'mgwr' as const,
      kernel: 'bisquare' as const,
      partialResponses: view('float32', 8),
      selectedBandwidths: view('float32', 2),
      codes: view('uint32', 4)
    };
    reject(
      {model: {...multiscale, kernel: 'uniform' as 'bisquare'}},
      'model.kernel must be gaussian or bisquare'
    );
    reject(
      {model: {...multiscale, partialResponses: view('float32', 7)}},
      'model.partialResponses must have 8 rows'
    );
    reject(
      {model: {...multiscale, selectedBandwidths: view('float32', 1)}},
      'model.selectedBandwidths must have 2 rows'
    );
    reject({model: {...multiscale, codes: view('uint32', 3)}}, 'model.codes must have 4 rows');

    const singleNodes = new GPULocalRegressionPrediction(props).getCommandNodes(graph);
    const multiNodes = new GPULocalRegressionPrediction({
      ...props,
      id: 'multiscale-prediction',
      model: multiscale
    }).getCommandNodes(graph);
    const sources = Array.from(
      getParsedKernelSources([...singleNodes, ...multiNodes]).values()
    ).join('\n');
    expect(sources).toContain('nearest[count - 1u]');
    expect(sources).toContain('factorEquilibrated_1(&matrix, &scale)');
    expect(sources).toContain('numerator[column] / denominator[column]');
    expect(sources).toContain('IS_BISQUARE = true');
  } finally {
    device.destroy();
  }
});

it('checks the new MGWR destination and takes a disjoint snapshot before each component update', () => {
  const {device, graph, view} = createFixture();
  const props = {
    positions: view('float32x2', 6),
    predictors: view('float32', 6),
    response: view('float32', 6),
    predictorCount: 1,
    parameters: view('float32', 3),
    maximumIterations: 2,
    output: {
      coefficients: view('float32', 12),
      fitted: view('float32', 6),
      status: {codes: view('uint32', 6), iterationCount: view('uint32', 1)}
    }
  };
  try {
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          output: {...props.output, partialResponses: view('float32', 11)}
        })
    ).toThrow('multiscale-geographically-weighted-regression output.partialResponses.length');
    expect(
      () =>
        new GPUMultiscaleGeographicallyWeightedRegression({
          ...props,
          output: {...props.output, partialResponses: props.output.coefficients}
        })
    ).toThrow('coefficients and partialResponses logical writable byte ranges must not overlap');
    const fit = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      output: {...props.output, partialResponses: view('float32', 12)}
    });
    const nodes = fit.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(fit.estimatedCommandNodeCount);
    const ids = nodes.map(node => node.id);
    const capture = ids.indexOf(`${fit.id}-partial-response-0-1`);
    const update = ids.indexOf(`${fit.id}-sweep-0-column-1`);
    expect(capture).toBeGreaterThan(ids.indexOf(`${fit.id}-sweep-0-column-0`));
    expect(update).toBeGreaterThan(capture);
    expect(nodes[capture].condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    expect(ids).toContain(`${fit.id}-invalidate-partial-responses`);

    const combined = new GPUMultiscaleGeographicallyWeightedRegression({
      ...props,
      id: 'combined-mgwr',
      bandwidthCandidates: view('float32', 4),
      bandwidthCandidateCount: 2,
      bandwidthSelection: {criterion: 'AICc'},
      bandwidthConfidenceInterval: {
        output: {bounds: view('float32x2', 2), validity: view('uint32', 2)}
      },
      output: {...props.output, partialResponses: view('float32', 12)}
    });
    const combinedNodes = combined.getCommandNodes(graph);
    expect(
      combinedNodes.find(node => node.id === 'combined-mgwr-selection-0-0-capture-interval')
        ?.condition
    ).toMatchObject({mode: 'indirect', byteOffset: 0});
    expect(
      combinedNodes.find(node => node.id === 'combined-mgwr-partial-response-0-0')?.condition
    ).toMatchObject({mode: 'indirect', byteOffset: 12});
    expect(combinedNodes.length).toBeLessThanOrEqual(combined.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('checks lag selections, design capacities and disjoint input/output storage before declaring nodes', () => {
  const {device, graph, view} = createFixture();
  const props: GPUSpatialLaggedRegressionProps = {
    predictors: view('float32', 16),
    response: view('float32', 8),
    predictorCount: 2,
    weights: {
      offsets: view('uint32', 9),
      neighbors: view('uint32', 8),
      weights: view('float32', 8)
    },
    laggedPredictorColumns: [1],
    output: {laggedPredictors: view('float32', 16), design: view('float32', 24)},
    model: {
      kind: 'slx',
      output: {
        status: {code: view('uint32', 1)},
        coefficients: view('float32', 4),
        standardErrors: view('float32', 4),
        tStatistics: view('float32', 4),
        summary: view('float32', GPU_ORDINARY_LEAST_SQUARES_SUMMARY_LENGTH)
      }
    }
  };
  const reject = (overrides: Partial<GPUSpatialLaggedRegressionProps>, message: string) =>
    expect(() => new GPUSpatialLaggedRegression({...props, ...overrides})).toThrow(
      `spatial-lagged-regression ${message}`
    );
  try {
    reject(
      {laggedPredictorColumns: []},
      'laggedPredictorColumns.length must be an integer in [1, 2]'
    );
    reject(
      {laggedPredictorColumns: [2]},
      'laggedPredictorColumns entry must be an integer in [0, 1]'
    );
    reject({laggedPredictorColumns: [1, 1]}, 'laggedPredictorColumns must contain unique indices');
    reject(
      {output: {...props.output, design: view('float32', 23)}},
      'output.design must have 24 rows'
    );
    reject(
      {output: {...props.output, laggedPredictors: view('float32', 15)}},
      'output.laggedPredictors must have 16 rows'
    );
    reject(
      {weights: {...props.weights, offsets: view('uint32', 8)}},
      'weights row count must be an integer in [8, 8]'
    );
    expect(
      () =>
        new GPUSpatialLaggedRegression({
          ...props,
          output: {...props.output, laggedPredictors: props.predictors}
        })
    ).toThrow('spatial-lagged-regression-lag outputs must not share buffers with inputs');
    const model = props.model;
    if (model.kind !== 'slx') throw new Error('Expected an SLX fixture');
    const staleStatus = {...model.output.status, converged: view('uint32', 1)};
    reject(
      {model: {...model, output: {...model.output, status: staleStatus}}},
      'model.output.status.converged has no writer'
    );
    reject(
      {model: {...model, output: {...model.output, status: {code: view('uint32', 2)}}}},
      'model.output.status.code must have 1 rows'
    );
    const contributor = new GPUSpatialLaggedRegression(props);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(Array.from(getParsedKernelSources(nodes).values()).join('\n')).toContain(
      'LAGGED_COLUMNS = array<u32, 1>(1u)'
    );
  } finally {
    device.destroy();
  }
});

it('declares one named scalar per requested prediction status and rejects reused graph destinations', () => {
  const output = {
    predictions: 'prediction',
    validity: 'valid',
    status: {
      approximation: 'approximation',
      iterationLimitReached: 'iterationLimitReached'
    }
  };
  const props = {
    positions: 'positions',
    predictors: 'predictors',
    queryPositions: 'queryPositions',
    queryPredictors: 'queryPredictors',
    trainingRowCount: 5,
    queryRowCount: 2,
    predictorCount: 1,
    model: {
      kind: 'mgwr' as const,
      selectedBandwidths: 'bandwidths',
      partialResponses: 'partials',
      codes: 'codes'
    },
    output
  };
  const operation = new GPULocalRegressionPredictionOperation(props);
  expect(operation.outputs['predictions']).toEqual({
    value: 'prediction',
    format: 'float32',
    length: 2
  });
  expect(operation.outputs['iterationLimitReached']).toEqual({
    value: 'iterationLimitReached',
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPULocalRegressionPredictionOperation({
        ...props,
        output: {...output, validity: 'partials'}
      })
  ).toThrow('outputs.validity must name a graph value');
});

it('predicts a hand-derived two-column affine model and reports missing query predictors', () => {
  const inputs = {
    positions: new Float32Array(8),
    predictors: Float32Array.of(0, 0, 1, 0, 0, 1, 1, 1),
    queryPositions: new Float32Array(4),
    queryPredictors: Float32Array.of(3, 4, NaN, 4)
  };
  const gwr = computeLocalRegressionPredictionOnCPU(
    {
      ...inputs,
      model: {
        kind: 'gwr',
        response: Float32Array.of(5, 7, 2, 4),
        parameters: Float32Array.of(0, 0, 1, 0, 1),
        selectedBandwidth: Float32Array.of(0, 1)
      }
    },
    {predictorCount: 2}
  );
  const mgwr = computeLocalRegressionPredictionOnCPU(
    {
      ...inputs,
      model: {
        kind: 'mgwr',
        selectedBandwidths: Float32Array.of(1, 2, 3),
        codes: Uint32Array.of(3, 3, 3, 3),
        partialResponses: Float32Array.of(5, 0, 0, 5, 2, 0, 5, 0, -3, 5, 2, -3)
      }
    },
    {predictorCount: 2}
  );
  for (const result of [gwr, mgwr]) {
    expect(Array.from(result.predictions)).toEqual([-1, NaN]);
    expect(Array.from(result.validity)).toEqual([1, 0]);
  }
  expect(Array.from(gwr.iterationLimitReached)).toEqual([0]);
  expect(Array.from(mgwr.iterationLimitReached)).toEqual([1]);
});
