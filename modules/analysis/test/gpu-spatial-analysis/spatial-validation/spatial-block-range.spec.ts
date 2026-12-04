// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSpatialBlockRangeParameterValues,
  GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/spatial-cross-validation/spatial-block-range-parameters';
import {CPUSpatialCrossValidationOperation} from '../../../src/gpu-spatial-analysis/spatial-validation/cpu-spatial-cross-validation-operation';
import {GPUSpatialCrossValidatedOLS} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validated-ols';
import {GPUSpatialCrossValidation} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation';
import {
  GPUSpatialCrossValidationOperation,
  type SpatialCrossValidationOperationProps
} from '../../../src/gpu-spatial-analysis/spatial-validation/gpu-spatial-cross-validation-operation';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {
  getReferenceRangeKS,
  getReferenceRangeMasks,
  getReferenceRangeObjective,
  KS_BOUNDARY_POSITIONS,
  KS_BOUNDARY_PREDICTIONS,
  KS_BOUNDARY_SEARCH,
  MISSING_RANGE_FOLD,
  RANGE_BLOCKS,
  RANGE_FIXTURES,
  RANGE_POSITIONS,
  RANGE_PREDICTIONS,
  RANGE_SEARCH,
  TIED_PREDICTIONS
} from './spatial-block-range-oracle';

const OUTPUT = {
  folds: 'folds',
  training: 'training',
  testing: 'testing',
  counts: 'counts',
  status: 'status'
};
const SEARCH_STATUS = {
  iterationCount: 'rangeEvaluations',
  converged: 'rangeFinished',
  iterationLimitReached: 'iterationLimitReached',
  approximation: 'approximation'
};
const OUTPUT_NAMES = [...Object.values(OUTPUT), 'diagnostics', ...Object.values(SEARCH_STATUS)];

function expectFiniteClose(actual: number, expected: number) {
  // Absolute tolerance for both the small ECDF scores and the KS tail probabilities.
  expect(Number.isFinite(actual)).toBe(true);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(2e-6);
}

it.each(RANGE_FIXTURES)('$name on both operation forms', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const inputs = {
    positions: {format: 'float32x2', values: fixture.positions},
    blocks: {format: 'uint32', values: RANGE_BLOCKS},
    predictions: {format: 'float32x2', values: fixture.predictions},
    ...(fixture.usesPackedParameters
      ? {
          settings: {
            format: 'uint32' as const,
            values: getGPUSpatialBlockRangeParameterValues(
              fixture.rangeSearch,
              4,
              0,
              fixture.maximumFoldFraction
            )
          }
        }
      : {})
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount: 4,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    bufferDistance: fixture.bufferDistance,
    design: {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: 'predictions',
      predictionRowCount: fixture.predictions.length / 2,
      rangeSearch: fixture.usesPackedParameters
        ? {minimumRange: 1, maximumRange: 1}
        : fixture.rangeSearch,
      parameters: fixture.usesPackedParameters ? 'settings' : undefined,
      maximumFoldFraction: fixture.maximumFoldFraction,
      diagnostics: 'diagnostics',
      status: SEARCH_STATUS
    },
    output: OUTPUT
  };
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUSpatialCrossValidationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  const masks = getReferenceRangeMasks(fixture.positions, fixture.folds, fixture.bufferDistance);
  for (const port of ['folds', 'training', 'testing', 'counts', 'status'] as const) {
    expect(gpu[port]).toEqual(cpu[port]);
    expect(Array.from(gpu[port])).toEqual(port === 'folds' ? fixture.folds : masks[port]);
  }
  for (const [index, field] of Object.values(SEARCH_STATUS).entries()) {
    expect(gpu[field]).toEqual(cpu[field]);
    expect(Array.from(gpu[field])).toEqual([fixture.searchStatus[index]]);
  }
  for (const [index, expected] of fixture.diagnostics.entries()) {
    const actual = gpu['diagnostics'][index];
    if (Number.isNaN(expected)) {
      expect(actual).toBeNaN();
      expect(cpu['diagnostics'][index]).toBeNaN();
    } else if (index === 0 || index === 1 || index === 3) {
      expect(actual).toBe(expected);
      expect(actual).toBe(cpu['diagnostics'][index]);
    } else {
      expectFiniteClose(actual, expected);
      expectFiniteClose(actual, cpu['diagnostics'][index]);
    }
  }
  const [statistic, pValue] = getReferenceRangeKS(fixture.positions, fixture.predictions);
  expectFiniteClose(gpu['diagnostics'][4], statistic);
  expectFiniteClose(gpu['diagnostics'][5], pValue);
  if (fixture.diagnostics[0] === 0) {
    expectFiniteClose(
      gpu['diagnostics'][2],
      getReferenceRangeObjective(fixture.positions, fixture.predictions, gpu['folds'])
    );
  }
});

it.each([
  {
    name: 'falls back at the exact 1/20 KS tail',
    positions: KS_BOUNDARY_POSITIONS,
    predictions: KS_BOUNDARY_PREDICTIONS,
    rangeSearch: KS_BOUNDARY_SEARCH,
    permutationCount: 20,
    usesFallback: true,
    expectedCounts: [9, 10, 0, 10, 9, 0]
  },
  {
    name: 'scores a KS tail whose denominator spans more than one uint32 word',
    positions: Float32Array.from({length: 40}, (_, index) => (index % 2 === 0 ? index / 2 : 0)),
    predictions: Float32Array.from({length: 40}, (_, index) =>
      index % 2 === 0 ? 21 + index / 2 : 0
    ),
    rangeSearch: {minimumRange: 2, maximumRange: 2},
    // Choose the twenty leave-one-out labels from the forty pooled ranks.
    permutationCount: 137846528820,
    usesFallback: false,
    expectedCounts: [10, 10, 0, 10, 10, 0]
  }
])('$name in both named operation forms', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = fixture.positions.length / 2;
  const inputs = {
    positions: {format: 'float32x2', values: fixture.positions},
    blocks: {format: 'uint32', values: new Uint32Array(rowCount)},
    predictions: {format: 'float32x2', values: fixture.predictions}
  } satisfies Record<string, OperationGraphInput>;
  const props: SpatialCrossValidationOperationProps = {
    rowCount,
    positions: 'positions',
    blocks: 'blocks',
    foldCount: 2,
    output: OUTPUT,
    design: {
      mode: 'knndm',
      candidateMethod: 'continuous-range',
      predictionPositions: 'predictions',
      predictionRowCount: fixture.predictions.length / 2,
      rangeSearch: fixture.rangeSearch,
      diagnostics: 'diagnostics',
      status: SEARCH_STATUS
    }
  };
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new CPUSpatialCrossValidationOperation(props)]
  });
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs: OUTPUT_NAMES,
    operations: [new GPUSpatialCrossValidationOperation(props)]
  });
  // Only assigning all leave-one-out labels to the first ranks attains D+ = 1.
  // The range-100 case would put every sample in one cell if the gate missed equality.
  expect(gpu['folds']).toEqual(cpu['folds']);
  for (const result of [cpu, gpu]) {
    const expectedIterations = fixture.usesFallback ? 0 : 1;
    expect(Array.from(result['counts'])).toEqual(fixture.expectedCounts);
    expect(Array.from(result['diagnostics'].slice(0, 2))).toEqual([0, expectedIterations]);
    if (fixture.usesFallback) {
      expect(result['diagnostics'][3]).toBeNaN();
    } else {
      expect(result['diagnostics'][3]).toBe(2);
    }
    expectFiniteClose(result['diagnostics'][4], 1);
    expectFiniteClose(result['diagnostics'][5] * fixture.permutationCount, 1);
    expect(Array.from(result[SEARCH_STATUS.iterationCount])).toEqual([expectedIterations]);
    expect(Array.from(result[SEARCH_STATUS.converged])).toEqual([1]);
    expectFiniteClose(
      result['diagnostics'][2],
      getReferenceRangeObjective(fixture.positions, fixture.predictions, result['folds'])
    );
  }
});

it('keeps the explicit candidate table on its original route when the KS gate would fall back', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const actual = await runOperationGraph(device, {
    inputs: {
      positions: {format: 'float32x2', values: RANGE_POSITIONS},
      blocks: {format: 'uint32', values: RANGE_BLOCKS},
      predictions: {format: 'float32x2', values: TIED_PREDICTIONS},
      candidates: {format: 'uint32', values: Uint32Array.of(0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0)}
    },
    outputs: ['folds', 'diagnostics'],
    operations: [
      new GPUSpatialCrossValidationOperation({
        rowCount: 4,
        foldCount: 2,
        positions: 'positions',
        blocks: 'blocks',
        output: OUTPUT,
        design: {
          mode: 'knndm',
          candidateMethod: 'lloyd',
          predictionPositions: 'predictions',
          predictionRowCount: 4,
          candidates: 'candidates',
          candidateCount: 3,
          diagnostics: 'diagnostics'
        }
      })
    ]
  });
  expect(Array.from(actual['folds'])).toEqual([0, 1, 0, 1]);
  expect(Array.from(actual['diagnostics'])).toEqual([0, 3, 0.25, 1]);
});

it('replays borrowed parameters and rewrites search outputs on invalid data and fallback', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(device, RANGE_POSITIONS);
  const blocks = createInputBuffer(device, RANGE_BLOCKS);
  const predictions = createInputBuffer(device, RANGE_PREDICTIONS);
  const mask = createInputBuffer(device, Uint32Array.of(1, 1, 1, 1));
  const parameters = createInputBuffer(
    device,
    getGPUSpatialBlockRangeParameterValues(RANGE_SEARCH, 4, 0xffffffff)
  );
  const ownedBuffers = [positions, blocks, predictions, mask, parameters];
  const output = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    ownedBuffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const folds = output('folds', 'uint32', 4);
    const testing = output('testing', 'uint32', 8);
    const counts = output('counts', 'uint32', 6);
    const status = output('status', 'uint32', 2);
    const shared = createOutputBuffer(device, 72);
    ownedBuffers.push(shared);
    const diagnostics = importGraphBuffer(graph, 'shared-results', shared, 'float32', 6);
    const training = graph.createDataView(diagnostics.buffer, {
      format: 'uint32',
      length: 8,
      byteOffset: 256
    });
    const iterationCount = output('iteration-count', 'uint32', 1);
    const converged = output('converged', 'uint32', 1);
    const iterationLimitReached = output('iteration-limit-reached', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    graph.add(
      new GPUSpatialCrossValidation({
        positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 4),
        blocks: importGraphBuffer(graph, 'blocks', blocks, 'uint32', 4),
        mask: importGraphBuffer(graph, 'mask', mask, 'uint32', 4),
        foldCount: 2,
        seed: 0xffffffff,
        design: {
          mode: 'knndm',
          candidateMethod: 'continuous-range',
          predictionPositions: importGraphBuffer(graph, 'predictions', predictions, 'float32x2', 4),
          rangeSearch: {...RANGE_SEARCH, maximumIterations: 2},
          parameters: importGraphBuffer(
            graph,
            'settings',
            parameters,
            'uint32',
            GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH
          ),
          diagnostics,
          status: {
            iterationCount: iterationCount.view,
            converged: converged.view,
            iterationLimitReached: iterationLimitReached.view,
            approximation: approximation.view
          }
        },
        output: {
          folds: folds.view,
          training,
          testing: testing.view,
          counts: counts.view,
          status: status.view
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(folds.buffer)).toEqual([0, 1, 0, 1]);
      expect((await readUint32(shared)).slice(64)).toEqual([0, 1, 0, 1, 1, 0, 1, 0]);
      expect(await readUint32(iterationLimitReached.buffer)).toEqual([1]);
      expect(await readUint32(approximation.buffer)).toEqual([1]);

      const grouped = getGPUSpatialBlockRangeParameterValues(
        {minimumRange: 4.75, maximumRange: 4.75},
        4,
        0xffffffff
      );
      parameters.write(grouped);
      submitGraph(device, compiled, undefined);
      expect(await readUint32(folds.buffer)).toEqual([0, 0, 1, 1]);
      expect((await readUint32(shared)).slice(64)).toEqual([0, 0, 1, 1, 1, 1, 0, 0]);
      expect(await readFloat32(shared, 4)).toEqual([0, 1, 0, 4.75]);
      expect(await readUint32(iterationLimitReached.buffer)).toEqual([0]);

      parameters.write(new Uint32Array(GPU_SPATIAL_BLOCK_RANGE_PARAMETER_LENGTH));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(folds.buffer)).toEqual(Array(4).fill(MISSING_RANGE_FOLD));
      expect(await readFloat32(shared, 6)).toEqual([1, 0, NaN, NaN, NaN, NaN]);
      parameters.write(grouped);
      mask.write(Uint32Array.of(1, 1, 0, 1));
      submitGraph(device, compiled, undefined);
      expect(await readUint32(folds.buffer)).toEqual(Array(4).fill(MISSING_RANGE_FOLD));
      expect(await readUint32(counts.buffer)).toEqual(Array(6).fill(0));
      expect(await readUint32(status.buffer)).toEqual([3, 3]);
      expect(await readFloat32(shared, 6)).toEqual([1, 0, NaN, NaN, NaN, NaN]);
      for (const word of [iterationCount, converged, iterationLimitReached, approximation]) {
        expect(await readUint32(word.buffer)).toEqual([0]);
      }

      mask.write(Uint32Array.of(1, 1, 1, 1));
      predictions.write(TIED_PREDICTIONS);
      submitGraph(device, compiled, undefined);
      const randomFolds = await readUint32(folds.buffer);
      const legacy = await runOperationGraph(device, {
        inputs: {
          positions: {format: 'float32x2', values: RANGE_POSITIONS},
          blocks: {format: 'uint32', values: Uint32Array.of(0, 1, 2, 3)}
        },
        outputs: ['folds'],
        operations: [
          new CPUSpatialCrossValidationOperation({
            rowCount: 4,
            positions: 'positions',
            blocks: 'blocks',
            foldCount: 2,
            seed: 0xffffffff,
            output: OUTPUT
          })
        ]
      });
      expect(randomFolds).toEqual(Array.from(legacy['folds']));
      expect(await readUint32(counts.buffer)).toEqual([2, 2, 0, 2, 2, 0]);
      const published = await readFloat32(shared, 6);
      expect(published.slice(0, 2)).toEqual([0, 0]);
      expect(published[3]).toBeNaN();
      const [statistic, pValue] = getReferenceRangeKS(RANGE_POSITIONS, TIED_PREDICTIONS);
      expectFiniteClose(published[4], statistic);
      expectFiniteClose(published[5], pValue);
      expectFiniteClose(
        published[2],
        getReferenceRangeObjective(RANGE_POSITIONS, TIED_PREDICTIONS, randomFolds)
      );
      expect(await readUint32(converged.buffer)).toEqual([1]);
      for (const word of [iterationCount, iterationLimitReached, approximation]) {
        expect(await readUint32(word.buffer)).toEqual([0]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    ownedBuffers.forEach(buffer => buffer.destroy());
  }
});

it('publishes range search status through cross-validated OLS composition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const ownedBuffers: ReturnType<typeof createOutputBuffer>[] = [];
  const input = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length: number
  ) => {
    const buffer = createInputBuffer(device, values);
    ownedBuffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const output = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    ownedBuffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const samples = Float32Array.of(0, 0, 1, 0, 2, 0, 10, 0, 11, 0, 12, 0);
    const predictionPositions = Float32Array.of(-8, 0, -9, 0, -10, 0, 20, 0, 21, 0, 22, 0);
    const folds = output('folds', 'uint32', 6);
    const searchStatus = output('range-converged', 'uint32', 1);
    const coefficients = output('coefficients', 'float32', 4);
    // Center predictors within both blocks so this composition check does not amplify
    // float32 slope roundoff by extrapolating a training block's intercept to zero.
    const predictors = input('predictors', 'float32', Float32Array.of(-1, 0, 1, -2, 0, 2), 6);
    // The first block follows y = 1 + 2x and the second follows y = 3 - x.
    const responses = input('response', 'float32', Float32Array.of(-1, 1, 3, 5, 3, 1), 6);
    const producer = new GPUSpatialCrossValidatedOLS({
      predictors,
      predictorCount: 1,
      response: responses,
      folds: {
        positions: input('positions', 'float32x2', samples, 6),
        blocks: input('blocks', 'uint32', new Uint32Array(6), 6),
        foldCount: 2,
        design: {
          mode: 'knndm',
          candidateMethod: 'continuous-range',
          predictionPositions: input('prediction-positions', 'float32x2', predictionPositions, 6),
          rangeSearch: {minimumRange: 5, maximumRange: 5},
          status: {converged: searchStatus.view}
        },
        output: {
          folds: folds.view,
          training: output('training', 'uint32', 12).view,
          testing: output('testing', 'uint32', 12).view,
          counts: output('counts', 'uint32', 6).view,
          status: output('fold-status', 'uint32', 2).view
        }
      },
      output: {
        coefficients: coefficients.view,
        predictions: output('predictions', 'float32', 12).view,
        fitStatus: output('fit-status', 'uint32', 2).view,
        metrics: output('metrics', 'float32', 12).view,
        metricStatus: output('metric-status', 'uint32', 2).view
      }
    });
    const foldDesign = producer.props.folds.design;
    if (foldDesign?.mode !== 'knndm') throw new Error('expected the composed kNNDM design');
    const aliasedStatus = graph.createDataView(predictors.buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUSpatialCrossValidatedOLS({
          ...producer.props,
          folds: {
            ...producer.props.folds,
            design: {...foldDesign, status: {converged: aliasedStatus}}
          }
        })
    ).toThrow('spatial-cross-validated-ols outputs must not share buffers with inputs');
    graph.add(producer);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readUint32(folds.buffer)).toEqual([0, 0, 0, 1, 1, 1]);
      expect(await readUint32(searchStatus.buffer)).toEqual([1]);
      const fitted = await readFloat32(coefficients.buffer);
      // Fold 0 trains on block 1 and fold 1 trains on block 0.
      for (const [index, expected] of [3, -1, 1, 2].entries()) {
        expectFiniteClose(fitted[index], expected);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    ownedBuffers.forEach(buffer => buffer.destroy());
  }
});
