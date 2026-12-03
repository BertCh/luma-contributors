// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {readScikitLearnForestModel} from '../../../src/dataframe-analysis/forest-inference/forest-model';
import {
  createForestPermutationImportancePredictor,
  createLinearPermutationImportancePredictor,
  getGPUPermutationImportanceParameterValues,
  GPUPermutationImportance,
  type GPUPermutationImportancePredictor
} from '../../../src/dataframe-analysis/permutation-importance/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeReferenceImportance,
  createImportanceFixture,
  getImportanceScoreLimitCases,
  getImportanceScoreRegressionCases,
  getLinearReferencePredictor,
  type ReferenceInput
} from './permutation-importance-reference';

type Results = Omit<ReturnType<typeof computeReferenceImportance>, 'differences'>;
type LinearModel = {coefficients: Float32Array; intercept: number};
type ForestModel = ReturnType<typeof readScikitLearnForestModel>;
type Replay = {
  seed?: ReferenceInput['seed'];
  targets?: Float32Array;
  blockIds?: Uint32Array;
  features?: Float32Array;
  coefficients?: Float32Array;
};

async function withImportanceGraph(
  input: ReferenceInput,
  model: LinearModel | ForestModel | GPUPermutationImportancePredictor,
  check: (run: (replay?: Replay) => Promise<Results>) => Promise<void>
) {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function upload<Format extends 'float32' | 'uint32'>(
    values: Float32Array | Uint32Array,
    format: Format
  ) {
    const guarded =
      format === 'float32'
        ? new Float32Array(values.length + 2)
        : new Uint32Array(values.length + 2);
    guarded.fill(12345);
    guarded.set(values, 1);
    const buffer = device.createBuffer({
      data: guarded,
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, `guarded-${buffers.length}`, buffer, format);
    return {
      buffer,
      view: graph.createDataView(imported.buffer, {format, byteOffset: 4, length: values.length})
    };
  }

  try {
    const features = upload(input.features, 'float32');
    const parameters = upload(getGPUPermutationImportanceParameterValues(input.seed), 'uint32');
    const targets = upload(input.targets, 'float32');
    const blocks = input.blockIds && upload(input.blockIds, 'uint32');
    const baselineScore = upload(new Float32Array(1), 'float32');
    const mean = upload(new Float32Array(input.featureCount), 'float32');
    const standardDeviation = upload(new Float32Array(input.featureCount), 'float32');
    const validity = upload(new Uint32Array(input.featureCount), 'uint32');
    const complete = upload(new Uint32Array(1), 'uint32');
    let coefficientBuffer: Buffer | undefined;
    let predictor: GPUPermutationImportancePredictor;
    if ('coefficients' in model) {
      const coefficients = upload(model.coefficients, 'float32');
      coefficientBuffer = coefficients.buffer;
      predictor = createLinearPermutationImportancePredictor({
        coefficients: coefficients.view,
        intercept: upload(Float32Array.of(model.intercept), 'float32').view
      });
    } else if ('nodes' in model) {
      predictor = createForestPermutationImportancePredictor({
        model,
        nodes: upload(model.nodes, 'uint32').view,
        trees: upload(model.trees, 'uint32').view,
        leafValues: upload(model.leafValues, 'float32').view,
        parameters: upload(model.parameters, 'float32').view
      });
    } else {
      predictor = model;
    }
    graph.add(
      new GPUPermutationImportance({
        features: features.view,
        targets: targets.view,
        parameters: parameters.view,
        rowCount: input.targets.length,
        featureCount: input.featureCount,
        repeatCount: input.repeatCount,
        metric: input.metric,
        blockIds: blocks?.view,
        predictor,
        output: {
          baselineScore: baselineScore.view,
          mean: mean.view,
          standardDeviation: standardDeviation.view,
          validity: validity.view,
          status: {complete: complete.view}
        }
      })
    );
    const compiled = graph.compile();
    let expectedFeatures = input.features;
    try {
      await check(async (replay = {}) => {
        if (replay.seed)
          parameters.buffer.write(getGPUPermutationImportanceParameterValues(replay.seed), 4);
        if (replay.targets) targets.buffer.write(replay.targets, 4);
        if (replay.blockIds && blocks) blocks.buffer.write(replay.blockIds, 4);
        if (replay.features) {
          features.buffer.write(replay.features, 4);
          expectedFeatures = replay.features;
        }
        if (replay.coefficients) coefficientBuffer?.write(replay.coefficients, 4);
        submitGraph(device, compiled);
        const values = await Promise.all([
          readFloat32(baselineScore.buffer),
          readFloat32(mean.buffer),
          readFloat32(standardDeviation.buffer),
          readUint32(validity.buffer),
          readUint32(complete.buffer),
          readFloat32(features.buffer)
        ]);
        for (const field of values) {
          expect(field[0]).toBe(12345);
          expect(field.at(-1)).toBe(12345);
        }
        expect(values[5].slice(1, -1)).toEqual([...expectedFeatures]);
        return {
          baselineScore: values[0][1],
          mean: values[1].slice(1, -1),
          standardDeviation: values[2].slice(1, -1),
          validity: values[3].slice(1, -1),
          complete: values[4][1]
        };
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectReference(actual: Results, expected: Results) {
  function compare(actualValue: number, expectedValue: number) {
    if (Number.isNaN(expectedValue)) {
      expect(actualValue).toBeNaN();
    } else {
      expect(Number.isFinite(actualValue)).toBe(true);
      // Float32 kernel reductions and the Float64 oracle may differ in their summation order.
      expect(Math.abs(actualValue - expectedValue)).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(expectedValue))
      );
    }
  }
  compare(actual.baselineScore, expected.baselineScore);
  actual.mean.forEach((value, feature) => compare(value, expected.mean[feature]));
  actual.standardDeviation.forEach((value, feature) =>
    compare(value, expected.standardDeviation[feature])
  );
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.complete).toBe(expected.complete);
}

it('matches the linear oracle globally and preserves interleaved block-constant features on replay', async () => {
  const fixture = createImportanceFixture();
  const input = {...fixture, metric: 'mse' as const};
  const global = {...input, blockIds: undefined};
  await withImportanceGraph(global, fixture, async run => {
    const result = await run();
    expectReference(result, computeReferenceImportance(global));
    expect(result.mean[0]).toBeGreaterThan(result.mean[2]);
    expect(result.mean[2]).toBeGreaterThan(0);
    expect(result.mean[1]).toBe(0);
    expect(result.standardDeviation[1]).toBe(0);
  });
  await withImportanceGraph(input, fixture, async run => {
    const first = await run();
    expectReference(first, computeReferenceImportance(input));
    expect(first.mean.slice(1)).toEqual([0, 0]);
    expect(first.standardDeviation.slice(1)).toEqual([0, 0]);
    expect(await run()).toEqual(first);

    const coefficients = fixture.coefficients.slice();
    coefficients[0] = 0;
    const withoutDominant = await run({coefficients});
    expectReference(
      withoutDominant,
      computeReferenceImportance({
        ...input,
        predict: getLinearReferencePredictor(coefficients, fixture.intercept)
      })
    );
    expect(withoutDominant.baselineScore).not.toBe(first.baselineScore);
    expect(withoutDominant.mean[0]).toBe(0);
    expect(withoutDominant.standardDeviation[0]).toBe(0);
    expect(await run({coefficients: fixture.coefficients})).toEqual(first);

    const features = input.features.slice();
    features[0] = 11;
    const withUpdatedFeatures = await run({features});
    expectReference(withUpdatedFeatures, computeReferenceImportance({...input, features}));
    expect(withUpdatedFeatures.baselineScore).not.toBe(first.baselineScore);
    expect(withUpdatedFeatures.mean[0]).not.toBe(first.mean[0]);
    expect(await run({features: input.features})).toEqual(first);

    const seed = [0x76543210, 0x10fedcba] as const;
    const reseeded = await run({seed});
    expectReference(reseeded, computeReferenceImportance({...input, seed}));
    expect(reseeded.mean[0]).not.toBe(first.mean[0]);

    const blockIds = Uint32Array.of(100, 7, 100, 0xffffffff, 13, 7, 100, 0xffffffff);
    expectReference(await run({blockIds}), computeReferenceImportance({...input, seed, blockIds}));
    const targets = input.targets.slice();
    targets[4] = NaN;
    expectReference(
      await run({targets}),
      computeReferenceImportance({...input, seed, blockIds, targets})
    );
    expect(
      await run({seed: input.seed, blockIds: fixture.blockIds, targets: input.targets})
    ).toEqual(first);
  });
});

it.each(getImportanceScoreRegressionCases())('$name', async ({input, model, expected}) => {
  await withImportanceGraph(input, model, async run => {
    const result = await run();
    expect(result).toEqual(expected);
    expectReference(result, computeReferenceImportance(input));
  });
});

it.each(getImportanceScoreLimitCases())('$name', async ({input, model}) => {
  await withImportanceGraph(input, model, async run => {
    expect(await run()).toEqual({
      baselineScore: NaN,
      mean: [NaN],
      standardDeviation: [NaN],
      validity: [0],
      complete: 0
    });
  });
});

it('measures lost accuracy for a forest that splits on only the first feature', async () => {
  const model = readScikitLearnForestModel({
    format: 'sklearn-forest',
    version: 1,
    estimator: 'RandomForestClassifier',
    n_features_in: 2,
    classes: ['first', 'second'],
    trees: [
      {
        children_left: [1, -1, -1],
        children_right: [2, -1, -1],
        feature: [0, -2, -2],
        threshold: [0.5, -2, -2],
        value: [
          [1, 1],
          [1, 0],
          [0, 1]
        ]
      }
    ]
  });
  const input: ReferenceInput = {
    featureCount: 2,
    repeatCount: 2,
    seed: [17, 29],
    metric: 'accuracy',
    features: Float32Array.of(0, 1, 500, -500),
    targets: Float32Array.of(0, 1),
    predict: (features, row) => Number(features[row] > 0.5)
  };
  await withImportanceGraph(input, model, async run => {
    const first = await run();
    expectReference(first, computeReferenceImportance(input));
    expect(first).toEqual({
      baselineScore: 0,
      mean: [0.5, 0],
      standardDeviation: [0.5, 0],
      validity: [1, 1],
      complete: 1
    });
    const reversed = Float32Array.of(1, 0);
    expectReference(
      await run({targets: reversed}),
      computeReferenceImportance({...input, targets: reversed})
    );
    const fractional = Float32Array.of(0.5, 1);
    expectReference(
      await run({targets: fractional}),
      computeReferenceImportance({...input, targets: fractional})
    );
  });
});

it('matches MAE on a fixed radix-size input with noncontiguous block rows', async () => {
  const rowCount = 263;
  const features = Float32Array.from({length: rowCount}, (_, row) => (row % 19) - 9);
  const coefficients = Float32Array.of(2);
  const intercept = 1;
  const input: ReferenceInput = {
    featureCount: 1,
    repeatCount: 2,
    seed: [17, 29],
    metric: 'mae',
    features,
    targets: features.map(value => 2 * value + 2),
    blockIds: Uint32Array.from({length: rowCount}, (_, row) =>
      row % 17 === 0 ? 0xffffffff : row % 5
    ),
    predict: getLinearReferencePredictor(coefficients, intercept)
  };
  await withImportanceGraph(input, {coefficients, intercept}, async run => {
    const result = await run();
    expectReference(result, computeReferenceImportance(input));
    expect(result.baselineScore).toBeCloseTo(1, 5);
    expect(result.mean[0]).toBeGreaterThan(1);
  });
});

it('keeps only usable features when a custom predictor fails on permuted rows', async () => {
  const input: ReferenceInput = {
    featureCount: 3,
    repeatCount: 2,
    seed: [17, 29],
    metric: 'mae',
    features: Float32Array.of(1, 5, 1, 5, 13, 17),
    targets: Float32Array.of(1, 5),
    predict: (features, row, rowCount) =>
      features[row] === features[row + rowCount] ? features[row] : NaN
  };
  const predictor: GPUPermutationImportancePredictor = {
    estimatedCommandNodeCount: 1,
    getCommandNodes(graph, {id, features, predictions, rowCount}) {
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'importance-test-predictor',
          variant: 'paired-input',
          invocationCount: rowCount,
          bindings: [
            getWGSLKernelBinding('features', features),
            getWGSLKernelBinding('predictions', predictions, 'read_write')
          ],
          body: /* wgsl */ `let first = features[featuresOffset + index];
  let second = features[featuresOffset + ${rowCount}u + index];
  var missing = 0x7fc00000u;
  predictions[predictionsOffset + index] = select(bitcast<f32>(missing), first, first == second);`
        })
      ];
    }
  };
  // Feature zero swaps the pair on repeat one. Feature one does not swap for this seed's two
  // repeats; feature two is ignored. Only feature zero invalidates its summary.
  await withImportanceGraph(input, predictor, async run => {
    const result = await run();
    expectReference(result, computeReferenceImportance(input));
    expect(result).toEqual({
      baselineScore: 0,
      mean: [NaN, 0, 0],
      standardDeviation: [NaN, 0, 0],
      validity: [0, 1, 1],
      complete: 0
    });
  });
});
