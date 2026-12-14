// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPURasterEmbeddingHeadLayout,
  GPURasterEmbeddingHead,
  type GPURasterEmbeddingHeadClassificationOutput,
  type GPURasterEmbeddingHeadFitOutput,
  type GPURasterEmbeddingHeadFitProps,
  type GPURasterEmbeddingHeadInferenceProps
} from '../../../src/raster-analysis/embedding-head/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  FIT_CLASSIFIER,
  FIT_CLASSIFIER_WEIGHTS,
  FIT_REGRESSION,
  FIT_REGRESSION_ROWS,
  FIT_REGRESSION_TARGETS,
  FIT_REGRESSION_WEIGHTS,
  GRID,
  LINEAR_CLASSIFIER,
  LINEAR_CLASSIFIER_WEIGHTS,
  TWO_LAYER_REGRESSION,
  TWO_LAYER_REGRESSION_WEIGHTS,
  VALIDITY,
  VECTORS,
  fitEmbeddingHeadOnCPU,
  inferEmbeddingHeadOnCPU
} from './embedding-head-reference';

type ClassificationProps = GPURasterEmbeddingHeadInferenceProps & {
  model: typeof LINEAR_CLASSIFIER;
  output: GPURasterEmbeddingHeadClassificationOutput;
};

function inferenceProps(context: KernelAuditContext): ClassificationProps {
  const {view} = context;
  return {
    id: 'test-head',
    mode: 'inference',
    grid: {...GRID, affine: [...GRID.affine]},
    model: LINEAR_CLASSIFIER,
    vectors: view('float32', 12),
    validity: view('uint32', 6),
    weights: view('float32', 9),
    fitComplete: view('uint32', 1),
    output: {
      probabilities: Array.from({length: 3}, () => view('float32', 6)),
      labels: view('uint32', 6),
      validity: view('uint32', 6),
      status: {complete: view('uint32', 1)}
    }
  };
}

function fitProps(context: KernelAuditContext): GPURasterEmbeddingHeadFitProps {
  const {view} = context;
  return {
    id: 'test-fit',
    mode: 'fit',
    grid: GRID,
    model: FIT_CLASSIFIER,
    vectors: view('float32', 12),
    validity: view('uint32', 6),
    pixelRows: view('uint32', 8),
    targets: view('uint32', 8),
    initialWeights: view('float32', FIT_CLASSIFIER_WEIGHTS.length),
    adamParameters: view('float32', 6),
    maximumIterations: 3,
    output: {
      weights: view('float32', FIT_CLASSIFIER_WEIGHTS.length),
      lossHistory: view('float32', 4),
      status: {
        complete: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

it('refuses invalid raster metadata, head widths, output shapes and aliases before declaring work', () => {
  const context = createKernelAuditContext('embedding-head-inference-construction');
  const {view} = context;
  try {
    const props = inferenceProps(context);
    const reject = (change: Partial<GPURasterEmbeddingHeadInferenceProps>, message: RegExp) =>
      expect(
        () =>
          new GPURasterEmbeddingHead({...props, ...change} as GPURasterEmbeddingHeadInferenceProps)
      ).toThrow(message);

    reject({mode: 'wrong' as 'inference'}, /^test-head mode must be inference or fit/);
    reject(
      {grid: undefined as unknown as typeof GRID},
      /^test-head grid must supply dimensions and affine/
    );
    reject({grid: {...GRID, height: 0}}, /^test-head grid dimensions must be positive integers/);
    reject(
      {grid: {...GRID, width: 1_048_577}},
      /^test-head grid pixel count must be at most 1048576/
    );
    reject(
      {grid: {...GRID, affine: [0, 0, 1, 0, 0, 2]}},
      /^test-head grid.affine must be invertible/
    );
    reject(
      {grid: {...GRID, affine: [1, 0, 1, 0, 1, NaN]}},
      /^test-head grid affine must be six finite values/
    );
    reject(
      {grid: {...GRID, pixelInterpretation: 'bad' as 'area'}},
      /^test-head grid.pixelInterpretation must be area or point/
    );
    reject({grid: {...GRID, level: -1}}, /^test-head grid.level must be a non-negative integer/);
    reject(
      {grid: {...GRID, levelZeroOrigin: [0, Infinity]}},
      /^test-head grid.levelZeroOrigin must contain two finite coordinates/
    );
    reject(
      {model: {...props.model, kind: 'bad' as 'classification'}},
      /^test-head model.kind must be classification or regression/
    );
    reject(
      {model: {...props.model, dimensions: 1025}},
      /^test-head model.dimensions must be an integer in \[1, 1024\]/
    );
    reject(
      {model: {...props.model, classCount: 0}},
      /^test-head model.classCount must be an integer in \[1, 64\]/
    );
    reject(
      {model: {kind: 'regression', dimensions: 2, bandCount: 65}},
      /^test-head model.bandCount must be an integer in \[1, 64\]/
    );
    reject(
      {model: {...props.model, hiddenWidths: 3 as unknown as number[]}},
      /^test-head model.hiddenWidths must be an array/
    );
    reject(
      {model: {...props.model, hiddenWidths: [2, 2, 2]}},
      /^test-head model.hiddenWidths.length must be an integer in \[0, 2\]/
    );
    reject(
      {model: {...props.model, hiddenWidths: [65]}},
      /^test-head model.hiddenWidths\[0\] must be an integer in \[1, 64\]/
    );
    reject(
      {vectors: view('uint32', 12) as unknown as GraphDataView<'float32'>},
      /^test-head vectors must be packed, uint32-aligned float32/
    );
    reject({vectors: view('float32', 11)}, /^test-head vectors must have 12 rows/);
    reject({weights: view('float32', 8)}, /^test-head weights must have 9 rows/);
    reject({validity: view('uint32', 5)}, /^test-head validity must have 6 rows/);
    reject({fitComplete: view('uint32', 2)}, /^test-head fitComplete must have 1 rows/);
    reject(
      {output: {...props.output, probabilities: []}},
      /^test-head output.probabilities must contain 3 band views/
    );
    const shrinkingBands = [...props.output.probabilities];
    Object.defineProperty(shrinkingBands, 0, {
      get: () => {
        shrinkingBands.length = 1;
        return props.output.probabilities[0];
      }
    });
    reject(
      {output: {...props.output, probabilities: shrinkingBands}},
      /^test-head output.probabilities must contain 3 band views/
    );
    const growingWidths = [2, 2];
    Object.defineProperty(growingWidths, 0, {
      get: () => {
        growingWidths[2] = 2;
        return 2;
      }
    });
    reject(
      {model: {...props.model, hiddenWidths: growingWidths}},
      /^test-head model.hiddenWidths.length must be an integer in \[0, 2\]/
    );
    reject(
      {output: {...props.output, labels: view('uint32', 5)}},
      /^test-head output.labels must have 6 rows/
    );
    reject(
      {output: {...props.output, validity: view('uint32', 5)}},
      /^test-head output.validity must have 6 rows/
    );
    reject(
      {
        output: {
          ...props.output,
          probabilities: [view('float32', 5), ...props.output.probabilities.slice(1)]
        }
      },
      /^test-head output.probabilities\[0\] must have 6 rows/
    );
    reject(
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /^test-head output.status.complete must have 1 rows/
    );
    reject(
      {
        output: {
          ...props.output,
          status: undefined as unknown as ClassificationProps['output']['status']
        }
      },
      /^test-head output.status must supply the declared uint32 scalars/
    );
    const extraStatus = {...props.output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status: extraStatus}},
      /^test-head output.status.overflow has no writer; supported fields: complete/
    );
    reject(
      {output: {...props.output, labels: props.validity!}},
      /^test-head outputs must not share buffers with inputs: output.labels conflicts with validity/
    );
    expect(getAuditResourceCounts(context).nodes).toBe(0);
  } finally {
    context.device.destroy();
  }
});

it('validates labelled fit layouts and command topology and retains captured graph views', () => {
  const context = createKernelAuditContext('embedding-head-fit-construction');
  const {view, graph} = context;
  try {
    const props = fitProps(context);
    const reject = (change: Partial<GPURasterEmbeddingHeadFitProps>, message: RegExp) =>
      expect(
        () => new GPURasterEmbeddingHead({...props, ...change} as GPURasterEmbeddingHeadFitProps)
      ).toThrow(message);
    reject({maximumIterations: 65}, /^test-fit maximumIterations must be an integer in \[0, 64\]/);
    reject(
      {pixelRows: view('uint32', 0)},
      /^test-fit pixelRows.length must be an integer in \[1, 4096\]/
    );
    reject(
      {pixelRows: view('uint32', 4097)},
      /^test-fit pixelRows.length must be an integer in \[1, 4096\]/
    );
    reject(
      {pixelRows: view('float32', 8) as unknown as GraphDataView<'uint32'>},
      /^test-fit pixelRows must be packed, uint32-aligned uint32/
    );
    reject({targets: view('uint32', 7)}, /^test-fit targets must have 8 rows/);
    reject(
      {targets: view('float32', 8)},
      /^test-fit targets must be packed, uint32-aligned uint32/
    );
    reject({initialWeights: view('float32', 13)}, /^test-fit initialWeights must have 12 rows/);
    reject({adamParameters: view('float32', 5)}, /^test-fit adamParameters must have 6 rows/);
    reject(
      {output: {...props.output, weights: view('float32', 11)}},
      /^test-fit output.weights must have 12 rows/
    );
    reject(
      {output: {...props.output, lossHistory: view('float32', 3)}},
      /^test-fit output.lossHistory must have 4 rows/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {...props.output.status, iterationCount: view('uint32', 2)}
        }
      },
      /^test-fit output.status.iterationCount must have 1 rows/
    );
    for (const field of [
      'complete',
      'invalidCount',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ] as const) {
      const missingField: Partial<GPURasterEmbeddingHeadFitOutput['status']> = {
        ...props.output.status
      };
      delete missingField[field];
      reject(
        {
          output: {
            ...props.output,
            status: missingField as GPURasterEmbeddingHeadFitOutput['status']
          }
        },
        new RegExp(`^test-fit output\\.status\\.${field} must be one packed view`)
      );
    }
    const wideModel = {...FIT_CLASSIFIER, dimensions: 1024, hiddenWidths: [64]};
    const wideLayout = getGPURasterEmbeddingHeadLayout(wideModel);
    reject(
      {
        model: wideModel,
        vectors: view('float32', 6 * wideModel.dimensions),
        pixelRows: view('uint32', 4096),
        targets: view('uint32', 4096),
        initialWeights: view('float32', wideLayout.parameterCount),
        maximumIterations: 64,
        output: {
          ...props.output,
          weights: view('float32', wideLayout.parameterCount),
          lossHistory: view('float32', 65)
        }
      },
      /^test-fit fit multiplyAccumulateCount must be at most 5000000000/
    );

    const fit = new GPURasterEmbeddingHead(props);
    const capturedWeightBuffer = props.output.weights.buffer;
    props.maximumIterations = 1;
    props.output.weights = view('float32', 12);
    const nodes = fit.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(fit.estimatedCommandNodeCount);
    const gather = nodes.find(node => node.id.endsWith('-gather-labelled-pixels'));
    expect(gather?.type === 'compute' && gather.kernel?.source).toMatch(
      /if \(usable\).*mask\[maskOffset \+ pixel\]/
    );
    const finalRound = nodes.find(node => node.id.endsWith('-certify-loss-round-3'));
    expect(finalRound?.condition?.source).toBe('gpu');
    expect(nodes.some(node => node.id.endsWith('-adam-update-round-3'))).toBe(false);
    const reset = nodes.find(node => node.id === 'test-fit-reset');
    expect(
      reset?.resources?.some(
        resource =>
          'buffer' in resource &&
          'buffer' in resource.buffer &&
          resource.buffer.buffer === capturedWeightBuffer
      )
    ).toBe(true);
    const controls = nodes.filter(node =>
      /-(adam-(control|update)|gate-next)-round-/.test(node.id)
    );
    expect(controls).toHaveLength(3 * 3 + 1);
    for (const control of controls) expect(control.condition?.source).toBe('gpu');
    const firstAdvance = controls.find(node => node.id.endsWith('-gate-next-round-0'));
    const firstAdam = controls.find(node => node.id.endsWith('-adam-control-round-0'));
    const secondAdam = controls.find(node => node.id.endsWith('-adam-control-round-1'));
    expect(firstAdvance?.condition).toMatchObject({
      buffer: expect.objectContaining({id: 'test-fit-even-round-dispatch'})
    });
    expect(firstAdam?.condition).toMatchObject({
      buffer: expect.objectContaining({id: 'test-fit-even-round-dispatch'})
    });
    expect(secondAdam?.condition).toMatchObject({
      buffer: expect.objectContaining({id: 'test-fit-odd-round-dispatch'})
    });
    const firstAdamUpdate = controls.find(node => node.id.endsWith('-adam-update-round-0'));
    const firstAdvanceSource =
      firstAdvance?.type === 'compute' ? firstAdvance.kernel?.source : undefined;
    expect(firstAdvanceSource).toMatch(/adamDispatch\[adamDispatchOffset\] = 0u/);
    const advanceBuffer =
      firstAdvance?.condition?.source === 'gpu' && firstAdvance.condition.buffer;
    const updateBuffer =
      firstAdamUpdate?.condition?.source === 'gpu' && firstAdamUpdate.condition.buffer;
    expect(advanceBuffer).not.toBe(updateBuffer);
  } finally {
    context.device.destroy();
  }
});

it.each([256, 257])('bounds a zero-budget declaration with %i labelled observations', rowCount => {
  const context = createKernelAuditContext(`embedding-head-count-${rowCount}`);
  try {
    const props = fitProps(context);
    const contributor = new GPURasterEmbeddingHead({
      ...props,
      model: FIT_REGRESSION,
      pixelRows: context.view('uint32', rowCount),
      targets: context.view('float32', 2 * rowCount),
      initialWeights: context.view('float32', 6),
      maximumIterations: 0,
      output: {
        ...props.output,
        weights: context.view('float32', 6),
        lossHistory: context.view('float32', 1)
      }
    });
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id === 'test-fit-count-labelled-pixels-finalize')).toBe(true);
    expect(nodes.find(node => node.id.endsWith('-certify-loss-round-0'))?.condition?.source).toBe(
      'gpu'
    );
  } finally {
    context.device.destroy();
  }
});

it('carries the captured affine, shared validity and band order into the borrowed raster', () => {
  const context = createKernelAuditContext('embedding-head-raster-construction');
  try {
    const props = inferenceProps(context);
    const head = new GPURasterEmbeddingHead(props);
    const priorFirstBand = props.output.probabilities[0];
    props.grid.affine = [1, 0, 0, 0, 1, 0];
    props.output.probabilities = props.output.probabilities.slice().reverse();
    expect(head.raster?.metadata).toEqual(GRID);
    expect(head.raster?.getPixelWorldPosition(1, 1)).toEqual([103.75, 195.125]);
    expect(head.raster?.getBand('probability-0').storage).toEqual({
      kind: 'buffer',
      values: priorFirstBand
    });
    expect(head.raster?.getBand('labels').validity).toBe(props.output.validity);
    expect(head.getCommandNodes(context.graph).length).toBeLessThanOrEqual(
      head.estimatedCommandNodeCount
    );
    expect(
      getGPURasterEmbeddingHeadLayout(TWO_LAYER_REGRESSION).layers.map(layer => [
        layer.weightOffset,
        layer.biasOffset
      ])
    ).toEqual([
      [0, 4],
      [6, 12],
      [15, 21]
    ]);
  } finally {
    context.device.destroy();
  }
});

it('checks independent inference against hand-calculated logits, ReLU layers and no-data', () => {
  const classification = inferEmbeddingHeadOnCPU(
    LINEAR_CLASSIFIER,
    VECTORS,
    LINEAR_CLASSIFIER_WEIGHTS,
    VALIDITY
  );
  expect(classification.labels).toEqual([0, 1, 0xffffffff, 0xffffffff, 0, 2]);
  expect(classification.validity).toEqual([1, 1, 0, 0, 1, 1]);
  expect(classification.bands[0][0]).toBeCloseTo(1 / (2 + Math.exp(-3)), 10);
  expect(classification.bands[2][1]).toBeCloseTo(1 / (1 + Math.exp(2) + Math.exp(-2)), 10);
  expect(classification.bands[0][2]).toBeNaN();
  const regression = inferEmbeddingHeadOnCPU(
    TWO_LAYER_REGRESSION,
    VECTORS,
    TWO_LAYER_REGRESSION_WEIGHTS,
    VALIDITY
  );
  expect(regression.bands.map(band => band.slice(0, 2))).toEqual([
    [2.75, 6.75],
    [10.25, 1.25]
  ]);
  expect(regression.bands.map(band => band[5])).toEqual([3.25, 9.75]);
});

it('checks the fit oracle against hand-calculated MSE, Adam signs and a zero update budget', () => {
  const adam = {learningRate: 0.05, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, tolerance: 0};
  const fit = (maximumIterations: number) =>
    fitEmbeddingHeadOnCPU(
      FIT_REGRESSION,
      VECTORS,
      VALIDITY,
      FIT_REGRESSION_ROWS,
      FIT_REGRESSION_TARGETS,
      FIT_REGRESSION_WEIGHTS,
      maximumIterations,
      adam
    );
  const initial = fit(0);
  expect(initial.history[0]).toBeCloseTo(5.6425 / 6, 7);
  expect(initial.weights).toEqual(Array.from(FIT_REGRESSION_WEIGHTS));
  expect(initial.status).toEqual({
    complete: 1,
    invalidCount: 4,
    iterationCount: 0,
    converged: 0,
    iterationLimitReached: 1
  });
  const after = fit(1);
  const handCalculated = [0.55, -0.25, 0.3, 0.35, 0.15, -0.35];
  after.weights.forEach((weight, index) => expect(weight).toBeCloseTo(handCalculated[index], 6));
  expect(after.history[1]).toBeLessThan(after.history[0]);
});

it('checks cross-entropy and the first Adam update at an exact class tie', () => {
  const fitted = fitEmbeddingHeadOnCPU(
    {kind: 'classification', dimensions: 1, classCount: 2},
    Float32Array.of(2),
    Uint32Array.of(1),
    Uint32Array.of(0),
    Uint32Array.of(1),
    new Float32Array(4),
    1,
    {learningRate: 0.1, beta1: 0.9, beta2: 0.999, epsilon: 1e-8, tolerance: 0}
  );
  expect(fitted.history[0]).toBeCloseTo(Math.log(2), 12);
  fitted.weights.forEach((weight, index) => {
    expect(weight).toBeCloseTo(index % 2 === 0 ? -0.1 : 0.1, 7);
  });
  // The first step separates logits by 0.6 on the labelled row.
  expect(fitted.history[1]).toBeCloseTo(Math.log1p(Math.exp(-0.6)), 7);
});
