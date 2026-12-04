// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {
  getGPURasterNeuralFieldLayout,
  GPURasterNeuralField,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldDecodeProps,
  type GPURasterNeuralFieldProps,
  type GPURasterNeuralFieldTemporalFitProps
} from '../../../src/raster-analysis/neural-field/index';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateSpaceField,
  fitSpaceFieldReference,
  SPACE_FIELD_GRID,
  SPACE_FIELD_LEARNING_RATE,
  SPACE_FIELD_MODEL,
  SPACE_FIELD_TRUTH
} from './space-field-reference';

type AuditContext = ReturnType<typeof createKernelAuditContext>;

function makeFitProps({view}: AuditContext): GPURasterNeuralFieldTemporalFitProps {
  return {
    id: 'space-field',
    mode: 'fit',
    model: SPACE_FIELD_MODEL,
    grid: SPACE_FIELD_GRID,
    gridParameters: view('float32', 6),
    denseControls: view('float32', 5),
    frames: {
      layout: 'frame-major',
      values: view('float32', 12),
      mask: view('uint32', 6),
      observationTimes: view('uint32x2', 3),
      temporalContext: {
        encoding: 'int64-words',
        unit: 'nanosecond',
        epoch: 'unix',
        axis: {kind: 'irregular'}
      }
    },
    initialWeights: view('float32', 8),
    minibatchParameters: view('uint32', 3),
    adamParameters: view('float32', 6),
    batchSize: 6,
    maximumIterations: 1,
    output: {
      weights: view('float32', 8),
      timeNormalization: view('uint32x2', 2),
      lossHistory: view('float32', 2),
      status: {
        complete: view('uint32', 1),
        approximation: view('uint32', 1),
        iterationCount: view('uint32', 1),
        converged: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        invalidCount: view('uint32', 1)
      }
    }
  };
}

function makeDecodeProps(
  {view}: AuditContext,
  fit: GPURasterNeuralField
): GPURasterNeuralFieldDecodeProps {
  return {
    ...fit.fittedModel!,
    id: 'space-decode',
    mode: 'decode',
    grid: SPACE_FIELD_GRID,
    gridParameters: view('float32', 6),
    queryTime: view('uint32x2', 1),
    output: {
      values: view('float32', 4),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
}

it('matches closed-form endpoint and between-frame equations and reduces full-batch loss', () => {
  const first = evaluateSpaceField(SPACE_FIELD_TRUTH, 0);
  expect(first[0]).toBeCloseTo(0.125 - Math.sin(0.25), 14);
  expect(first[3]).toBeCloseTo(0.75 - 0.5 * Math.sin(0.25), 14);
  expect(evaluateSpaceField(SPACE_FIELD_TRUTH, 12)[0]).toBeCloseTo(0.125 + Math.sin(0.5), 14);
  expect(evaluateSpaceField(SPACE_FIELD_TRUTH, 6)[2]).toBeCloseTo(0.125 + Math.sin(0.625), 14);

  const {weights, history} = fitSpaceFieldReference();
  const middleResidual = Math.sin(5 / 16) - Math.sin(7 / 16);
  const laterResidual = Math.sin(5 / 12) - Math.sin(3 / 4);
  const lateResidual = -Math.sin(0.5);
  // The two early observations have zero residual. For each of the other three accepted
  // observations the band residuals are r and -r/2, divided by ten values for the MSE.
  const expectedLoss = (1.25 * (middleResidual ** 2 + laterResidual ** 2 + lateResidual ** 2)) / 10;
  const temporalGradient =
    0.25 *
    ((middleResidual * Math.cos(5 / 16)) / 4 +
      laterResidual * Math.cos(5 / 12) * (2 / 3) +
      lateResidual);
  const expectedTemporalWeight =
    0.25 - (SPACE_FIELD_LEARNING_RATE * temporalGradient) / (1 + Math.abs(temporalGradient));
  expect(history[0]).toBeCloseTo(expectedLoss, 7);
  expect(weights[2]).toBeCloseTo(expectedTemporalWeight, 7);
  expect(history[1]).toBeLessThan(history[0]);
});

it('keeps spatial layouts and adds one input to SIREN or one coefficient per Fourier projection', () => {
  const planar = {...SPACE_FIELD_MODEL, temporalLayout: undefined};
  expect(getGPURasterNeuralFieldLayout(planar)).toMatchObject({featureCount: 2, parameterCount: 7});
  expect(getGPURasterNeuralFieldLayout(SPACE_FIELD_MODEL)).toMatchObject({
    featureCount: 3,
    parameterCount: 8
  });
  const sphere = {...SPACE_FIELD_MODEL, coordinateFrame: 'unit-sphere'} as const;
  expect(getGPURasterNeuralFieldLayout(sphere)).toMatchObject({featureCount: 4, parameterCount: 9});
  const fourier = {...SPACE_FIELD_MODEL, encoding: {kind: 'fourier', frequencyCount: 2}} as const;
  const {frequencies} = initializeGPURasterNeuralField(fourier);
  const spatial = initializeGPURasterNeuralField({...fourier, temporalLayout: undefined});
  expect(frequencies).toHaveLength(6);
  expect([frequencies![0], frequencies![1], frequencies![3], frequencies![4]]).toEqual(
    Array.from(spatial.frequencies!)
  );
  // Independent Philox4x32 ten-round calculation for seed [0, 0] yielded word pairs
  // (7ffeed64, dda2a16c) and (05d2dd7e, 24ca4084). Box–Muller at scale 0.5,
  // rounded to float32, gives these exact temporal words.
  const frequencyWords = new Uint32Array(frequencies!.buffer, frequencies!.byteOffset, 6);
  expect([frequencyWords[2], frequencyWords[5]]).toEqual([0x3ec86aaa, 0x3f5a0bc8]);
  expect(getGPURasterNeuralFieldLayout(fourier)).toMatchObject({
    featureCount: 4,
    frequencyValueCount: 6
  });
});

it('refuses hidden writable status destinations in fit and decode', () => {
  const context = createKernelAuditContext('space-field-status-refusals');
  try {
    const fit = makeFitProps(context);
    const decode = makeDecodeProps(context, new GPURasterNeuralField(fit));
    function withHiddenOverflow<Status extends object>(status: Status): Status {
      return Object.defineProperty({...status}, 'overflow', {
        value: context.view('uint32', 1),
        enumerable: false
      });
    }
    expect(
      () =>
        new GPURasterNeuralField({
          ...fit,
          output: {...fit.output, status: withHiddenOverflow(fit.output.status)}
        })
    ).toThrow('space-field output.status.overflow has no writer');
    expect(
      () =>
        new GPURasterNeuralField({
          ...decode,
          output: {...decode.output, status: withHiddenOverflow(decode.output.status)}
        })
    ).toThrow('space-decode output.status.overflow has no writer');
  } finally {
    context.device.destroy();
  }
});

it('refuses incompatible time modes, frame shapes, time context and normalization ports', () => {
  const context = createKernelAuditContext('space-field-refusals');
  try {
    const {view} = context;
    const fit = makeFitProps(context);
    const rejectFit = (changes: object, message: RegExp) =>
      expect(
        () => new GPURasterNeuralField({...fit, ...changes} as GPURasterNeuralFieldProps)
      ).toThrow(message);
    const rejectFrames = (changes: object, message: RegExp) =>
      rejectFit({frames: {...fit.frames, ...changes}}, message);
    rejectFit(
      {model: {...fit.model, temporalLayout: 'sequence'}},
      /^space-field model.temporalLayout must be aligned-frames or omitted/
    );
    rejectFit(
      {model: {...fit.model, temporalLayout: undefined}},
      /^space-field frames must be omitted/
    );
    rejectFit(
      {frames: undefined},
      /^space-field frames must supply frame-major values and observationTimes/
    );
    rejectFit({bands: []}, /^space-field bands must be omitted/);
    rejectFrames({layout: 'cell-major'}, /^space-field frames.layout must be frame-major/);
    rejectFrames(
      {observationTimes: view('uint32', 6)},
      /^space-field frames.observationTimes must be packed, uint32-aligned uint32x2/
    );
    rejectFrames(
      {observationTimes: view('uint32x2', 1)},
      /^space-field frames.observationTimes.length must be an integer/
    );
    rejectFrames(
      {observationTimes: view('uint32x2', 2 ** 19 + 1)},
      /^space-field frames observation count/
    );
    rejectFrames({values: view('float32', 11)}, /^space-field frames.values must have 12 rows/);
    rejectFrames({mask: view('uint32', 12)}, /^space-field frames.mask must have 6 rows/);
    rejectFrames({temporalContext: undefined}, /^space-field frames.temporalContext must describe/);
    rejectFrames(
      {temporalContext: {...fit.frames.temporalContext, encoding: 'float32-relative'}},
      /^space-field frames.temporalContext.encoding must be int64-words/
    );
    rejectFrames(
      {temporalContext: {...fit.frames.temporalContext, axis: {kind: 'regular', step: 1}}},
      /^space-field frames.temporalContext.axis.kind must be irregular/
    );
    rejectFit({batchSize: 7}, /^space-field batchSize must be an integer/);
    rejectFit(
      {output: {...fit.output, timeNormalization: undefined}},
      /^space-field output.timeNormalization must hold 2/
    );
    rejectFit(
      {output: {...fit.output, timeNormalization: view('uint32x2', 1)}},
      /^space-field output.timeNormalization must have 2 rows/
    );
    rejectFit(
      {
        model: {...fit.model, temporalLayout: undefined},
        frames: undefined,
        bands: ['first', 'second'].map(id => ({
          id,
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', 2)}
        })),
        batchSize: 2,
        initialWeights: view('float32', 7),
        output: {...fit.output, weights: view('float32', 7)}
      },
      /^space-field output.timeNormalization must be omitted/
    );
    const aliasedNormalization = context.graph.createDataView(fit.frames.observationTimes.buffer, {
      format: 'uint32x2',
      length: 2
    });
    rejectFit(
      {output: {...fit.output, timeNormalization: aliasedNormalization}},
      /^space-field outputs must not share buffers with inputs: output.timeNormalization conflicts with frames.observationTimes/
    );

    const decode = makeDecodeProps(context, new GPURasterNeuralField(fit));
    const rejectDecode = (changes: Partial<GPURasterNeuralFieldDecodeProps>, message: RegExp) =>
      expect(() => new GPURasterNeuralField({...decode, ...changes})).toThrow(message);
    rejectDecode({queryTime: undefined}, /^space-decode queryTime must hold 1/);
    rejectDecode({queryTime: view('uint32x2', 2)}, /^space-decode queryTime must have 1 row/);
    rejectDecode({timeNormalization: undefined}, /^space-decode timeNormalization must hold 2/);
    rejectDecode({temporalContext: undefined}, /^space-decode temporalContext must describe/);
    rejectDecode(
      {model: {...decode.model, temporalLayout: undefined}},
      /^space-decode queryTime, timeNormalization and temporalContext must be omitted/
    );
  } finally {
    context.device.destroy();
  }
});

it('snapshots the declared time context and uses observation indices and gate validity in WGSL', () => {
  const context = createKernelAuditContext('space-field-graph');
  try {
    const props = makeFitProps(context);
    const temporalContext: GPUTemporalContext = {...props.frames.temporalContext};
    const frames = {...props.frames, temporalContext};
    const fit = new GPURasterNeuralField({...props, frames});
    frames.observationTimes = context.view('uint32x2', 2);
    temporalContext.unit = 'second';
    expect(fit.fittedModel?.temporalContext?.unit).toBe('nanosecond');
    expect(fit.fittedModel?.timeNormalization).toBe(props.output.timeNormalization);
    expect(fit.compression?.sourceValueCount).toBe(12);
    const fitNodes = fit.getCommandNodes(context.graph);
    const decode = new GPURasterNeuralField(makeDecodeProps(context, fit));
    const decodeNodes = decode.getCommandNodes(context.graph);
    expect(fitNodes.length).toBeLessThanOrEqual(fit.estimatedCommandNodeCount);
    expect(decodeNodes.length).toBeLessThanOrEqual(decode.estimatedCommandNodeCount);
    expect(fitNodes.find(node => node.id.endsWith('round-0-coordinates'))?.condition?.source).toBe(
      'gpu'
    );
    const kernels = getGPUCommandNodeKernelSources(
      [...fitNodes, ...decodeNodes].filter(
        node => node.workload?.operation === 'GPURasterNeuralField'
      )
    );
    for (const {id, source, constants} of kernels) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    const getSource = (id: string) => kernels.find(kernel => kernel.id === id)?.source;
    expect(getSource('space-field-normalize-time')).toContain(
      'let endpoint = rasterAxisWords(2u);'
    );
    expect(getSource('space-field-round-0-coordinates')).toContain(
      'let cell = observationIndex % 2u;'
    );
    expect(getSource('space-field-round-0-coordinates')).toContain(
      'let frameIndex = observationIndex / 2u;'
    );
    expect(getSource('space-field-reset-dispatches')).toContain(
      '&& timeInvalid[timeInvalidOffset] == 0u'
    );
    expect(getSource('space-decode-normalize-time')).toContain(
      'timeWordsDifferenceToF32(endpoint, origin)'
    );
  } finally {
    context.device.destroy();
  }
});
