// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import type {RasterRunLayer, RunBuffer} from '../../../../../website/src/gpu/runs/define-run';
import neuralFieldRun from '../../../../../website/src/gpu/runs/entries/raster-bands-indices/raster-neural-field';
import {getGPUAdamStepParameterValues} from '../../../src/analysis-core/kernels/adam-step-parameters';
import {
  GPURasterNeuralField,
  getGPURasterNeuralFieldGridParameterValues,
  getGPURasterNeuralFieldLayout,
  initializeGPURasterNeuralField,
  type GPURasterNeuralFieldFitProps,
  type GPURasterNeuralFieldDecodeProps
} from '../../../src/raster-analysis/neural-field';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  ANALYTIC_NEURAL_FIELD_CASES,
  makeAnalyticNeuralFieldCase,
  makeMaskedNeuralFieldCase,
  makeMinibatchNeuralFieldCase,
  makeSingleBandNeuralFieldCase,
  makeSirenPaddingCase
} from './neural-field-cases';
import {
  decodeNeuralFieldReference,
  fitNeuralFieldReference,
  getUnitPeakPSNR,
  makeUnitRasterGrid
} from './neural-field-reference';

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: (specification: unknown) => specification
}));

function fitProps(context: KernelAuditContext, fourier = false): GPURasterNeuralFieldFitProps {
  const {view} = context;
  const model = {
    bandCount: 1,
    hiddenWidths: [3],
    encoding: fourier ? {kind: 'fourier' as const, frequencyCount: 2} : {kind: 'siren' as const}
  };
  const layout = getGPURasterNeuralFieldLayout(model);
  return {
    id: 'field-test',
    mode: 'fit',
    grid: makeUnitRasterGrid(3, 2),
    model,
    bands: [{id: 'band', format: 'float32', storage: {kind: 'buffer', values: view('float32', 6)}}],
    gridParameters: view('float32', 6),
    denseControls: view('float32', layout.controlCount),
    frequencies: fourier ? view('float32', layout.frequencyValueCount) : undefined,
    initialWeights: view('float32', layout.parameterCount),
    minibatchParameters: view('uint32', 3),
    adamParameters: view('float32', 6),
    batchSize: 4,
    maximumIterations: 3,
    output: {
      weights: view('float32', layout.parameterCount),
      lossHistory: view('float32', 4),
      status: {
        approximation: view('uint32', 1),
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        invalidCount: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1)
      }
    }
  };
}

it('refuses invalid modes, context, iteration and layout limits with the contributor ID', () => {
  const context = createKernelAuditContext('neural-field-refusals');
  const {view, device} = context;
  try {
    const props = fitProps(context);
    const reject = (overrides: Partial<GPURasterNeuralFieldFitProps>, message: RegExp) =>
      expect(() => new GPURasterNeuralField({...props, ...overrides})).toThrow(message);
    reject({mode: 'other' as 'fit'}, /^field-test mode must be fit or decode/);
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^field-test .*longitude-latitude/
    );
    reject(
      {grid: {...props.grid, width: 0}},
      /^field-test grid dimensions must be positive integers/
    );
    reject(
      {grid: {...props.grid, width: 2048, height: 1024}},
      /^field-test grid cell count.*1048576/
    );
    reject(
      {grid: {...props.grid, pixelInterpretation: 'unsupported' as 'point'}},
      /^field-test grid.pixelInterpretation must be area or point/
    );
    reject(
      {grid: {...props.grid, affine: [1, 0, NaN, 0, -1, 0]}},
      /^field-test grid affine must be six finite values/
    );
    reject({model: {...props.model, bandCount: 17}}, /^field-test model.bandCount.*1.*16/);
    reject(
      {model: {...props.model, encoding: {kind: 'other' as 'siren'}}},
      /^field-test model.encoding.kind must be fourier or siren/
    );
    reject(
      {model: {...props.model, hiddenWidths: []}},
      /^field-test model.hiddenWidths.length.*1.*4/
    );
    reject(
      {model: {...props.model, hiddenWidths: [513]}},
      /^field-test model.hiddenWidths\[0\].*1.*512/
    );
    reject(
      {model: {...props.model, hiddenWidths: [512, 512]}},
      /^field-test parameterCount.*100000/
    );
    reject(
      {model: {...props.model, encoding: {kind: 'fourier', frequencyCount: 257}}},
      /^field-test model.encoding.frequencyCount.*1.*256/
    );
    reject(
      {
        model: {
          ...props.model,
          encoding: {kind: 'fourier', frequencyCount: 256},
          hiddenWidths: [194]
        }
      },
      /^field-test storedParameterCount .*100000/
    );
    reject({batchSize: 7}, /^field-test batchSize.*1.*6/);
    reject({maximumIterations: 0}, /^field-test maximumIterations.*1.*512/);
    reject({maximumIterations: 513}, /^field-test maximumIterations.*1.*512/);
    reject({bands: []}, /^field-test bands must contain 1 raster bands/);
    reject(
      {bands: [{...props.bands[0], format: 'uint32' as 'float32'}]},
      /^field-test bands\[0\] must be a float32 buffer band/
    );
    reject(
      {bands: [{...props.bands[0], storage: {kind: 'buffer', values: view('float32', 7)}}]},
      /^field-test bands\[0\].storage.values must have 6 rows/
    );
    reject(
      {bands: [{...props.bands[0], validity: view('uint32', 5)}]},
      /^field-test bands\[0\].validity must have 6 rows/
    );
    reject(
      {bands: [{...props.bands[0], scale: 1e50}]},
      /^field-test bands\[0\].scale must be a finite/
    );
    reject(
      {bands: [{...props.bands[0], offset: 1e50}]},
      /^field-test bands\[0\].offset must be a finite/
    );
    reject(
      {bands: [{...props.bands[0], noDataValue: Infinity}]},
      /^field-test bands\[0\].noDataValue must be a finite/
    );
    reject(
      {gridParameters: view('uint32', 6) as unknown as GraphDataView<'float32'>},
      /^field-test gridParameters.*packed.*float32/
    );
    reject({denseControls: view('float32', 4)}, /^field-test denseControls must have 5 rows/);
    reject(
      {frequencies: view('float32', 2)},
      /^field-test frequencies is required for fourier and must be omitted for siren/
    );
    reject(
      {model: {...props.model, encoding: {kind: 'fourier', frequencyCount: 2}}},
      /^field-test frequencies is required for fourier/
    );
    reject({initialWeights: view('float32', 12)}, /^field-test initialWeights must have 13 rows/);
    reject({adamParameters: view('float32', 5)}, /^field-test adamParameters must have 6 rows/);
    reject(
      {minibatchParameters: view('uint32', 2)},
      /^field-test minibatchParameters must have 3 rows/
    );
    reject(
      {output: {...props.output, lossHistory: view('float32', 3)}},
      /^field-test output.lossHistory must have 4 rows/
    );
    reject(
      {output: {...props.output, weights: props.initialWeights}},
      /^field-test outputs must not share buffers with inputs.*output.weights.*initialWeights/
    );
    reject(
      {
        output: {...props.output, status: {...props.output.status, invalidCount: view('uint32', 3)}}
      },
      /^field-test output.status.invalidCount must have 1 rows/
    );
    const extraStatus = {...props.output.status, count: view('uint32', 1)};
    reject(
      {output: {...props.output, status: extraStatus}},
      /^field-test output.status supports only/
    );
    reject(
      {
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.approximation}
        }
      },
      /^field-test .*output.status.(complete|approximation).*overlap/
    );

    const decode: GPURasterNeuralFieldDecodeProps = {
      id: props.id,
      mode: 'decode',
      grid: props.grid,
      model: props.model,
      gridParameters: props.gridParameters,
      denseControls: props.denseControls,
      weights: props.output.weights,
      output: {
        values: view('float32', 6),
        status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
      }
    };
    expect(() => new GPURasterNeuralField({...decode, weights: view('float32', 14)})).toThrow(
      /^field-test weights must have 13 rows/
    );
    expect(() => new GPURasterNeuralField({...decode, fitComplete: view('uint32', 2)})).toThrow(
      /^field-test fitComplete must have 1 rows/
    );
    expect(
      () =>
        new GPURasterNeuralField({
          ...decode,
          output: {...decode.output, values: view('float32', 5)}
        })
    ).toThrow(/^field-test output.values must have 6 rows/);
  } finally {
    device.destroy();
  }
});

it('bounds unrolled commands and uses actual GPU dispatch conditions for dense evaluation', () => {
  const context = createKernelAuditContext('neural-field-graph');
  try {
    const props = fitProps(context, true);
    const contributor = new GPURasterNeuralField(props);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(contributor.compression).toEqual({
      cellCount: 6,
      sourceValueCount: 6,
      parameterCount: 19,
      storedParameterCount: 23,
      ratio: 6 / 23
    });
    const matrices = nodes.filter(node => node.workload?.operation === 'GPUMatMul');
    expect(matrices.length).toBeGreaterThan(0);
    expect(matrices.every(node => node.condition?.source === 'gpu')).toBe(true);
    const roundNodes = nodes.filter(node => node.id.includes('-round-'));
    const controls = roundNodes.filter(node => node.id.endsWith('-adam-control'));
    const advance = roundNodes.filter(node => node.id.endsWith('-advance'));
    expect(controls).toHaveLength(props.maximumIterations + 1);
    expect(advance).toHaveLength(props.maximumIterations);
    expect(roundNodes.every(node => node.condition?.source === 'gpu')).toBe(true);
    expect(nodes.find(node => node.id.endsWith('-reset-dispatches'))?.condition).toBeUndefined();
    expect(nodes.some(node => node.workload?.operation === 'GPUCompaction')).toBe(true);
    const ownKernels = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.workload?.operation === 'GPURasterNeuralField')
    );
    for (const {id, source, constants} of ownKernels) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    expect(ownKernels.find(kernel => kernel.id.endsWith('-masked-residual'))?.source).toContain(
      'index >= activeCount * BAND_COUNT'
    );
    const decode = new GPURasterNeuralField({
      id: 'field-decode',
      mode: 'decode',
      grid: props.grid,
      model: props.model,
      gridParameters: props.gridParameters,
      denseControls: props.denseControls,
      frequencies: props.frequencies,
      weights: props.output.weights,
      fitComplete: props.output.status.complete,
      output: {
        values: context.view('float32', 6),
        status: {complete: context.view('uint32', 1), approximation: context.view('uint32', 1)}
      }
    });
    const decodeNodes = decode.getCommandNodes(context.graph);
    expect(decodeNodes.length).toBeLessThanOrEqual(decode.estimatedCommandNodeCount);
    const missingValueKernels = [
      ...ownKernels,
      ...getGPUCommandNodeKernelSources(
        decodeNodes.filter(node => node.workload?.operation === 'GPURasterNeuralField')
      )
    ];
    for (const id of [
      'field-test-reset-loss',
      'field-test-round-0-fourier',
      'field-test-round-0-publish-loss',
      'field-test-round-3-publish-loss',
      'field-decode-fourier',
      'field-decode-publish'
    ]) {
      const source = missingValueKernels.find(kernel => kernel.id === id)?.source;
      expect(source, id).toMatch(/fn getNaN\(\) -> f32/);
      expect(source, id).not.toMatch(/bitcast<f32>\(\s*0x7fc00000u\s*\)/);
    }
    for (const node of [...nodes, ...decodeNodes]) {
      // Compile the real graph dependencies and resource lifetimes without creating a GPU pipeline.
      context.graph.add({...node, compile: () => ({encode: () => {}})});
    }
    const compiled = context.graph.compile();
    try {
      const schedule = compiled.preflight.nodes.map(node => node.id);
      expect(schedule).toContain('field-test-certificate');
      const stages = [
        'reset-dispatches',
        'round-0-adam-control',
        'round-0-copy-adam-dispatch',
        'round-0-adam-update',
        'round-0-check-optimizer',
        'round-0-advance',
        'round-1-coordinates'
      ];
      const stageOffsets = stages.map(stage => schedule.indexOf(`field-test-${stage}`));
      expect(stageOffsets.every(offset => offset >= 0)).toBe(true);
      expect(stageOffsets).toEqual([...stageOffsets].sort((left, right) => left - right));
      expect(schedule.indexOf('field-test-certificate')).toBeLessThan(
        schedule.indexOf('field-decode-certificate')
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    context.device.destroy();
  }
});

it('guards every workgroup in a multi-level packed loss reduction', () => {
  const context = createKernelAuditContext('neural-field-reduction');
  try {
    const props = fitProps(context);
    const nodes = new GPURasterNeuralField({
      ...props,
      grid: makeUnitRasterGrid(257, 1),
      bands: [{...props.bands[0], storage: {kind: 'buffer', values: context.view('float32', 257)}}],
      batchSize: 257
    }).getCommandNodes(context.graph);
    const reduction = nodes.filter(node => node.id.includes('round-0-sum-loss'));
    expect(reduction.map(node => node.workload?.maximumWorkgroupCount)).toEqual([2, 1, 1]);
    expect(reduction.every(node => node.condition?.source === 'gpu')).toBe(true);
    const [firstLevel, secondLevel] = reduction;
    expect(firstLevel.condition).not.toEqual(secondLevel.condition);
  } finally {
    context.device.destroy();
  }
});

it('refuses a deficient device before declaring graph resources', () => {
  const context = createKernelAuditContext('neural-field-device');
  try {
    const contributor = new GPURasterNeuralField(fitProps(context));
    const before = getAuditResourceCounts(context);
    Object.defineProperty(context.device, 'limits', {
      value: {...context.device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      /^field-test maxStorageBuffersPerShaderStage.*8/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('preflights the radius-zero band conversion at its per-axis dispatch boundary', () => {
  const context = createKernelAuditContext('neural-field-band-conversion');
  try {
    const props = fitProps(context);
    const limit = context.device.limits.maxComputeWorkgroupsPerDimension;
    const maximumWidth = 8 * limit;
    const makeFit = (width: number, hasValidity: boolean) =>
      new GPURasterNeuralField({
        ...props,
        id: hasValidity ? 'field-prevalidated' : props.id,
        grid: makeUnitRasterGrid(width, 1),
        bands: [
          {
            ...props.bands[0],
            storage: {kind: 'buffer', values: context.view('float32', width)},
            validity: hasValidity ? context.view('uint32', width) : undefined
          }
        ],
        batchSize: 1
      });
    const refused = makeFit(maximumWidth + 1, false);
    const before = getAuditResourceCounts(context);
    expect(() => refused.getCommandNodes(context.graph)).toThrow(
      /^field-test grid.width raster band conversion workgroups must be at most 65535/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(makeFit(maximumWidth, false).getCommandNodes(context.graph).length).toBeGreaterThan(0);
    expect(makeFit(maximumWidth + 1, true).getCommandNodes(context.graph).length).toBeGreaterThan(
      0
    );
  } finally {
    context.device.destroy();
  }
});

it('captures model topology, band storage and output status before the caller mutates them', () => {
  const context = createKernelAuditContext('neural-field-snapshot');
  try {
    const props = fitProps(context);
    const hiddenWidths = [3];
    const mutableGrid = {...props.grid};
    const output = {...props.output, status: {...props.output.status}};
    const bands = props.bands.map(band => ({...band, storage: {...band.storage}}));
    const contributor = new GPURasterNeuralField({
      ...props,
      grid: mutableGrid,
      model: {...props.model, hiddenWidths},
      bands,
      output
    });
    hiddenWidths[0] = 512;
    mutableGrid.width = 100;
    bands[0].storage.values = context.view('float32', 200);
    output.status.complete = context.view('uint32', 2);
    expect(() => contributor.getCommandNodes(context.graph)).not.toThrow();
    expect(contributor.layout.parameterCount).toBe(13);
    expect(contributor.compression?.cellCount).toBe(6);
  } finally {
    context.device.destroy();
  }
});

it('packs rotated, sheared and resampled grid centers in the same training frame', () => {
  const grid = {...makeUnitRasterGrid(2, 3), affine: [2, 0.5, 5e6, 0.25, -3, -2e6] as const};
  const finer = {...grid, width: 4, height: 6, affine: [1, 0.25, 5e6, 0.125, -1.5, -2e6] as const};
  expect(Array.from(getGPURasterNeuralFieldGridParameterValues(finer, grid))).toEqual([
    0.5,
    0,
    -0.75,
    0,
    Math.fround(1 / 3),
    Math.fround(-5 / 6)
  ]);
  const pointGrid = {...grid, pixelInterpretation: 'point' as const};
  expect(getGPURasterNeuralFieldGridParameterValues(pointGrid)).toEqual(
    getGPURasterNeuralFieldGridParameterValues(grid)
  );
  const nearlyParallel = {
    ...makeUnitRasterGrid(1, 1),
    affine: [1, 1, 0, 1, 1 + 2 ** -52, 0] as const
  };
  expect(Array.from(getGPURasterNeuralFieldGridParameterValues(nearlyParallel))).toEqual([
    2, 0, 0, 0, 2, 0
  ]);
  expect(getGPURasterNeuralFieldGridParameterValues({...nearlyParallel}, nearlyParallel)).toEqual(
    Float32Array.of(2, 0, 0, 0, 2, 0)
  );
  const areaOverPoint = getGPURasterNeuralFieldGridParameterValues(nearlyParallel, {
    ...nearlyParallel,
    pixelInterpretation: 'point'
  });
  expect(Array.from(areaOverPoint)).toEqual([2, 0, 1, 0, 2, 1]);
  const displacement = 2 ** -27;
  const pointReference = {
    ...makeUnitRasterGrid(1, 1),
    pixelInterpretation: 'point' as const,
    affine: [1, 1 - 3 * displacement, 0, 1 + 3 * displacement, 1, 0] as const
  };
  const translatedPoint = {
    ...pointReference,
    affine: [1, 1 - 3 * displacement, displacement, 1 + 3 * displacement, 1, displacement] as const
  };
  expect(getGPURasterNeuralFieldGridParameterValues(translatedPoint, pointReference)).toEqual(
    Float32Array.of(2, 0, 2 / 3, 0, 2, -2 / 3)
  );
  const singular = {...grid, affine: [1, 1, 0, 1, 1, 0] as const};
  expect(() => getGPURasterNeuralFieldGridParameterValues(finer, singular)).toThrow(
    /^raster-neural-field referenceGrid.affine must have a finite nonzero determinant/
  );
  expect(() =>
    getGPURasterNeuralFieldGridParameterValues(
      {...finer, coordinateReferenceSystem: {authority: 'test'}},
      grid
    )
  ).toThrow(/^raster-neural-field .*share a coordinate reference system/);
});

it('makes seeded Gaussian Fourier frequencies reproducible and scales them in cycles per coordinate unit', () => {
  const model = {
    bandCount: 1,
    hiddenWidths: [],
    encoding: {kind: 'fourier', frequencyCount: 3} as const
  };
  const seed = [120, 7] as const;
  const first = initializeGPURasterNeuralField(model, {seed, frequencyScale: 1});
  const replay = initializeGPURasterNeuralField(model, {seed, frequencyScale: 1});
  expect(first.frequencies).toEqual(replay.frequencies);
  expect(first.frequencies).not.toEqual(
    initializeGPURasterNeuralField(model, {seed: [120, 8], frequencyScale: 1}).frequencies
  );
  expect(initializeGPURasterNeuralField(model, {seed, frequencyScale: 2}).frequencies).toEqual(
    first.frequencies?.map(value => value * 2)
  );
  expect(() => initializeGPURasterNeuralField(model, {seed, frequencyScale: 0})).toThrow(
    /^raster-neural-field frequencyScale.*32/
  );
  expect(() => initializeGPURasterNeuralField(model, {seed: [-1, 0]})).toThrow(
    /^raster-neural-field seed\[0\].*4294967295/
  );
  expect(() => initializeGPURasterNeuralField(model, {sineFrequency: 4})).toThrow(
    /^raster-neural-field sineFrequency is only supported for siren/
  );
});

it('matches the hand-computed two-band Adam history with a single valid cell and padding', () => {
  const {fit} = makeMaskedNeuralFieldCase();
  const result = fitNeuralFieldReference(fit);
  expect(Array.from(result.history)).toEqual([1, 0.5625, 0.25]);
  expect(Array.from(result.weights.slice(-2))).toEqual([0.5, -0.5]);
  expect(result.status).toEqual({
    approximation: 1,
    complete: 1,
    converged: 0,
    invalidCount: 0,
    iterationCount: 2,
    iterationLimitReached: 1
  });
  const empty = fitNeuralFieldReference({
    ...fit,
    bands: fit.bands.map(band => ({...band, validity: new Uint32Array(4)}))
  });
  expect(empty.history.every(Number.isNaN)).toBe(true);
  expect(empty.status).toEqual({
    approximation: 1,
    complete: 0,
    converged: 0,
    invalidCount: 1,
    iterationCount: 0,
    iterationLimitReached: 0
  });
});

it('distinguishes an incorrectly scaled two-band MSE gradient on the first Adam update', () => {
  const {fit} = makeMaskedNeuralFieldCase();
  const result = fitNeuralFieldReference({
    ...fit,
    maximumIterations: 1,
    adamParameters: getGPUAdamStepParameterValues({
      learningRate: 0.25,
      beta1: 0,
      beta2: 0,
      epsilon: 1
    })
  });
  expect(Array.from(result.weights.slice(-2))).toEqual([0.125, -0.125]);
  expect(Array.from(result.history)).toEqual([1, 0.765625]);
});

it.each([63, 72])('computes the expected MSE for 256 residuals of 2^-%d in float64', exponent => {
  const {fit} = makeSingleBandNeuralFieldCase(new Float32Array(256).fill(2 ** -exponent));
  expect(fitNeuralFieldReference(fit).history[0]).toBe(2 ** (-2 * exponent));
});

it('rounds a mixed-magnitude MSE above the smallest float32 midpoint up', () => {
  const {fit} = makeSingleBandNeuralFieldCase(Float32Array.of(2 ** -74, 2 ** -90, 0, 0));
  expect(fitNeuralFieldReference(fit).history[0]).toBe(2 ** -149);
});

it('rejects an invalid model, phase, control, loss or optimizer state at the first failing evaluation', () => {
  const {fit} = makeSirenPaddingCase();
  const good = fitNeuralFieldReference(fit);
  expect(Array.from(good.history)).toEqual([0, 0]);
  expect(good.status).toMatchObject({complete: 1, invalidCount: 0, iterationCount: 1});
  const badBias = fit.initialWeights.slice();
  badBias[4] = NaN;
  const badPhase = fit.initialWeights.slice();
  badPhase[2] = 260;
  const badControl = fit.adamParameters.slice();
  badControl[4] = -1;
  const badSkipZeroGradient = fit.adamParameters.slice();
  badSkipZeroGradient[5] = 2;
  const {fit: fourier} = makeMinibatchNeuralFieldCase();
  for (const invalid of [
    {...fit, initialWeights: badBias},
    {...fit, initialWeights: badPhase},
    {...fit, adamParameters: badControl},
    {...fit, adamParameters: badSkipZeroGradient},
    {...fourier, frequencies: Float32Array.of(1e6, 0, 0, 0)}
  ]) {
    const result = fitNeuralFieldReference(invalid);
    expect(result.history.every(Number.isNaN)).toBe(true);
    expect(result.status).toMatchObject({
      iterationCount: 0,
      complete: 0,
      invalidCount: 1,
      iterationLimitReached: 0
    });
  }
  const {fit: overflowFit} = makeSingleBandNeuralFieldCase(Float32Array.of(1));
  const overflow = fitNeuralFieldReference({
    ...overflowFit,
    maximumIterations: 2,
    adamParameters: getGPUAdamStepParameterValues({learningRate: 3e38, beta1: 0, beta2: 0})
  });
  expect(Array.from(overflow.history)).toEqual([1, NaN, NaN]);
  expect(overflow.status).toMatchObject({
    iterationCount: 1,
    complete: 0,
    invalidCount: 1,
    iterationLimitReached: 0
  });
  const momentOverflow = fitNeuralFieldReference({
    ...overflowFit,
    maximumIterations: 2,
    initialWeights: Float32Array.of(0, 0, 0, 2 ** 80, 0)
  });
  expect(Array.from(momentOverflow.history)).toEqual([1, NaN, NaN]);
  expect(momentOverflow.status).toEqual(overflow.status);
  expect(fitNeuralFieldReference(fit)).toEqual(good);
});

it('uses one color scale on both sides of the neural-field curtain', () => {
  type BufferDescriptor = Pick<RunBuffer<'float32'>, 'id' | 'format'>;
  const {draw} = neuralFieldRun as unknown as {
    draw(state: {
      outputs: {source: BufferDescriptor; predictions: BufferDescriptor};
      interaction: {curtain: number};
      world: {width: number};
    }): readonly RasterRunLayer[];
  };
  const source = {id: 'source', format: 'float32'} as const;
  const predictions = {id: 'predictions', format: 'float32'} as const;
  const layers = draw({
    outputs: {source, predictions},
    interaction: {curtain: 2},
    world: {width: 5}
  });
  const colorScale = {ramp: 'sequential', alpha: 1, range: [0, 1]};
  expect(layers).toEqual([
    expect.objectContaining({...colorScale, values: source, clip: {side: 'left', x: 2}}),
    expect.objectContaining({...colorScale, values: predictions, clip: {side: 'right', x: 2}})
  ]);
  expect(layers.every(layer => !layer.context)).toBe(true);
});

it('cycles distinct minibatches without applying plateau convergence to incomparable losses', () => {
  const {fit} = makeMinibatchNeuralFieldCase();
  const partial = fitNeuralFieldReference(fit);
  const full = fitNeuralFieldReference({...fit, batchSize: 8});
  expect(partial.status).toMatchObject({iterationCount: 6, converged: 0, iterationLimitReached: 1});
  expect(full.status).toMatchObject({iterationCount: 1, converged: 1, iterationLimitReached: 0});
  expect(partial.history[0]).not.toBeCloseTo(full.history[0], 4);
  expect(full.history.slice(2).every(Number.isNaN)).toBe(true);
});

it.each(
  ANALYTIC_NEURAL_FIELD_CASES
)('fits and upsamples the analytic $name in the CPU oracle', settings => {
  const example = makeAnalyticNeuralFieldCase(settings);
  const result = fitNeuralFieldReference(example.fit);
  const decoded = decodeNeuralFieldReference(
    example.fit,
    example.decodeGrid.width,
    example.decodeGrid.height,
    example.decodeParameters,
    result.weights
  );
  expect(result.history[result.history.length - 1]).toBeLessThan(result.history[0] / 12);
  expect(getUnitPeakPSNR(decoded, example.expected)).toBeGreaterThan(example.minimumPSNR);
});
