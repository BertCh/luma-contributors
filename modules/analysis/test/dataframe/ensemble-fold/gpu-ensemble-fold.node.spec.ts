// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  getGPUEnsembleFoldParameterValues,
  getGPUEnsembleFoldPercentileValues,
  getGPUEnsembleFoldStateLengths,
  GPUEnsembleFold,
  type GPUEnsembleFoldConfiguration,
  type GPUEnsembleFoldOutput,
  type GPUEnsembleFoldProps,
  type GPUEnsembleFoldSettings,
  type GPUEnsembleFoldState,
  type GPUEnsembleFoldThreshold
} from '../../../src/dataframe-analysis/ensemble-fold';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {computeEnsembleFoldOracle, getLinearPercentile} from './ensemble-fold-oracle';

type Reset = Extract<GPUEnsembleFoldProps, {phase: 'reset'}>;
type Fold = Extract<GPUEnsembleFoldProps, {phase: 'fold'}>;
type Finalize = Extract<GPUEnsembleFoldProps, {phase: 'finalize'}>;

function createFixture(percentileCount = 1) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const configuration: GPUEnsembleFoldConfiguration = {
    cellCount: 3,
    binCount: 8,
    maximumIterations: 3,
    thresholdCount: 1
  };
  const view = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(
      graph.importBuffer({id: name, byteLength: length * 4, usage: Buffer.STORAGE}),
      {
        format,
        length
      }
    );
  const lengths = getGPUEnsembleFoldStateLengths(configuration);
  const state: GPUEnsembleFoldState = {
    moments: view('moments', 'uint32', lengths.moments),
    histogram: view('histogram', 'uint32', lengths.histogram),
    exceedanceCounts: view('exceedance', 'uint32', lengths.exceedanceCounts),
    control: view('control', 'uint32', lengths.control),
    parameters: view('ensemble-parameters', 'uint32', lengths.parameters)
  };
  const output: GPUEnsembleFoldOutput = {
    validCount: view('valid-count', 'uint32', 3),
    validity: view('validity', 'uint32', 3),
    minimum: view('minimum', 'float32', 3),
    maximum: view('maximum', 'float32', 3),
    mean: view('mean', 'float32', 3),
    variance: view('variance', 'float32', 3),
    standardDeviation: view('standard-deviation', 'float32', 3),
    exceedanceProbability: view('probability', 'float32', 3),
    percentiles: view('percentiles', 'float32', 3 * percentileCount),
    status: {
      approximation: view('approximation', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      iterationCount: view('iteration-count', 'uint32', 1),
      iterationLimitReached: view('iteration-limit-reached', 'uint32', 1)
    }
  };
  const fold: Fold = {
    phase: 'fold',
    configuration,
    state,
    values: view('values', 'float32', 3),
    mask: view('mask', 'uint32', 3)
  };
  const finalize: Finalize = {
    phase: 'finalize',
    configuration,
    state,
    percentileParameters: view('parameters', 'uint32', percentileCount),
    output
  };
  const reset: Reset = {
    phase: 'reset',
    configuration,
    state,
    parameters: view('reset-parameters', 'uint32', lengths.parameters)
  };
  return {device, graph, fold, finalize, reset, view};
}

it('checks the schema and parameter bounds by name', () => {
  const {device, fold} = createFixture();
  try {
    const reject = (configuration: Partial<GPUEnsembleFoldConfiguration>, message: string) => {
      expect(
        () =>
          new GPUEnsembleFold({...fold, configuration: {...fold.configuration, ...configuration}})
      ).toThrow(`ensemble-fold ${message}`);
    };
    reject({cellCount: 0}, 'configuration.cellCount must be an integer in [1, 4294967294]');
    reject(
      {maximumIterations: 65536},
      'configuration.maximumIterations must be an integer in [0, 65535]'
    );
    reject({binCount: 65}, 'configuration.binCount must be an integer in [1, 64]');
    reject({thresholdCount: 17}, 'configuration.thresholdCount must be an integer in [0, 16]');
    reject({cellCount: 715827883}, 'state.moments.length must be at most 4294967294');
    reject(
      {cellCount: 67108864, binCount: 64},
      'state.histogram.length must be at most 4294967294'
    );
    reject(
      {
        cellCount: 268435456,
        binCount: 1,
        thresholdCount: 16
      },
      'state.exceedanceCounts.length must be at most 4294967294'
    );

    expect(getGPUEnsembleFoldStateLengths(fold.configuration)).toEqual({
      moments: 21,
      histogram: 24,
      exceedanceCounts: 3,
      control: 3,
      parameters: 17
    });
    expect(Array.from(getGPUEnsembleFoldPercentileValues([0, 0.25, 0.5, 1]))).toEqual([
      0, 4194304, 8388608, 16777216
    ]);
    expect(() => getGPUEnsembleFoldPercentileValues([])).toThrow(
      'ensemble-fold percentiles.length must be an integer in [1, 16]'
    );
    expect(() => getGPUEnsembleFoldPercentileValues([1 + Number.EPSILON])).toThrow(
      'ensemble-fold percentiles[0] must be a finite fraction in [0, 1]'
    );
  } finally {
    device.destroy();
  }
});

it('rejects inconsistent, aliased and nonpersistent graph ports, and names the phase', () => {
  const {device, graph, fold, finalize, reset, view} = createFixture();
  try {
    expect(
      () => new GPUEnsembleFold({...fold, configuration: undefined} as unknown as Fold)
    ).toThrow('ensemble-fold configuration must supply the ensemble schema');
    expect(() => new GPUEnsembleFold({...fold, state: undefined} as unknown as Fold)).toThrow(
      'ensemble-fold state must supply the imported state views'
    );
    expect(
      () => new GPUEnsembleFold({...finalize, output: undefined} as unknown as Finalize)
    ).toThrow('ensemble-fold output must supply the finalize destinations');
    expect(() => new GPUEnsembleFold({...reset, parameters: fold.state.parameters})).toThrow(
      'ensemble-fold outputs must not share buffers with inputs: state.parameters conflicts with parameters'
    );
    expect(
      () => new GPUEnsembleFold({...reset, parameters: view('short-parameters', 'uint32', 16)})
    ).toThrow('ensemble-fold parameters must have 17 rows');
    const badState = (state: Partial<GPUEnsembleFoldState>, message: string) => {
      expect(() => new GPUEnsembleFold({...fold, state: {...fold.state, ...state}})).toThrow(
        `ensemble-fold ${message}`
      );
    };
    const badOutput = (output: Partial<GPUEnsembleFoldOutput>, message: string) => {
      expect(
        () => new GPUEnsembleFold({...finalize, output: {...finalize.output, ...output}})
      ).toThrow(`ensemble-fold ${message}`);
    };
    badState({exceedanceCounts: undefined}, 'state.exceedanceCounts must be present exactly when');
    badState(
      {histogram: view('short-histogram', 'uint32', 23)},
      'state.histogram must have 24 rows'
    );
    badState(
      {control: createTransientView(graph, 'transient-control', 'uint32', 3)},
      'state.control must be an imported view'
    );
    badState(
      {control: fold.state.exceedanceCounts},
      'state.exceedanceCounts chunk 0 and state.control chunk 0 aligned binding byte ranges must not overlap'
    );
    expect(
      () => new GPUEnsembleFold({...fold, values: view('short-values', 'float32', 2)})
    ).toThrow('ensemble-fold values must have 3 rows');
    expect(
      () =>
        new GPUEnsembleFold({
          ...fold,
          mask: view('bad-mask', 'float32', 3) as unknown as Fold['mask']
        })
    ).toThrow(/ensemble-fold mask.*uint32/);
    expect(() => new GPUEnsembleFold({...fold, mask: fold.state.control})).toThrow(
      'ensemble-fold outputs must not share buffers with inputs: state.control conflicts with mask'
    );
    badOutput({mean: undefined}, 'output.mean must be one packed float32 view');
    badOutput({status: undefined}, 'output.status must supply all four status views');
    badOutput(
      {percentiles: undefined},
      'output.percentiles and percentileParameters must be supplied together'
    );
    badOutput(
      {validCount: finalize.output.validity},
      'output.validCount chunk 0 and output.validity chunk 0 aligned binding byte ranges must not overlap'
    );
    badOutput(
      {validCount: fold.state.control},
      'outputs must not share buffers with inputs: output.validCount conflicts with state.control'
    );
    badOutput(
      {status: {...finalize.output.status, complete: view('wrong-status-length', 'uint32', 2)}},
      'output.status.complete must have 1 rows'
    );
    badOutput(
      {status: {...finalize.output.status, ...{overflow: finalize.output.status.complete}}},
      'output.status.overflow has no writer'
    );
    expect(
      () =>
        new GPUEnsembleFold({
          ...finalize,
          percentileParameters: view('too-many-queries', 'uint32', 17)
        })
    ).toThrow('ensemble-fold percentileParameters.length must be an integer in [1, 16]');
    expect(() => new GPUEnsembleFold({...fold, phase: 'bogus'} as unknown as Fold)).toThrow(
      'ensemble-fold phase must be one of reset, fold, finalize'
    );
    expect(() => new GPUEnsembleFold(fold).getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'ensemble-fold views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  false,
  true
])('rejects read-only parameters in the writable state arena (separate handles: %s)', separateHandles => {
  const {device, graph, fold} = createFixture();
  const arena = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const momentHandle = graph.importBuffer(
      {id: 'moment-arena', byteLength: arena.byteLength, usage: arena.usage},
      arena
    );
    const parameterHandle = separateHandles
      ? graph.importBuffer(
          {id: 'parameter-arena', byteLength: arena.byteLength, usage: arena.usage},
          arena
        )
      : momentHandle;
    const state = {
      ...fold.state,
      moments: graph.createDataView(momentHandle, {format: 'uint32', length: 21}),
      parameters: graph.createDataView(parameterHandle, {
        format: 'uint32',
        length: 17,
        byteOffset: 256
      })
    };
    expect(() => graph.add(new GPUEnsembleFold({...fold, state}))).toThrow(
      'ensemble-fold state.moments must not share a buffer with read-only state.parameters in one dispatch'
    );
  } finally {
    arena.destroy();
    device.destroy();
  }
});

it('can add a six-binding fold after rejecting a seven-binding fold on the same graph', () => {
  const {device, graph, fold} = createFixture();
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 6});
    expect(() => graph.add(new GPUEnsembleFold(fold))).toThrow(
      'GPUEnsembleFold: kernel ensemble-fold-fold binds 7 storage buffers, more than the device limit of 6'
    );
    graph.add(new GPUEnsembleFold({...fold, mask: undefined}));
  } finally {
    device.destroy();
  }
});

it('requires a probability destination exactly when thresholds are configured', () => {
  const {device, graph, finalize, view} = createFixture();
  try {
    const {output} = finalize;
    expect(
      () =>
        new GPUEnsembleFold({...finalize, output: {...output, exceedanceProbability: undefined}})
    ).toThrow(
      'ensemble-fold output.exceedanceProbability must be present exactly when configuration.thresholdCount is positive'
    );
    const configuration = {...finalize.configuration, thresholdCount: 0};
    const noThresholds = {
      ...finalize,
      configuration,
      state: {
        ...finalize.state,
        exceedanceCounts: undefined,
        parameters: view(
          'no-threshold-parameters',
          'uint32',
          getGPUEnsembleFoldStateLengths(configuration).parameters
        )
      }
    };
    expect(() => new GPUEnsembleFold(noThresholds)).toThrow(
      'ensemble-fold output.exceedanceProbability must be present exactly when configuration.thresholdCount is positive'
    );
    const kernels = getGPUCommandNodeKernelSources(
      new GPUEnsembleFold({
        ...noThresholds,
        output: {...output, exceedanceProbability: undefined}
      }).getCommandNodes(graph)
    );
    expect(kernels.map(kernel => kernel.id)).not.toContain('ensemble-fold-probabilities');
  } finally {
    device.destroy();
  }
});

it('records bounded kernels and keeps nested construction inputs stable', () => {
  const {device, graph, fold, finalize, reset} = createFixture();
  try {
    const constructedFold = new GPUEnsembleFold(fold);
    const constructedFinalize = new GPUEnsembleFold(finalize);
    const constructedReset = new GPUEnsembleFold(reset);
    Object.assign(fold.configuration, {cellCount: 19, maximumIterations: 99, thresholdCount: 4});
    const originalComplete = finalize.output.status.complete;
    Object.assign(finalize.output.status, {complete: finalize.output.status.approximation});
    const foldNodes = constructedFold.getCommandNodes(graph);
    const finalizeNodes = constructedFinalize.getCommandNodes(graph);
    for (const [nodes, estimate] of [
      [constructedReset.getCommandNodes(graph), constructedReset.estimatedCommandNodeCount],
      [foldNodes, constructedFold.estimatedCommandNodeCount],
      [finalizeNodes, constructedFinalize.estimatedCommandNodeCount]
    ] as const) {
      expect(nodes.length).toBe(estimate);
      for (const kernel of getGPUCommandNodeKernelSources(nodes)) {
        const reflection = new WgslReflect(kernel.source);
        expect(reflection.entry.compute).toHaveLength(1);
        expect(reflection.storage.length).toBeLessThanOrEqual(8);
      }
    }
    expect(foldNodes[1].condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    const [reserve, update] = getGPUCommandNodeKernelSources(foldNodes);
    expect(reserve.constants['MAXIMUM_ITERATIONS']).toBe(3);
    expect(update.source).toContain('const THRESHOLD_COUNT = 1u;');
    expect(update.source).toContain('let thresholdKey = ensembleParameters[');
    expect(update.source).toContain('upperBoundHistogramEdge');
    expect(update.source).toContain('addUint64');
    expect(update.source).not.toContain('atomicAdd(');
    expect(
      finalizeNodes
        .flatMap(node => node.resources ?? [])
        .map(resource => ('buffer' in resource ? resource.buffer : null))
    ).toContain(originalComplete);
  } finally {
    device.destroy();
  }
});

it('validates each percentile word in the maximum query shape', () => {
  const percentileCount = 16;
  const {device, graph, finalize} = createFixture(percentileCount);
  try {
    const [status] = getGPUCommandNodeKernelSources(
      new GPUEnsembleFold(finalize).getCommandNodes(graph).slice(-1)
    );
    const checkedWords = Array.from(
      status.source.matchAll(/parameters\[parametersOffset \+ (\d+)u\] <= 16777216u/g),
      match => Number(match[1])
    );
    expect(checkedWords).toEqual(Array.from({length: percentileCount}, (_, index) => index));
  } finally {
    device.destroy();
  }
});

it('uses finite unmasked values, strict exceedance, total-scenario probability and population variance', () => {
  const scenarios = [
    {values: Float32Array.of(-2, 0, NaN, 99), mask: Uint32Array.of(1, 1, 1, 1)},
    {values: Float32Array.of(0, 2, Infinity, 3), mask: Uint32Array.of(1, 8, 1, 0)},
    {values: Float32Array.of(4, 3, 7, -4), mask: Uint32Array.of(1, 0, 0, 1)}
  ];
  const result = computeEnsembleFoldOracle(
    scenarios,
    4,
    [-4, 4],
    4,
    [0, 2],
    [0, 0.25, 0.5, 0.75, 1]
  );
  expect(result[0]).toMatchObject({
    validCount: 3,
    histogram: [0, 1, 1, 1],
    minimum: -2,
    maximum: 4,
    exceedanceCounts: [1, 1],
    percentiles: [-2, -1, 0, 2, 4]
  });
  expect(result[0].mean).toBeCloseTo(2 / 3, 12);
  expect(result[0].variance).toBeCloseTo(56 / 9, 12);
  expect(result[1]).toMatchObject({validCount: 2, variance: 1, exceedanceProbability: [1 / 3, 0]});
  expect(result[2]).toMatchObject({
    validCount: 0,
    mean: NaN,
    percentiles: [NaN, NaN, NaN, NaN, NaN]
  });
  expect(result[3]).toMatchObject({
    outsideRange: true,
    validCount: 2,
    minimum: -4,
    maximum: 99,
    mean: 47.5,
    variance: 2652.25,
    exceedanceProbability: [1 / 3, 1 / 3]
  });
  expect(getLinearPercentile([0, 5, 10, 50], 0.9)).toBeCloseTo(38, 12);
});

it('validates numeric ensemble settings without making them part of the graph shape', () => {
  const configuration = {cellCount: 1, maximumIterations: 2, binCount: 8, thresholdCount: 2};
  const settings: GPUEnsembleFoldSettings = {
    histogramRange: [0, 8],
    momentUnitExponent: 0,
    thresholds: [
      {name: 'first', value: 0},
      {name: 'second', value: 1}
    ]
  };
  const reject = (overrides: Partial<GPUEnsembleFoldSettings>, message: string) => {
    expect(() =>
      getGPUEnsembleFoldParameterValues(configuration, {...settings, ...overrides})
    ).toThrow(`ensemble-fold ${message}`);
  };
  reject({momentUnitExponent: -63}, 'settings.momentUnitExponent must be an integer in [-62, 48]');
  reject({momentOrigin: Infinity}, 'settings.momentOrigin must be a finite number');
  reject(
    {histogramRange: [0] as unknown as [number, number]},
    'settings.histogramRange must contain two endpoints'
  );
  reject({histogramRange: [NaN, 1]}, 'settings.histogramRange[0] must be a finite number');
  reject({histogramRange: [0, Infinity]}, 'settings.histogramRange[1] must be a finite number');
  reject(
    {histogramRange: [1, 1 + 2 ** -31]},
    'settings.histogramRange must be strictly increasing in float32'
  );
  reject({histogramRange: [1, 1 + 2 ** -22]}, 'settings.histogramRange needs bin width >=');
  reject({thresholds: []}, 'settings.thresholds must have 2 entries');
  reject(
    {
      thresholds: [
        {name: ' ', value: 0},
        {name: 'valid', value: 1}
      ]
    },
    'settings.thresholds[0].name must be nonempty and unique'
  );
  reject(
    {
      thresholds: [
        {name: 'same', value: 0},
        {name: 'same', value: 1}
      ]
    },
    'settings.thresholds[1].name must be nonempty and unique'
  );
  reject(
    {
      thresholds: [
        {name: 'first', value: 0},
        {name: 'second', value: Infinity}
      ]
    },
    'settings.thresholds[1].value must be a finite number'
  );
  const sparse = new Array<GPUEnsembleFoldThreshold>(2);
  sparse[0] = {name: 'first', value: 0};
  reject({thresholds: sparse}, 'settings.thresholds[1] must supply a named threshold');
});

it('packs only snapshotted threshold entries and compares against the original threshold number', () => {
  const {device, fold, reset} = createFixture();
  try {
    const thresholds: GPUEnsembleFoldThreshold[] = [];
    thresholds.push({
      name: 'boundary',
      get value() {
        thresholds.push({name: 'appended after capture', value: 5});
        return 1 - 2 ** -26;
      }
    });
    const packed = getGPUEnsembleFoldParameterValues(fold.configuration, {
      histogramRange: [0, 8],
      momentUnitExponent: 0,
      thresholds
    });
    expect(thresholds).toHaveLength(2);
    expect(packed).toHaveLength(reset.parameters.length);
    // The float32 immediately below 1 has ordered key 0xbf7fffff.
    expect(packed.at(-1)).toBe(0xbf7fffff);
    expect(() => new GPUEnsembleFold(reset)).not.toThrow();
    const scenarios = [{values: Float32Array.of(1)}, {values: Float32Array.of(9)}];
    expect(
      computeEnsembleFoldOracle(scenarios, 1, [0, 8], 8, [8, 1 - 2 ** -26, 1], [0.5])[0]
    ).toMatchObject({
      validCount: 2,
      maximum: 9,
      mean: 5,
      variance: 16,
      exceedanceProbability: [0.5, 1, 0.5],
      percentiles: [5],
      outsideRange: true
    });
    const width = 2 ** -126;
    expect(getLinearPercentile([0, 1.875 * width, 3.875 * width], 11 / 16) / width).toBe(2.625);
  } finally {
    device.destroy();
  }
});
