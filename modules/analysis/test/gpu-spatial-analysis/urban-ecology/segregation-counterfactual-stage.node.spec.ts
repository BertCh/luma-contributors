// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {addSegregationCounterfactualRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual';
import {
  CPUSegregationCounterfactualOperation,
  GPUSegregationCounterfactualOperation,
  GPUSegregationCounterfactualTables,
  GPUTwoGroupSegregationChangeOperation,
  computeSegregationCounterfactualOnCPU,
  type SegregationCounterfactualOperationProps,
  type TwoGroupSegregationChangeOperationProps
} from '../../../src/gpu-spatial-analysis/landscape-ecology/segregation-counterfactual-stages/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BASELINE,
  COMPOSITION,
  COMPOSITION_DECOMPOSITION,
  COMPOSITION_INDICES,
  DUAL_COMPOSITION,
  EXTREME_COMPOSITION_INPUT,
  EXTREME_COMPOSITION_LEGACY,
  FINAL,
  SHARE,
  UNMATCHED_FINAL,
  ZERO_CORRECTION_BASELINE,
  ZERO_CORRECTION_COMPOSITION,
  ZERO_CORRECTION_FINAL,
  getDissimilarity
} from './segregation-counterfactual-oracle';

it.each([
  ['composition', COMPOSITION],
  ['dual-composition', DUAL_COMPOSITION],
  ['share', SHARE]
] as const)('maps tied distributions with the hand-computed %s policy', (method, expected) => {
  const result = computeSegregationCounterfactualOnCPU({baseline: BASELINE, final: FINAL, method});
  expect(result.compositionOnly).toEqual(expected.compositionOnly);
  expect(result.spatialOnly).toEqual(expected.spatialOnly);
  expect(Array.from(result.validity)).toEqual([1, 1]);
});

it('keeps a zero-size unit in the ranks and withholds both tables for an unmatched unit', () => {
  const zeroSize = computeSegregationCounterfactualOnCPU({
    baseline: Float32Array.of(0, 0, 2, 2),
    final: Float32Array.of(2, 6, 6, 2),
    method: 'composition'
  });
  expect(Array.from(zeroSize.compositionOnly)).toEqual([0, 0, 3, 1]);
  expect(Array.from(zeroSize.spatialOnly)).toEqual([2, 6, 4, 4]);
  expect(Array.from(zeroSize.validity)).toEqual([1, 1]);
  for (const final of [UNMATCHED_FINAL, Float32Array.of(1, 0, 1, 0, 1, 0, 1, 0)]) {
    const result = computeSegregationCounterfactualOnCPU({
      baseline: BASELINE,
      final,
      method: 'composition'
    });
    expect(Array.from(result.compositionOnly)).toEqual(Array(8).fill(NaN));
    expect(Array.from(result.spatialOnly)).toEqual(Array(8).fill(NaN));
    expect(Array.from(result.validity)).toEqual([0, 0]);
  }
});

it('withholds a share column with zero mapped mass and retains the reverse table', () => {
  const result = computeSegregationCounterfactualOnCPU({
    baseline: ZERO_CORRECTION_BASELINE,
    final: ZERO_CORRECTION_FINAL,
    method: 'share'
  });
  expect(result.compositionOnly).toEqual(ZERO_CORRECTION_COMPOSITION);
  expect(result.spatialOnly).toEqual(ZERO_CORRECTION_BASELINE);
  expect(Array.from(result.validity)).toEqual([0, 1]);
});

it('pins legacy composition cancellation at a 2^60-to-1 group ratio', () => {
  const result = computeSegregationCounterfactualOnCPU({
    baseline: EXTREME_COMPOSITION_INPUT,
    final: EXTREME_COMPOSITION_INPUT,
    method: 'composition'
  });
  expect(result.compositionOnly).toEqual(EXTREME_COMPOSITION_LEGACY);
  expect(result.spatialOnly).toEqual(EXTREME_COMPOSITION_LEGACY);
  expect(Array.from(result.validity)).toEqual([1, 1]);
  expect(getDissimilarity(result.compositionOnly)).toBeNaN();
});

it('checks the independent oracle for asymmetric, conserving Shapley terms', () => {
  const indices = [BASELINE, COMPOSITION.compositionOnly, COMPOSITION.spatialOnly, FINAL].map(
    getDissimilarity
  );
  indices.forEach((value, index) => expect(value).toBeCloseTo(COMPOSITION_INDICES[index], 14));
  const [baseline, compositionOnly, spatialOnly, final] = indices;
  expect((compositionOnly - baseline + (final - spatialOnly)) / 2).toBeCloseTo(
    COMPOSITION_DECOMPOSITION[1],
    14
  );
  expect((spatialOnly - baseline + (final - compositionOnly)) / 2).toBeCloseTo(
    COMPOSITION_DECOMPOSITION[2],
    14
  );
  expect(COMPOSITION_DECOMPOSITION[1]).toBeGreaterThan(0.06);
  expect(COMPOSITION_DECOMPOSITION[2]).toBeLessThan(-0.03);
});

const generationProps: SegregationCounterfactualOperationProps = {
  baseline: 'baseline',
  final: 'final',
  unitCount: 4,
  method: 'composition',
  output: {compositionOnly: 'composition', spatialOnly: 'spatial', validity: 'generatedValidity'}
};

it.each([
  GPUSegregationCounterfactualOperation,
  CPUSegregationCounterfactualOperation
])('%s rejects invalid graph names, count and method at construction', Operation => {
  expect(() => new Operation({...generationProps, unitCount: 0})).toThrow(
    /^segregation-counterfactual unitCount must be an integer in \[1,/
  );
  expect(() => Reflect.construct(Operation, [{...generationProps, method: 'invalid'}])).toThrow(
    /^segregation-counterfactual method must be 'composition', 'dual-composition' or 'share'/
  );
  expect(() => new Operation({...generationProps, final: ''})).toThrow(
    /^segregation-counterfactual inputs.final must be a non-empty graph value name/
  );
  expect(() => Reflect.construct(Operation, [{...generationProps, output: undefined}])).toThrow(
    /^segregation-counterfactual output must contain the population and validity names/
  );
  expect(
    () =>
      new Operation({
        ...generationProps,
        output: {...generationProps.output, spatialOnly: 'baseline'}
      })
  ).toThrow(/^segregation-counterfactual outputs.spatialOnly must name a graph value/);
  expect(
    () =>
      new Operation({
        ...generationProps,
        output: {...generationProps.output, validity: 'composition'}
      })
  ).toThrow(/^segregation-counterfactual outputs.validity must name a graph value/);
});

it('caps GPU generation and validates the pure CPU input shape', () => {
  expect(
    () => new GPUSegregationCounterfactualOperation({...generationProps, unitCount: 2049})
  ).toThrow(/^segregation-counterfactual unitCount must be an integer in \[1, 2048\]/);
  expect(() =>
    computeSegregationCounterfactualOnCPU({
      baseline: Float32Array.of(1),
      final: FINAL,
      method: 'composition'
    })
  ).toThrow(/^segregation-counterfactual baseline.length \/ 2 must be an integer/);
  expect(() =>
    computeSegregationCounterfactualOnCPU({
      baseline: BASELINE,
      final: Float32Array.of(1, 2),
      method: 'composition'
    })
  ).toThrow(/^segregation-counterfactual final counts must have 8 rows/);
});

it('validates packed caller views and publishes separate writes for the two tables', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const baseline = createTransientView(graph, 'baseline', 'float32x2', 4);
    const final = createTransientView(graph, 'final', 'float32x2', 4);
    const compositionOnly = createTransientView(graph, 'composed', 'float32x2', 4);
    const spatialOnly = createTransientView(graph, 'spatial', 'float32x2', 4);
    const validity = createTransientView(graph, 'validity', 'uint32', 2);
    const props = {
      baseline,
      final,
      method: 'share' as const,
      output: {compositionOnly, spatialOnly, validity}
    };
    const shortFinal = createTransientView(graph, 'short-final', 'float32x2', 3);
    const shortSpatial = createTransientView(graph, 'short-spatial', 'float32x2', 3);
    const shortValidity = createTransientView(graph, 'short-validity', 'uint32', 1);
    const strided = graph.createDataView(baseline.buffer, {
      format: 'float32x2',
      length: 2,
      byteStride: 16
    });
    expect(() =>
      Reflect.construct(GPUSegregationCounterfactualTables, [{...props, output: undefined}])
    ).toThrow(/^segregation-counterfactual output must contain both population views/);
    expect(() => new GPUSegregationCounterfactualTables({...props, final: shortFinal})).toThrow(
      /^segregation-counterfactual final must have 4 rows/
    );
    expect(() => new GPUSegregationCounterfactualTables({...props, baseline: strided})).toThrow(
      /^segregation-counterfactual baseline must be packed/
    );
    expect(
      () =>
        new GPUSegregationCounterfactualTables({
          ...props,
          output: {...props.output, spatialOnly: shortSpatial}
        })
    ).toThrow(/^segregation-counterfactual output.spatialOnly must have 4 rows/);
    expect(
      () =>
        new GPUSegregationCounterfactualTables({
          ...props,
          output: {...props.output, validity: shortValidity}
        })
    ).toThrow(/^segregation-counterfactual output.validity must have 2 rows/);
    expect(
      () =>
        new GPUSegregationCounterfactualTables({
          ...props,
          output: {...props.output, spatialOnly: compositionOnly}
        })
    ).toThrow(
      /^segregation-counterfactual compositionOnly and spatialOnly logical byte ranges must not overlap/
    );
    const producer = new GPUSegregationCounterfactualTables(props);
    const kernels = getGPUCommandNodeKernelSources(producer.getCommandNodes(graph));
    expect(kernels.map(kernel => kernel.id)).toEqual([
      'segregation-counterfactual-quantile-0',
      'segregation-counterfactual-quantile-1'
    ]);
    for (const [scenario, kernel] of kernels.entries()) {
      expect(kernel.source).toContain('let rank=(less+0.5*(equal+1.0))/4.0');
      expect(kernel.source).toContain(
        'let safeCorrection=select(vec2<f32>(1.0),correction,canNormalize);'
      );
      expect(kernel.source).toContain('var finiteResult=valid&&all(canNormalize);');
      expect(kernel.source).toContain(
        'result=select(vec2<f32>(missing),readMapped(unit)/safeCorrection*ownTotal,canNormalize);'
      );
      expect(kernel.source).toContain(`validity[validityOffset+${scenario}u]=u32(finiteResult);`);
    }
  } finally {
    device.destroy();
  }
});

it('keeps the direct recipe status views as aliases of the original packed destination', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const baseline = createTransientView(graph, 'baseline', 'float32x2', 4);
    const final = createTransientView(graph, 'final', 'float32x2', 4);
    const storage = createTransientView(graph, 'status-storage', 'uint32', 8);
    const validity = graph.createDataView(storage.buffer, {
      format: 'uint32',
      length: 4,
      byteOffset: 16
    });
    const result = addSegregationCounterfactualRecipe(graph, {
      baseline,
      final,
      supportId: 'four-units',
      method: 'composition',
      output: {validity}
    });
    expect(result.outputs.validity).toBe(validity);
    expect(result.outputs.compositionOnly).toBe(result.counterfactuals.compositionOnly);
    expect(result.outputs.spatialOnly).toBe(result.counterfactuals.spatialOnly);
    expect(result.contributors).toHaveLength(2);
    expect(result.contributors[0]).toBeInstanceOf(GPUSegregationCounterfactualTables);
    expect(result.intermediates).toEqual({});
    expect(result.status.stages.map(stage => stage.stage)).toEqual([
      'baseline',
      'composition-only',
      'spatial-only',
      'final'
    ]);
    for (const [wordIndex, stage] of result.status.stages.entries()) {
      expect(stage.status.complete.length).toBe(1);
      expect(stage.status.complete.buffer).toBe(storage.buffer);
      expect(stage.status.complete.byteOffset).toBe(16 + 4 * wordIndex);
    }
  } finally {
    device.destroy();
  }
});

it('rejects distinct imports of one native writable buffer before reserving recipe resources', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 64, usage: Buffer.STORAGE};
  const first = device.createBuffer(descriptor);
  const second = device.createBuffer(descriptor);
  const nativeHandle = {};
  Object.defineProperty(first, 'handle', {value: nativeHandle});
  Object.defineProperty(second, 'handle', {value: nativeHandle});
  try {
    const graph = new GPUCommandGraph(device);
    const firstImport = graph.importBuffer({id: 'first-wrapper', ...descriptor}, first);
    const secondImport = graph.importBuffer({id: 'second-wrapper', ...descriptor}, second);
    const compositionOnly = graph.createDataView(firstImport, {format: 'float32x2', length: 4});
    const spatialLayout = {format: 'float32x2', length: 4, byteOffset: 32} as const;
    const spatialOnly = graph.createDataView(secondImport, spatialLayout);
    const baseline = createTransientView(graph, 'baseline', 'float32x2', 4);
    const final = createTransientView(graph, 'final', 'float32x2', 4);
    const props = {
      baseline,
      final,
      method: 'composition' as const,
      output: {compositionOnly, spatialOnly}
    };
    const outputsAlias =
      /spatialOnly and compositionOnly must use one graph handle for the same writable physical buffer/;
    expect(() => new GPUSegregationCounterfactualTables(props)).toThrow(outputsAlias);
    const independentComposition = createTransientView(graph, 'independent-output', 'float32x2', 4);
    expect(
      () =>
        new GPUSegregationCounterfactualTables({
          ...props,
          baseline: compositionOnly,
          output: {compositionOnly: independentComposition, spatialOnly}
        })
    ).toThrow(
      // The shared dispatch check compares native allocations and reports this alias first.
      /^segregation-counterfactual read\.baseline chunk 0 and write\.spatialOnly chunk 0 aligned binding byte ranges must not overlap$/
    );
    const state = graph as unknown as {buffers: Map<string, unknown>; nodes: unknown[]};
    const before = [...state.buffers.keys()];
    expect(() =>
      addSegregationCounterfactualRecipe(graph, {...props, supportId: 'same-four-units'})
    ).toThrow(outputsAlias);
    expect([...state.buffers.keys()]).toEqual(before);
    expect(state.nodes).toHaveLength(0);

    const corrected = graph.createDataView(firstImport, spatialLayout);
    const result = addSegregationCounterfactualRecipe(graph, {
      ...props,
      supportId: 'same-four-units',
      output: {compositionOnly, spatialOnly: corrected}
    });
    expect(result.outputs.spatialOnly).toBe(corrected);
    expect(result.contributors).toHaveLength(2);
    expect(state.nodes.length).toBeGreaterThan(0);
  } finally {
    second.destroy();
    first.destroy();
    device.destroy();
  }
});

it('preflights change-operation shape, provenance, scope, scales and graph destinations', () => {
  const props: TwoGroupSegregationChangeOperationProps = {
    populations: ['baseline', 'composition', 'spatial', 'final'],
    unitCount: 4,
    supportId: 'common',
    counterfactualMethod: 'composition',
    output: {
      indices: 'indices',
      validity: 'validity',
      decomposition: 'decomposition',
      status: {complete: 'complete'}
    }
  };
  expect(() => new GPUTwoGroupSegregationChangeOperation({...props, unitCount: 0})).toThrow(
    /^segregation-change unitCount must be an integer in \[1, 65536\]/
  );
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [
      {...props, populations: ['baseline']}
    ])
  ).toThrow(/^segregation-change populations must have four entries/);
  expect(() => new GPUTwoGroupSegregationChangeOperation({...props, supportId: ' '})).toThrow(
    /^segregation-change supportId must be a nonempty string/
  );
  expect(
    () => new GPUTwoGroupSegregationChangeOperation({...props, counterfactualMethod: ''})
  ).toThrow(/^segregation-change counterfactualMethod must be a nonempty string/);
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [{...props, scope: 'invalid'}])
  ).toThrow(/^segregation-change scope must be/);
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [{...props, spatialForm: 'invalid'}])
  ).toThrow(/^segregation-change spatialForm must be environment or smoothed-population/);
  expect(() => new GPUTwoGroupSegregationChangeOperation({...props, selfWeight: -1})).toThrow(
    /^segregation-change selfWeight must round to a finite nonnegative float32/
  );
  expect(
    () => new GPUTwoGroupSegregationChangeOperation({...props, atkinsonInequalityAversion: 1})
  ).toThrow(/^segregation-change atkinsonInequalityAversion must round to a float32 in/);
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [{...props, scales: false}])
  ).toThrow(/^segregation-change scales must be an array/);
  expect(() => new GPUTwoGroupSegregationChangeOperation({...props, scales: []})).toThrow(
    /^segregation-change scales.length must be an integer in \[1, 16\]/
  );
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [{...props, output: {}}])
  ).toThrow(/^segregation-change output.status must contain complete/);
  expect(() =>
    Reflect.construct(GPUTwoGroupSegregationChangeOperation, [{...props, scales: [1]}])
  ).toThrow(/^segregation-change scales\[0\] must be CSR ports or null/);
  const scale = {offsets: 'offsets', neighbors: 'neighbors', weights: 'weights'};
  const outputStatus = {complete: 'done', approximation: 'approx'};
  expect(
    () =>
      new GPUTwoGroupSegregationChangeOperation({
        ...props,
        output: {...props.output, status: outputStatus}
      })
  ).toThrow(
    /^segregation-change output.status.approximation has no writer; supported fields: complete/
  );
  const unsupportedInputStatus = {overflow: 'overflow', invalidCount: 'badRows'};
  expect(
    () =>
      new GPUTwoGroupSegregationChangeOperation({
        ...props,
        scales: [{...scale, status: unsupportedInputStatus}]
      })
  ).toThrow(/^segregation-change scales\[0\].status.invalidCount has no writer/);
  const certificate = {overflow: 'overflow', complete: 'certificate'};
  expect(
    () =>
      new GPUTwoGroupSegregationChangeOperation({
        ...props,
        scales: [{...scale, status: certificate}]
      })
  ).toThrow(/^segregation-change scales\[0\].status.complete has no writer/);
  const statusWithUndefined = {overflow: 'overflow', complete: undefined};
  const weighted = new GPUTwoGroupSegregationChangeOperation({
    ...props,
    scales: [{...scale, status: statusWithUndefined}]
  });
  expect(weighted.inputs['scales[0].status.overflow']).toBe('overflow');
  expect(Object.hasOwn(weighted.inputs, 'scales[0].status.complete')).toBe(false);
  expect(
    () =>
      new GPUTwoGroupSegregationChangeOperation({
        ...props,
        output: {...props.output, indices: 'final'}
      })
  ).toThrow(/^segregation-change outputs.indices must name a graph value/);
  const operation = new GPUTwoGroupSegregationChangeOperation({
    ...props,
    scope: 'localEnvironment'
  });
  expect(Object.hasOwn(operation.inputs, 'parameters')).toBe(false);
  const parameterized = new GPUTwoGroupSegregationChangeOperation({
    ...props,
    parameters: 'live-settings'
  });
  expect(parameterized.inputs['parameters']).toBe('live-settings');
  expect(parameterized.contract.values).toContainEqual({value: 'live-settings', access: 'read'});
  expect(operation.getOutput('indices')).toEqual({value: 'indices', format: 'float32', length: 32});
  expect(operation.getOutput('decomposition')).toEqual({
    value: 'decomposition',
    format: 'float32x4',
    length: 8
  });
});
