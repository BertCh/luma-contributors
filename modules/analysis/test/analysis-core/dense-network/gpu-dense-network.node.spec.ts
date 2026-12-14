// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipeline} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  DENSE_NETWORK_LAYER_WGSL,
  getGPUDenseNetworkControlValues,
  getGPUDenseNetworkLayout,
  GPUDenseNetwork,
  initializeGPUDenseNetworkParameters,
  type GPUDenseNetworkLayer,
  type GPUDenseNetworkProps
} from '../../../src/analysis-core/dense-network';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../kernel-audit/kernel-audit-wgsl';
import {
  createDenseNetworkTrainingCase,
  evaluateDenseNetworkReference,
  getReferenceAdamHistory
} from './dense-network-reference';

function makeProps(context: KernelAuditContext, rowCount = 3) {
  const layers: GPUDenseNetworkLayer[] = [
    {width: 3, activation: 'sine', layerNorm: true},
    {width: 2, activation: 'gelu'}
  ];
  const layout = getGPUDenseNetworkLayout(2, layers);
  const {view} = context;
  return {
    id: 'dense-test',
    rowCount,
    inputWidth: 2,
    layers,
    inputs: view('float32', rowCount * 2),
    parameters: view('float32', layout.parameterCount),
    controls: view('float32', 5),
    output: {
      predictions: view('float32', rowCount * 2),
      status: {complete: view('uint32', 1)}
    },
    backward: {
      targets: view('float32', rowCount * 2),
      loss: 'huber' as const,
      meanLoss: view('float32', 1),
      parameterGradients: view('float32', layout.parameterCount),
      inputGradients: view('float32', rowCount * 2)
    }
  } satisfies GPUDenseNetworkProps;
}

it('names malformed shapes, unsupported modes, buffer layouts and conflicting writable ports', () => {
  const context = createKernelAuditContext('dense-network-refusal');
  const {view, device} = context;
  try {
    const props = makeProps(context);
    const reject = (overrides: Partial<GPUDenseNetworkProps>, message: RegExp) =>
      expect(() => new GPUDenseNetwork({...props, ...overrides})).toThrow(message);
    reject({rowCount: 0}, /^dense-test rowCount.*1.*16777216/);
    reject({inputWidth: 0}, /^dense-test inputWidth.*1.*1024/);
    reject(
      {layers: null as unknown as GPUDenseNetworkLayer[]},
      /^dense-test layers must be an array with 1 to 32 layers/
    );
    const {layers: _layers, ...withoutLayers} = props;
    expect(() => new GPUDenseNetwork(withoutLayers as GPUDenseNetworkProps)).toThrow(
      /^dense-test layers must be an array with 1 to 32 layers/
    );
    reject({layers: []}, /^dense-test layers.length.*1.*32/);
    reject({layers: Array.from({length: 33}, () => ({width: 1}))}, /^dense-test layers.length.*32/);
    reject({layers: [{width: 1025}]}, /^dense-test layers\[0\].width.*1024/);
    reject(
      {layers: [{width: 2, activation: 'constructor' as 'gelu'}]},
      /^dense-test layers\[0\].activation.*identity.*sigmoid/
    );
    reject(
      {layers: [{width: 2, layerNorm: 1 as unknown as boolean}]},
      /^dense-test layers\[0\].layerNorm.*boolean/
    );
    reject({inputWidth: 400, layers: [{width: 251}]}, /^dense-test parameterCount.*100000/);
    reject(
      {rowCount: 100000, inputWidth: 128, layers: [{width: 256}]},
      /^dense-test multiplyAccumulateCount.*5000000000/
    );
    reject(
      {inputs: view('uint32', 6) as unknown as GraphDataView<'float32'>},
      /^dense-test inputs.*packed.*float32/
    );
    reject({inputs: view('float32', 5)}, /^dense-test inputs must have 6 rows/);
    reject({parameters: view('float32', 22)}, /^dense-test parameters must have 23 rows/);
    reject({controls: view('float32', 4)}, /^dense-test controls must have 5 rows/);
    reject(
      {output: {...props.output, predictions: view('float32', 5)}},
      /^dense-test output.predictions.*6 rows/
    );
    reject(
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /^dense-test output.status.complete.*1 rows/
    );
    const extraStatus = {...props.output.status, invalidCount: view('uint32', 1)};
    reject(
      {output: {...props.output, status: extraStatus}},
      /^dense-test output.status supports only complete/
    );
    const hiddenStatus = Object.defineProperty({...props.output.status}, 'invalidCount', {
      value: view('uint32', 1)
    });
    const readInvalidCount = vi.fn(() => view('uint32', 1));
    const inheritedStatus = Object.assign(
      Object.create({
        get invalidCount() {
          return readInvalidCount();
        }
      }),
      props.output.status
    );
    for (const status of [hiddenStatus, inheritedStatus]) {
      reject(
        {output: {...props.output, status}},
        /^dense-test output.status supports only complete; invalidCount has no writer/
      );
    }
    expect(readInvalidCount).not.toHaveBeenCalled();
    reject(
      {backward: {...props.backward, targets: view('float32', 5)}},
      /^dense-test backward.targets.*6 rows/
    );
    reject(
      {backward: {...props.backward, meanLoss: view('float32', 2)}},
      /^dense-test backward.meanLoss.*1 rows/
    );
    reject(
      {backward: {...props.backward, inputGradients: view('float32', 5)}},
      /^dense-test backward.inputGradients.*6 rows/
    );
    reject(
      {backward: {...props.backward, parameterGradients: view('float32', 1)}},
      /^dense-test backward.parameterGradients.*23 rows/
    );
    reject(
      {backward: {...props.backward, loss: 'absolute' as 'huber'}},
      /^dense-test backward requires.*mse or huber/
    );
    const external = {
      outputGradients: view('float32', 5),
      inputGradients: props.backward.inputGradients,
      parameterGradients: props.backward.parameterGradients
    };
    reject({backward: external}, /^dense-test backward.outputGradients.*6 rows/);
    reject(
      {backward: {...props.backward, ...external} as unknown as GPUDenseNetworkProps['backward']},
      /^dense-test backward.outputGradients cannot be combined/
    );
    reject(
      {output: {...props.output, predictions: props.inputs}},
      /^dense-test outputs must not share buffers with inputs.*output.predictions.*inputs/
    );
    reject(
      {backward: {...props.backward, inputGradients: props.output.predictions}},
      /^dense-test .*predictions.*inputGradients.*overlap|^dense-test .*inputGradients.*predictions.*overlap/
    );

    reject(
      {
        rowCount: 50_000,
        inputWidth: 1,
        layers: [{width: 800}, {width: 1}],
        inputs: view('float32', 50_000),
        parameters: view('float32', 2401),
        output: {...props.output, predictions: view('float32', 50_000)},
        backward: undefined
      },
      /^dense-test layer activations byteLength.*134217728/
    );
  } finally {
    device.destroy();
  }
});

it('packs controls and initializes deterministic row-major Glorot, He and SIREN parameters', () => {
  const layout = getGPUDenseNetworkLayout(2, [
    {width: 3, activation: 'sine', layerNorm: true},
    {width: 2, activation: 'sine'}
  ]);
  expect(
    layout.layers.map(layer => [
      layer.weightOffset,
      layer.biasOffset,
      layer.scaleOffset,
      layer.shiftOffset
    ])
  ).toEqual([
    [0, 6, 9, 12],
    [15, 21, undefined, undefined]
  ]);
  expect(layout.parameterCount).toBe(23);
  expect([...getGPUDenseNetworkControlValues(layout)]).toEqual(
    [30, 1e-5, 30, 1e-5, 1].map(Math.fround)
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {sineFrequencies: [1]})).toThrow(
    /^dense-network sineFrequencies.*2/
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {layerNormEpsilons: [1]})).toThrow(
    /^dense-network layerNormEpsilons.*2/
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {sineFrequencies: [0, 1]})).toThrow(
    /^dense-network sineFrequencies\[0\].*\[1e-6, 1e6\]/
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {layerNormEpsilons: [1e-40, 1]})).toThrow(
    /^dense-network layerNormEpsilons\[0\].*1e-30/
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {huberDelta: Infinity})).toThrow(
    /^dense-network huberDelta.*finite/
  );
  expect(() => getGPUDenseNetworkControlValues(layout, {huberDelta: 0})).toThrow(
    /^dense-network huberDelta.*1e-30/
  );
  expect(() => initializeGPUDenseNetworkParameters(layout, [-1, 0])).toThrow(
    /^dense-network seedLow.*4294967295/
  );
  expect(() => initializeGPUDenseNetworkParameters(layout, [0, 2 ** 32])).toThrow(
    /^dense-network seedHigh.*4294967295/
  );
  expect(() =>
    initializeGPUDenseNetworkParameters(layout, [0, 0], {scheme: 'bad' as 'he'})
  ).toThrow(/^dense-network scheme.*siren/);

  const siren = initializeGPUDenseNetworkParameters(layout, [23, 19], {sineFrequencies: [4, 8]});
  expect(siren).toEqual(
    initializeGPUDenseNetworkParameters(layout, [23, 19], {
      scheme: 'siren',
      sineFrequencies: [4, 8]
    })
  );
  expect(siren).not.toEqual(
    initializeGPUDenseNetworkParameters(layout, [23, 20], {sineFrequencies: [4, 8]})
  );
  expect([...siren.slice(6, 15)]).toEqual([0, 0, 0, 1, 1, 1, 0, 0, 0]);
  expect([...siren.slice(21)]).toEqual([0, 0]);
  expect(Math.max(...siren.slice(0, 6).map(Math.abs))).toBeLessThanOrEqual(0.5);
  expect(Math.max(...siren.slice(15, 21).map(Math.abs))).toBeLessThanOrEqual(Math.sqrt(2) / 8);
  const glorot = initializeGPUDenseNetworkParameters(layout, [23, 19], {scheme: 'glorot'});
  const he = initializeGPUDenseNetworkParameters(layout, [23, 19], {scheme: 'he'});
  expect(he[0] / glorot[0]).toBeCloseTo(Math.sqrt(5 / 2), 6);
  const fasterSiren = initializeGPUDenseNetworkParameters(layout, [23, 19], {
    sineFrequencies: [8, 16]
  });
  expect(fasterSiren.slice(0, 6)).toEqual(siren.slice(0, 6));
  expect(fasterSiren.slice(15, 21)).toEqual(siren.slice(15, 21).map(value => value / 2));
});

it('distinguishes weight orientation, loss scaling, Huber tails and LayerNorm at width one', () => {
  const layout = getGPUDenseNetworkLayout(2, [{width: 2}]);
  const controls = getGPUDenseNetworkControlValues(layout);
  const result = evaluateDenseNetworkReference(layout, controls, [2, -1], [1, 2, 3, 4, 0.5, -0.5], {
    outputGradients: [3, 5]
  });
  expect([...result.predictions]).toEqual([-0.5, -0.5]);
  expect([...result.parameterGradients]).toEqual([6, 10, -3, -5, 3, 5]);
  expect([...result.inputGradients]).toEqual([13, 29]);

  const lossLayout = getGPUDenseNetworkLayout(1, [{width: 2}]);
  const lossControls = getGPUDenseNetworkControlValues(lossLayout);
  for (const [loss, value, derivative] of [
    ['mse', 2.125, [2, -0.5]],
    ['huber', 0.8125, [0.5, -0.25]]
  ] as const) {
    const lossResult = evaluateDenseNetworkReference(
      lossLayout,
      lossControls,
      [1],
      [2, -0.5, 0, 0],
      {targets: [0, 0], loss}
    );
    expect(lossResult.meanLoss).toBe(value);
    expect([...lossResult.parameterGradients]).toEqual([...derivative, ...derivative]);
  }

  const normalized = getGPUDenseNetworkLayout(1, [{width: 1, layerNorm: true}]);
  const one = evaluateDenseNetworkReference(
    normalized,
    getGPUDenseNetworkControlValues(normalized),
    [2],
    [4, 5, 6, 7],
    {outputGradients: [1]}
  );
  expect([...one.predictions]).toEqual([7]);
  expect([...one.parameterGradients]).toEqual([0, 0, 0, 1]);
  expect([...one.inputGradients]).toEqual([0]);
});

it('matches central differences on seeded all-activation networks with nontrivial affine LayerNorm', () => {
  const layout = getGPUDenseNetworkLayout(2, [
    {width: 4, activation: 'gelu', layerNorm: true},
    {width: 3, activation: 'sine'},
    {width: 3, activation: 'relu'},
    {width: 3, activation: 'tanh'},
    {width: 2, activation: 'sigmoid'},
    {width: 2}
  ]);
  const controls = getGPUDenseNetworkControlValues(layout, {
    sineFrequencies: [1, 1.8, 1, 1, 1, 1],
    layerNormEpsilons: [0.08, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5],
    huberDelta: 0.4
  });
  const inputs = Float64Array.of(-0.65, 0.19, 0.3, 0.66, 0.9, -0.83);
  const targets = [0.37, -0.92, -0.62, 0.14, 0.12, 0.73];
  for (const [index, loss] of ['mse', 'huber'].entries()) {
    const parameters = Float64Array.from(
      initializeGPUDenseNetworkParameters(layout, [21 + index, 43], {scheme: 'glorot'})
    );
    const normalized = layout.layers[0];
    parameters.set([0.75, 1.25, -0.6, 0.9], normalized.scaleOffset);
    parameters.set([0.2, -0.15, 0.4, 0.05], normalized.shiftOffset);
    // A nonzero bias both exercises the bias term and keeps the finite difference away from ReLU's kink.
    parameters.set([0.19, -0.27, 0.05], layout.layers[2].biasOffset);
    const objective = {targets, loss: loss as 'mse' | 'huber'};
    const actual = evaluateDenseNetworkReference(layout, controls, inputs, parameters, objective);
    const evaluate = () =>
      evaluateDenseNetworkReference(layout, controls, inputs, parameters, objective).meanLoss;
    for (const [values, gradients] of [
      [parameters, actual.parameterGradients],
      [inputs, actual.inputGradients]
    ]) {
      for (const [element, value] of values.entries()) {
        const step = 1e-5;
        values[element] = value + step;
        const upper = evaluate();
        values[element] = value - step;
        const lower = evaluate();
        values[element] = value;
        expect(gradients[element], `${loss} derivative at ${element}`).toBeCloseTo(
          (upper - lower) / (2 * step),
          7
        );
      }
    }
  }
});

it('snapshots shapes and views and emits bounded row tiles with an explicit odd-tail merge', () => {
  const context = createKernelAuditContext('dense-network-shaders');
  try {
    const props = makeProps(context, 517);
    const contributor = new GPUDenseNetwork(props);
    props.layers[0] = {width: 1};
    props.rowCount = 1;
    props.backward.meanLoss = context.view('float32', 2);
    props.output.status.complete = context.view('uint32', 2);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(contributor.multiplyAccumulateCount).toBe(517 * (12 * 3 + 3 * 6 + 2 * 5 + 2 * 3));
    expect(contributor.layout.layers[0].width).toBe(3);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.length).toBeGreaterThanOrEqual(nodes.length);
    const source = kernels.map(kernel => kernel.source).join('\n');
    expect(source).toContain('firstRow + 256u, 517u');
    expect(source.match(/first \+ 1u < 3u/g)).toHaveLength(2);
    expect(source.match(/first \+ 1u < 2u/g)).toHaveLength(2);
    expect(source).not.toMatch(/atomic<f32>|atomicAdd/);
    expect(nodes.map(node => node.id)).toEqual(
      expect.arrayContaining([
        'dense-test-layer-0-bias',
        'dense-test-layer-0-relative-values',
        'dense-test-layer-0-normalization'
      ])
    );
    expect(source).toContain('bitcast<f32>(bits - 0x00800000u)');
    expect(DENSE_NETWORK_LAYER_WGSL).toContain('denseNetworkWeightIndex');
    expect(DENSE_NETWORK_LAYER_WGSL).toContain('% turnUnits');
    for (const node of nodes) context.graph.add(node);
    // Exercise graph ordering and resource planning with inert pipelines.
    Object.defineProperty(context.device, 'props', {
      value: {...context.device.props, _cachePipelines: false, _cacheShaders: false}
    });
    const mockPipeline = vi
      .spyOn(context.device, 'createComputePipeline')
      .mockImplementation(() => ({hash: '', destroy() {}}) as unknown as ComputePipeline);
    try {
      const compiled = context.graph.compile();
      compiled.destroy();
      expect(mockPipeline).toHaveBeenCalled();
    } finally {
      mockPipeline.mockRestore();
    }
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    context.device.destroy();
  }
});

it('accepts the parameter ceiling and rejects a single extra row above the work ceiling', () => {
  const context = createKernelAuditContext('dense-network-work-boundary');
  const {view} = context;
  try {
    const rowCount = 16_700;
    const inputWidth = 499;
    const width = 200;
    const parameterCount = 100_000;
    const props: GPUDenseNetworkProps = {
      rowCount,
      inputWidth,
      layers: [{width}],
      inputs: view('float32', rowCount * inputWidth),
      parameters: view('float32', parameterCount),
      controls: view('float32', 3),
      output: {
        predictions: view('float32', rowCount * width),
        status: {complete: view('uint32', 1)}
      },
      backward: {
        outputGradients: view('float32', rowCount * width),
        inputGradients: view('float32', rowCount * inputWidth),
        parameterGradients: view('float32', parameterCount)
      }
    };
    const contributor = new GPUDenseNetwork(props);
    expect(contributor.layout.parameterCount).toBe(parameterCount);
    expect(contributor.multiplyAccumulateCount).toBe(4_999_980_000);
    expect(() => new GPUDenseNetwork({...props, rowCount: rowCount + 1})).toThrow(
      /^dense-network multiplyAccumulateCount must be at most 5000000000/
    );
  } finally {
    context.device.destroy();
  }
});

it('builds a finite Adam oracle with meaningful progress on the analytic field', () => {
  const {layout, controls, inputs, initial, targets, settings} = createDenseNetworkTrainingCase();
  const history = getReferenceAdamHistory(layout, controls, inputs, initial, targets, settings);
  expect(history).toHaveLength(settings.steps + 1);
  expect(history.every(Number.isFinite)).toBe(true);
  expect(history.at(-1)).toBeLessThan(history[0] * 0.2);
});

it('preserves bias after cancelling large products and pins float64 activation tails', () => {
  const affine = getGPUDenseNetworkLayout(2, [{width: 1}]);
  const dot = evaluateDenseNetworkReference(
    affine,
    getGPUDenseNetworkControlValues(affine),
    [1, 1],
    [2 ** 60, -(2 ** 60), 1]
  );
  expect([...dot.predictions]).toEqual([1]);
  const gelu = getGPUDenseNetworkLayout(1, [{width: 1, activation: 'gelu'}]);
  const tail = evaluateDenseNetworkReference(
    gelu,
    getGPUDenseNetworkControlValues(gelu),
    [0],
    [0, -8],
    {outputGradients: [1e20]}
  );
  // Rounded from a 70-digit calculation of the original tanh approximation and its derivative.
  expect(tail.predictions[0] / -3.107782937501111e-21).toBeCloseTo(1, 12);
  expect(tail.parameterGradients[1]).toBeCloseTo(-4.714784504106842, 12);
  const sigmoid = getGPUDenseNetworkLayout(1, [{width: 1, activation: 'sigmoid'}]);
  const saturated = evaluateDenseNetworkReference(
    sigmoid,
    getGPUDenseNetworkControlValues(sigmoid),
    [0, 0],
    [0, 110],
    {outputGradients: [1e30, 0]}
  );
  expect(saturated.predictions[0]).toBe(1);
  expect(saturated.parameterGradients[1] / 1.6889118802245324e-18).toBeCloseTo(1, 12);
});

it('rejects aggregate scratch above 256 MiB before declaring or allocating resources', () => {
  const context = createKernelAuditContext('dense-network-scratch-boundary');
  const {graph, view, device} = context;
  try {
    const rowCount = 2 ** 24;
    const layers = Array.from({length: 32}, () => ({width: 1}));
    const getProps = (rows: number, layerCount: number): GPUDenseNetworkProps => ({
      id: 'dense-scratch',
      rowCount: rows,
      inputWidth: 1,
      layers: layers.slice(0, layerCount),
      inputs: view('float32', rows),
      parameters: view('float32', 2 * layerCount),
      controls: view('float32', 2 * layerCount + 1),
      output: {predictions: view('float32', rows), status: {complete: view('uint32', 1)}},
      backward: {
        outputGradients: view('float32', rows),
        inputGradients: view('float32', rows),
        parameterGradients: view('float32', 2 * layerCount)
      }
    });
    const large = getProps(rowCount, 32);
    const before = getAuditResourceCounts(context);
    expect(() => new GPUDenseNetwork(large)).toThrow(
      /^dense-scratch scratchByteLength must be at most 268435456/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const identity = new GPUDenseNetwork(getProps(2, 2));
    const nodes = identity.getCommandNodes(graph);
    expect(nodes).toHaveLength(identity.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.endsWith('-activation-gradient'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('declares the direct two-channel LayerNorm adjoint with the planned node count', () => {
  const context = createKernelAuditContext('dense-network-two-channel-norm');
  const {view, graph, device} = context;
  try {
    const contributor = new GPUDenseNetwork({
      rowCount: 1,
      inputWidth: 1,
      layers: [{width: 2, layerNorm: true}],
      inputs: view('float32', 1),
      parameters: view('float32', 8),
      controls: view('float32', 3),
      output: {predictions: view('float32', 2), status: {complete: view('uint32', 1)}},
      backward: {
        outputGradients: view('float32', 2),
        inputGradients: view('float32', 1),
        parameterGradients: view('float32', 8)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.endsWith('-normalization-gradient'))).toBe(false);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    expect(kernels.find(kernel => kernel.id.endsWith('-affine-gradient'))?.source).toContain(
      'denseNetworkAttenuateAdjoint(centeredGradient, epsilon, inverseFactor, scalePower)'
    );
    for (const kernel of kernels) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('builds a scaled squared-loss reduction for the maximum scalar batch', () => {
  const context = createKernelAuditContext('dense-network-squared-loss');
  const {view, graph, device} = context;
  try {
    const rowCount = 2 ** 24;
    const network = new GPUDenseNetwork({
      rowCount,
      inputWidth: 1,
      layers: [{width: 1}],
      inputs: view('float32', rowCount),
      parameters: view('float32', 2),
      controls: view('float32', 3),
      output: {predictions: view('float32', rowCount), status: {complete: view('uint32', 1)}},
      backward: {
        targets: view('float32', rowCount),
        loss: 'mse',
        meanLoss: view('float32', 1),
        inputGradients: view('float32', rowCount),
        parameterGradients: view('float32', 2)
      }
    });
    const nodes = network.getCommandNodes(graph);
    expect(nodes).toHaveLength(network.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const tiles = kernels.find(kernel => kernel.id.endsWith('squared-loss-tiles'));
    expect(tiles?.source).toContain('denseNetworkMergeSquares(total, vec2f(abs(residual), 1.0))');
    const lastMerge = kernels.find(kernel => kernel.id.endsWith('squared-loss-merge-15'));
    expect(lastMerge?.source).toContain('denseNetworkMeanSquares(total, 16777216.0)');
    for (const kernel of [tiles, lastMerge]) {
      expect(kernel && auditWGSLModule(kernel.source, kernel.constants)).toEqual([]);
    }
    const finalNode = nodes.find(node => node.id.endsWith('squared-loss-merge-15'));
    if (!finalNode) throw new Error('Missing final squared-loss merge');
    const [source, destination] = finalNode.resources ?? [];
    if (
      !source ||
      !('buffer' in source) ||
      !('format' in source.buffer) ||
      !destination ||
      !('buffer' in destination) ||
      !('format' in destination.buffer)
    ) {
      throw new Error('Expected packed input and output views for squared-loss finalization');
    }
    const memory = createCPUGraphMemory();
    const residual = 2 ** -63;
    // Model the two half-batch partials without materializing 2^24 residuals in the interpreter.
    memory.write(source.buffer, [residual, rowCount / 2, residual, rowCount / 2]);
    executeCommandNodesOnCPU([finalNode], memory);
    expect(Array.from(memory.readFloat32(destination.buffer))).toEqual([2 ** -126]);
  } finally {
    device.destroy();
  }
});
