// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUFourierNeuralOperator,
  packFourierNeuralOperatorSafetensors,
  type GPUFourierNeuralOperatorProps
} from '../../../src/raster-analysis/fourier-neural-operator/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateFourierNeuralOperator,
  FOURIER_CHECKPOINT_SHAPE,
  makeFourierCheckpoint,
  makeNyquistFixture,
  makePhaseShiftFixture,
  scalarFourierFixture
} from './fourier-neural-operator-reference';

function makeConstructionFixture() {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'float32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${sequence++}`, format, length);
  const affine = () => ({weights: view('float32', 1), bias: view('float32', 1)});
  const props: GPUFourierNeuralOperatorProps = {
    id: 'fno-test',
    grid: makeGPURasterMetadata({width: 8, height: 4}),
    inputChannelCount: 1,
    hiddenChannelCount: 1,
    outputChannelCount: 1,
    layers: [{modeCountX: 2, modeCountY: 2, activation: 'identity'}],
    input: {values: view('float32', 32), validity: view('uint32', 32)},
    weights: {
      lifting: affine(),
      layers: [{spectralWeights: view('float32', 12), skip: affine()}],
      projection: affine()
    },
    output: {
      values: view('float32', 32),
      validity: view('uint32', 32),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

it('rejects shapes, mode extents, activations and construction budgets with named refusals', () => {
  const {device, props} = makeConstructionFixture();
  const [layer] = props.layers;
  const reject = (changes: Partial<GPUFourierNeuralOperatorProps>, message: string) =>
    expect(() => new GPUFourierNeuralOperator({...props, ...changes})).toThrow(
      `fno-test ${message}`
    );
  try {
    reject({grid: undefined}, 'grid must supply raster metadata');
    reject({grid: {...props.grid, width: 6}}, 'grid.width must be a power of two in [2, 2048]');
    reject({grid: {...props.grid, height: 1}}, 'grid.height must be a power of two in [2, 2048]');
    reject(
      {grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}},
      'grid affine must be six finite values'
    );
    reject({inputChannelCount: 0}, 'inputChannelCount must be an integer in [1, 64]');
    reject({hiddenChannelCount: 1.5}, 'hiddenChannelCount must be an integer in [1, 64]');
    reject({outputChannelCount: 65}, 'outputChannelCount must be an integer in [1, 64]');
    reject({layers: undefined}, 'layers must be an array');
    reject({layers: []}, 'layers.length must be an integer in [1, 8]');
    reject(
      {layers: Array.from({length: 9}, () => layer)},
      'layers.length must be an integer in [1, 8]'
    );
    reject({layers: new Array(1)}, 'layers[0] must supply a layer shape');
    reject(
      {layers: [{...layer, modeCountX: 6}]},
      'layers[0].modeCountX must be an integer in [1, 5]'
    );
    reject(
      {layers: [{...layer, modeCountY: 0}]},
      'layers[0].modeCountY must be an integer in [1, 3]'
    );
    reject({layers: [{...layer, activation: 'bad' as never}]}, 'layers[0] activation must be');
    const largeGrid = {...props.grid, width: 2048, height: 2048};
    reject(
      {
        grid: largeGrid,
        hiddenChannelCount: 64,
        layers: [{...layer, modeCountX: 1025, modeCountY: 1025}]
      },
      'weights.layers[0].spectralWeights element count must be at most'
    );
    reject({grid: largeGrid, hiddenChannelCount: 8}, 'scratchByteLength must be at most 268435456');
  } finally {
    device.destroy();
  }
});

it('validates packed ports, exact weight lengths, writable statuses and disjoint buffers', () => {
  const {device, props, view} = makeConstructionFixture();
  const {input, output, weights} = props;
  const [layer] = weights.layers;
  const reject = (changes: Partial<GPUFourierNeuralOperatorProps>, message: string) =>
    expect(() => new GPUFourierNeuralOperator({...props, ...changes})).toThrow(
      `fno-test ${message}`
    );
  try {
    reject({input: undefined}, 'input must supply values');
    reject({weights: undefined}, 'weights must supply lifting, layers and projection');
    reject({output: undefined}, 'output must supply values, validity and status');
    reject(
      {input: {...input, values: view('uint32', 32) as unknown as typeof input.values}},
      'input.values must be packed, uint32-aligned float32 GPU data'
    );
    reject({input: {...input, values: view('float32', 33)}}, 'input.values must have 32 rows');
    reject({input: {...input, validity: view('uint32', 31)}}, 'input.validity must have 32 rows');
    reject({weights: {...weights, layers: []}}, 'weights.layers must contain 1 layers');
    reject(
      {weights: {...weights, layers: new Array(1)}},
      'weights.layers[0] must supply spectralWeights and skip'
    );
    reject(
      {weights: {...weights, layers: [{...layer, spectralWeights: view('float32', 13)}]}},
      'weights.layers[0].spectralWeights must have 12 rows'
    );
    for (const key of ['weights', 'bias'] as const) {
      reject(
        {weights: {...weights, lifting: {...weights.lifting, [key]: view('float32', 2)}}},
        `weights.lifting.${key} must have 1 rows`
      );
      reject(
        {
          weights: {
            ...weights,
            layers: [{...layer, skip: {...layer.skip, [key]: view('float32', 2)}}]
          }
        },
        `weights.layers[0].skip.${key} must have 1 rows`
      );
      reject(
        {weights: {...weights, projection: {...weights.projection, [key]: view('float32', 2)}}},
        `weights.projection.${key} must have 1 rows`
      );
    }
    reject(
      {weights: {...weights, lifting: undefined!}},
      'weights.lifting must supply weights and bias'
    );
    reject(
      {weights: {...weights, layers: [{...layer, skip: undefined!}]}},
      'weights.layers[0].skip must supply weights and bias'
    );
    reject(
      {weights: {...weights, projection: undefined!}},
      'weights.projection must supply weights and bias'
    );
    reject({output: {...output, values: view('float32', 31)}}, 'output.values must have 32 rows');
    reject(
      {output: {...output, validity: view('uint32', 31)}},
      'output.validity must have 32 rows'
    );
    reject(
      {output: {...output, status: undefined!}},
      'output.status must supply complete and approximation'
    );
    const extraStatus = {...output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...output, status: extraStatus}},
      'output.status.overflow has no writer; supported fields: complete, approximation'
    );
    for (const field of ['complete', 'approximation'] as const) {
      reject(
        {output: {...output, status: {...output.status, [field]: view('uint32', 2)}}},
        `output.status.${field} must have 1 rows`
      );
    }
    reject(
      {output: {...output, values: input.values}},
      'outputs must not share buffers with inputs: output.values conflicts with input.values'
    );
    reject(
      {output: {...output, status: {...output.status, approximation: output.status.complete}}},
      'outputs must not share buffers with inputs: output.status.complete conflicts with output.status.approximation'
    );
    const foreign = new GPUCommandGraph(device);
    expect(() => new GPUFourierNeuralOperator(props).getCommandNodes(foreign)).toThrow(
      'fno-test views must belong to the target graph'
    );
  } finally {
    device.destroy();
  }
});

it('refuses a writable status destination added by a getter during capture', () => {
  const {device, props, view} = makeConstructionFixture();
  const {output} = props;
  const overflow = view('uint32', 1);
  const status = {
    get complete() {
      Object.defineProperty(this, 'overflow', {value: overflow, enumerable: true});
      return output.status.complete;
    },
    approximation: output.status.approximation
  };
  try {
    expect(() => new GPUFourierNeuralOperator({...props, output: {...output, status}})).toThrow(
      'fno-test output.status.overflow was added or removed while output.status was being read'
    );
  } finally {
    device.destroy();
  }
});

it('refuses a batched FFT plane above the device storage binding limit', () => {
  const {device, graph, props} = makeConstructionFixture();
  try {
    // The public FFT support query sees the 256-byte complex plane, larger than any fixture port.
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 128});
    expect(() => new GPUFourierNeuralOperator(props).getCommandNodes(graph)).toThrow(
      /fno-test grid dimensions exceed GPUFFT2D device limits.*maxStorageBufferBindingSize/
    );
  } finally {
    device.destroy();
  }
});

it('snapshots model and output maps, bounds the declared nodes and parses the WGSL', () => {
  const {device, graph, props, view} = makeConstructionFixture();
  try {
    const originalSpectralWeights = props.weights.layers[0].spectralWeights;
    const originalComplete = props.output.status.complete;
    const originalAffines = [
      ['fno-test-lift-compute', props.weights.lifting.weights],
      ['fno-test-layer-0-skip-compute', props.weights.layers[0].skip.weights],
      ['fno-test-project-compute', props.weights.projection.weights]
    ] as const;
    const contributor = new GPUFourierNeuralOperator(props);
    props.grid.width = 1024;
    props.layers[0].modeCountX = 0;
    props.layers[0].activation = 'relu';
    props.weights.layers[0].spectralWeights = view('float32', originalSpectralWeights.length);
    props.output.status.complete = view('uint32', originalComplete.length);
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.estimatedCommandNodeCount).toBe(33);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    for (const [id, originalView] of [
      ...originalAffines,
      ['fno-test-layer-0-mix', originalSpectralWeights],
      ['fno-test-publish', originalComplete]
    ] as const) {
      const node = nodes.find(candidate => candidate.id === id);
      expect(
        node?.resources?.some(
          resource =>
            'buffer' in resource &&
            resource.buffer === originalView &&
            resource.usage === 'storage-read'
        ),
        id
      ).toBe(true);
    }
    const sources = getParsedKernelSources(nodes);
    const mix = sources.get('fno-test-layer-0-mix');
    expect(mix).toContain('storedColumn < 2u');
    expect(mix).toContain('storedRow >= 3u');
    expect(mix).toContain('abs(weightImaginary) > maximumFinite / abs(valueReal)');
    expect(sources.get('fno-test-layer-0-activate')).toContain('return value;');
    const publication = sources.get('fno-test-publish');
    expect(publication).toContain('select(getNaN(),');
    expect(publication).toContain('var bits = 0x7fc00000u;');
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(5);
    }
  } finally {
    device.destroy();
  }
});

it('matches hand-derived DC normalization, signed phase shift, and both Nyquist axes', () => {
  const constantMode = scalarFourierFixture(
    2,
    2,
    Float32Array.of(4, 0, 0, 0),
    Float32Array.of(3, 2),
    1,
    1
  );
  expect(evaluateFourierNeuralOperator(constantMode)).toEqual([3, 3, 3, 3]);
  for (const {fixture, expected} of [makePhaseShiftFixture(), makeNyquistFixture()]) {
    const actual = evaluateFourierNeuralOperator(fixture);
    expect(actual).toHaveLength(expected.length);
    expected.forEach((value, index) => expect(actual[index]).toBeCloseTo(value, 6));
  }
});

it('decodes rectangular and nonsymmetric checkpoint weights in input-major order', () => {
  const shape = FOURIER_CHECKPOINT_SHAPE;
  const weights = packFourierNeuralOperatorSafetensors(makeFourierCheckpoint(), shape);
  expect(Array.from(weights.lifting.weights)).toEqual([1, 2]);
  expect(Array.from(weights.layers[0].spectralWeights)).toEqual([1, 0.5, 2, -0.5, 4, 0.25, 3, -1]);
  // Lift [1, 3]. DC spectral mix [13, 11]. Skip adds [2, -1]. Projection gives 2*15 - 10 + 1.
  expect(
    evaluateFourierNeuralOperator({shape, weights, input: Float32Array.of(1, 1, 1, 1)})
  ).toEqual([21, 21, 21, 21]);
  expect(() =>
    packFourierNeuralOperatorSafetensors(makeFourierCheckpoint({liftShape: [2, 1]}), shape)
  ).toThrow(
    'fourier-neural-operator checkpoint "lifting.weight" must supply a tensor with shape [1, 2]'
  );
  expect(() =>
    packFourierNeuralOperatorSafetensors(makeFourierCheckpoint({spectralShape: [8]}), shape)
  ).toThrow(
    'fourier-neural-operator checkpoint "layers.0.spectral.weight" must supply a tensor with shape [1, 1, 2, 2, 2]'
  );
  expect(() =>
    packFourierNeuralOperatorSafetensors(makeFourierCheckpoint({spectralType: 'I16'}), shape)
  ).toThrow(
    'fourier-neural-operator checkpoint "layers.0.spectral.weight".dtype must be F32, F16 or BF16'
  );
});
