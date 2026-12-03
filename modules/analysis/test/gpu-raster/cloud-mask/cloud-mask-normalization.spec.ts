// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createCloudStepNode} from '../../../src/raster-analysis/cloud-mask/cloud-mask-kernels';
import {
  planCloudNetwork,
  type CloudTensor
} from '../../../src/raster-analysis/cloud-mask/cloud-mask-plan';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it('keeps opposite population Z-scores for adjacent unit reflectances in separate workgroups', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const graph = new GPUCommandGraph(device);
  const width = 32;
  const cellCount = width * width;
  const samples = new Float32Array(3 * cellCount);
  const mask = new Uint32Array(samples.length);
  samples[0] = 1;
  samples[65] = 1 + 2 ** -23;
  mask[0] = mask[65] = 1;
  const inputBuffer = createInputBuffer(device, samples);
  const validityBuffer = createInputBuffer(device, mask);
  const outputBuffer = createOutputBuffer(device, samples.length);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const input = importGraphBuffer(graph, 'input', inputBuffer, 'float32');
    const validity = importGraphBuffer(graph, 'validity', validityBuffer, 'uint32');
    const result = importGraphBuffer(graph, 'output', outputBuffer, 'float32');
    const steps = planCloudNetwork(width, width, [
      {modelVersion: 4, encoder: 'regnety_004'}
    ]).steps.filter(step =>
      ['normal-moments', 'normal-relative', 'normalize'].includes(step.kernel.kind)
    );
    const views = steps.map(({kernel, output}) =>
      kernel.kind === 'normalize'
        ? result
        : createTransientView(graph, `normalization-${output.index}`, 'float32', output.length)
    );
    for (const [index, step] of steps.entries()) {
      graph.add(
        createCloudStepNode(
          graph,
          `normalization-stage-${index}`,
          step,
          step.inputs.map(tensor => (tensor.index < 0 ? input : views[tensor.index])),
          views[index],
          validity,
          undefined,
          undefined
        )
      );
    }
    compiled = graph.compile();
    submitGraph(device, compiled);
    const samplesNormalized = await readFloat32(outputBuffer);
    // The midpoint lies one half ULP from either value, which is also the population deviation.
    expect(samplesNormalized[0]).toBeCloseTo(-1, 6);
    expect(samplesNormalized[65]).toBeCloseTo(1, 6);
    expect(
      samplesNormalized
        .filter((_, index) => index !== 0 && index !== 65)
        .every(value => value === 0)
    ).toBe(true);
  } finally {
    compiled?.destroy();
    for (const buffer of [inputBuffer, validityBuffer, outputBuffer]) buffer.destroy();
  }
});

it('keeps constant EdgeNeXt channels at zero and evaluates the Gaussian-CDF GELU', async context => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const graph = new GPUCommandGraph(device);
  const common = 1024 + 3 * 2 ** -13;
  const channelCount = 48;
  const shape: CloudTensor = {
    index: 0,
    width: 2,
    height: 1,
    channels: channelCount,
    length: 2 * channelCount
  };
  const samples = Float32Array.from({length: shape.length}, (_, index) =>
    index % 2 === 0 ? common : common + (index % 4 === 1 ? 1 : -1)
  );
  const affineValues = new Float32Array(2 * channelCount);
  affineValues.fill(1, 0, channelCount);
  const samplesBuffer = createInputBuffer(device, samples);
  const affineBuffer = createInputBuffer(device, affineValues);
  const activationBuffer = createInputBuffer(device, Float32Array.of(1, -1, 0));
  const normalizedBuffer = createOutputBuffer(device, shape.length);
  const activatedBuffer = createOutputBuffer(device, 3);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const source = importGraphBuffer(graph, 'layer-source', samplesBuffer, 'float32');
    const affine = importGraphBuffer(graph, 'affine', affineBuffer, 'float32');
    const normalized = importGraphBuffer(graph, 'layer-output', normalizedBuffer, 'float32');
    const activation = importGraphBuffer(graph, 'activation-in', activationBuffer, 'float32');
    const activated = importGraphBuffer(graph, 'activation-out', activatedBuffer, 'float32');
    const relative = createTransientView(graph, 'relative', 'float32', shape.length);
    const unusedValidity = createTransientView(graph, 'unused-validity', 'uint32', 1);
    const activationShape = {index: 0, width: 3, height: 1, channels: 1, length: 3};
    graph.add(
      createCloudStepNode(
        graph,
        'layer-relative',
        {kernel: {kind: 'layer-relative'}, inputs: [shape], output: shape},
        [source],
        relative,
        unusedValidity,
        undefined,
        undefined
      )
    );
    graph.add(
      createCloudStepNode(
        graph,
        'layer-norm',
        {kernel: {kind: 'layer-norm'}, inputs: [shape], output: shape},
        [relative],
        normalized,
        unusedValidity,
        undefined,
        affine
      )
    );
    graph.add(
      createCloudStepNode(
        graph,
        'gelu',
        {kernel: {kind: 'gelu'}, inputs: [activationShape], output: activationShape},
        [activation],
        activated,
        unusedValidity,
        undefined,
        undefined
      )
    );
    compiled = graph.compile();
    submitGraph(device, compiled);
    const channelValues = await readFloat32(normalizedBuffer);
    expect(channelValues.filter((_, index) => index % 2 === 0).every(value => value === 0)).toBe(
      true
    );
    const expectedMagnitude = 1 / Math.sqrt(1 + 1e-6);
    expect(channelValues[1]).toBeCloseTo(expectedMagnitude, 6);
    expect(channelValues[3]).toBeCloseTo(-expectedMagnitude, 6);
    const activationValues = await readFloat32(activatedBuffer);
    expect(activationValues[0]).toBeCloseTo(0.8413447460685429, 6);
    expect(activationValues[1]).toBeCloseTo(-0.15865525393145707, 6);
    expect(activationValues[2]).toBe(0);
  } finally {
    compiled?.destroy();
    for (const buffer of [
      samplesBuffer,
      affineBuffer,
      activationBuffer,
      normalizedBuffer,
      activatedBuffer
    ]) {
      buffer.destroy();
    }
  }
});
