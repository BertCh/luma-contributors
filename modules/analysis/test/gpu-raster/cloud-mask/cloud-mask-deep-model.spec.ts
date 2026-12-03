// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {RasterCloudMaskEncoder} from '../../../src/raster-analysis/cloud-mask/cloud-mask-parameters';
import {GPURasterCloudMask} from '../../../src/raster-analysis/cloud-mask/gpu-raster-cloud-mask';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createCloudFixture} from './cloud-mask-fixture';
import {softmaxOnCPU} from './cloud-mask-oracle';

type Layer = (name: string) => Float32Array;

function seedRegNet(layer: Layer) {
  const stem = layer('encoder.model.stem.conv');
  stem[stem.length - 32 + 8] = 2;
  let inputChannels = 32;
  for (const [index, outputChannels] of [48, 104, 208, 440].entries()) {
    const prefix = `encoder.model.s${index + 1}.b1`;
    layer(`${prefix}.conv1.conv`)[9 * inputChannels + 8] = 1;
    // Channels 9 and 10 belong to group one, whose local channel for 9 is one.
    layer(`${prefix}.conv2.conv`)[(10 * 8 + 1) * 9 + 4] = 1;
    layer(`${prefix}.se.fc1`)[10] = 1;
    layer(`${prefix}.se.fc2`)[10 * (inputChannels / 4)] = 1;
    layer(`${prefix}.conv3.conv`)[8 * outputChannels + 10] = 1;
    inputChannels = outputChannels;
  }
}

function seedEdgeNeXt(layer: Layer, prefix: string) {
  const width = 304;
  const queryKeyValue = layer(`${prefix}.xca.qkv`);
  const biasStart = 3 * width * width;
  queryKeyValue[biasStart] = 1;
  queryKeyValue[biasStart + width] = 1;
  queryKeyValue[biasStart + width + 1] = -1;
  queryKeyValue[biasStart + 2 * width] = 2;
  queryKeyValue[biasStart + 2 * width + 1] = 6;
  layer(`${prefix}.xca.temperature`)[0] = Math.log(2);
  layer(`${prefix}.xca.proj`)[0] = 4;
  layer(`${prefix}.gamma_xca`)[0] = 1;
  layer(`${prefix}.norm`)[0] = 1;
  layer(`${prefix}.mlp.fc1`)[0] = 1 / 16;
  layer(`${prefix}.mlp.fc2`)[0] = 1;
  layer(`${prefix}.gamma`)[0] = 1;
}

function seedModernDecoder(layer: Layer, sourceChannel: number, classIndex: number) {
  for (let block = 0; block < 5; block++) {
    layer(`decoder.blocks.${block}.conv1.0`)[sourceChannel * 9 + 4] = 1;
    layer(`decoder.blocks.${block}.conv2.0`)[4] = 1;
    sourceChannel = 0;
  }
  layer('segmentation_head.0')[classIndex * 16 * 9 + 4] = 1;
}

function seedModernEnsemble(encoder: RasterCloudMaskEncoder, layer: Layer) {
  if (encoder === 'regnety_004') {
    seedRegNet(layer);
    seedModernDecoder(layer, 8, 0);
    layer('segmentation_head.0')[4 * 16 * 9 + 2] = 0.5;
  } else {
    seedEdgeNeXt(layer, 'encoder.model.stages_3.blocks.2');
    seedModernDecoder(layer, 0, 1);
    layer('segmentation_head.0')[4 * 16 * 9 + 3] = 0.25;
  }
}

function seedLegacyDecoder(layer: Layer) {
  seedEdgeNeXt(layer, 'layers.0.1.3.blocks.2');
  layer('layers.1')[0] = 1;
  layer('layers.3.0.0')[4] = 1;
  layer('layers.3.1.0')[4] = 1;
  // Fastai PixelShuffle maps phase one to row 0, column 1.
  layer('layers.4.shuf.0.0')[304] = 1;
  layer('layers.4.conv1.0')[4] = 1;
  layer('layers.4.conv2.0')[4] = 1;
  // Phase two maps to row 1, column 0 in the final shuffle.
  layer('layers.5.0.0')[2 * 100] = 1;
  layer('layers.9.0')[2 * 103] = 32;
  layer('layers.9.0')[4 * 103 + 3] = -0.25;
}

function edgeNeXtActivationOnCPU() {
  // At /32 the spatial extent is 1×1. The first head's nonzero cosine scores are
  // +1 and -1. Its two nonzero values are 2 and 6 with weights 2 and 1/2, and 36
  // other keys have unit softmax weights. The output projection multiplies by four.
  const projected = (4 * (2 * 2 + 6 / 2)) / (2 + 1 / 2 + 36);
  const mean = projected / 304;
  const variance = (projected ** 2 * 303) / 304 ** 2;
  const value = (projected - mean) / Math.sqrt(variance + 1e-6) / 16;
  // Integrate the normal PDF from zero using its power series at this small positive value.
  let power = value;
  let integral = value;
  for (let order = 1; order <= 15; order++) {
    power *= -(value ** 2) / (2 * order);
    integral += power / (2 * order + 1);
  }
  return value * (0.5 + integral / Math.sqrt(2 * Math.PI));
}

function legacyActivationOnCPU() {
  let value = edgeNeXtActivationOnCPU();
  // The live path has two middle convolutions, a shuffle convolution, the skip
  // merge and its two convolutions, the last shuffle, and the residual activation.
  for (let pass = 0; pass < 8; pass++) value *= Math.tanh(Math.log1p(Math.exp(value)));
  return 32 * value;
}

function pixelChannels(data: readonly number[], pixel: number) {
  return [0, 1, 2, 3].map(channel => data[channel * 32 * 32 + pixel]);
}

function compareChannels(actual: readonly number[], expected: readonly number[]) {
  for (const [channel, value] of expected.entries()) expect(actual[channel]).toBeCloseTo(value, 4);
}

async function checkDeepFixture(
  context: Parameters<typeof requireTestDevice>[1],
  modelVersion: 2 | 4,
  encoders: readonly RasterCloudMaskEncoder[],
  configureWeights: (encoder: RasterCloudMaskEncoder, layer: Layer) => void,
  checkpoints: readonly {pixel: number; logits: readonly number[]}[]
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device, context);
  const {graph, props, outputs, destroy} = createCloudFixture(device, false, {
    width: 32,
    modelVersion,
    encoders,
    configureWeights
  });
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const model = new GPURasterCloudMask({...props, halo: 0});
    graph.add(model);
    compiled = graph.compile();
    const execution = compiled.createExecution({
      maximumInvocationCount: Number.MAX_SAFE_INTEGER,
      maximumNodeCount: 1
    });
    const logitsEncoder = device.createCommandEncoder();
    for (let step = 0; step < execution.plan.stepCount - 2; step++) {
      execution.encodeNext(logitsEncoder, {parameters: undefined});
    }
    device.submit(logitsEncoder.finish());
    const actualLogits = await readFloat32(outputs.probabilities.buffer);
    expect(await readUint32(outputs.complete.buffer)).toEqual([0]);
    for (const {pixel, logits} of checkpoints)
      compareChannels(pixelChannels(actualLogits, pixel), logits);

    const outputEncoder = device.createCommandEncoder();
    execution.encodeNext(outputEncoder, {parameters: undefined});
    execution.encodeNext(outputEncoder, {parameters: undefined});
    device.submit(outputEncoder.finish());
    expect(await readUint32(outputs.complete.buffer)).toEqual([1]);
    expect(await readUint32(outputs.approximation.buffer)).toEqual([0]);
    const probabilities = await readFloat32(outputs.probabilities.buffer);
    const labels = await readUint32(outputs.labels.buffer);
    const validity = await readUint32(outputs.validity.buffer);
    for (const {pixel, logits} of checkpoints) {
      compareChannels(pixelChannels(probabilities, pixel), softmaxOnCPU(logits));
      expect(labels[pixel]).toBe(logits.indexOf(Math.max(...logits)));
      expect(validity[pixel]).toBe(1);
    }
  } finally {
    compiled?.destroy();
    destroy();
  }
}

it('matches patch logits from deep RegNet and EdgeNeXt paths and their V4 ensemble', async context => {
  let regnet = 2;
  // Each stage copies one positive channel through the grouped spatial center, gates
  // it by sigmoid of its spatial mean, and projects it back to channel eight.
  for (let stage = 0; stage < 4; stage++) regnet /= 1 + Math.exp(-regnet);
  const logits = [regnet / 2, edgeNeXtActivationOnCPU() / 2, 0.25, 0.125];
  await checkDeepFixture(context, 4, ['regnety_004', 'edgenext_small'], seedModernEnsemble, [
    {pixel: 0, logits},
    {pixel: 31 * 32 + 31, logits}
  ]);
}, 90_000);

it('matches V2 Dynamic U-Net patch logits that depend on both pixel-shuffle phases', async context => {
  const positive = legacyActivationOnCPU();
  const baseline = [0, 0, 0, -0.25];
  await checkDeepFixture(context, 2, ['edgenext_small'], (_, layer) => seedLegacyDecoder(layer), [
    {pixel: 2 * 32 + 16, logits: [0, 0, positive, -0.25]},
    {pixel: 2 * 32 + 18, logits: baseline},
    {pixel: 2 * 32 + 12, logits: baseline},
    {pixel: 16, logits: baseline}
  ]);
}, 90_000);
