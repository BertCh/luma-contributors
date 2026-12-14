// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {createGPUMimoConvolver, GPUMimoConvolver} from '../../src/gpu-synthesis/gpu-mimo-convolver';
import {
  createCPUMimoConvolver,
  prepareMimoConvolver
} from '../../src/gpu-synthesis/mimo-convolver-cpu';
import type {MimoConvolverSpec} from '../../src/gpu-synthesis/mimo-convolver-types';

const BLOCK_FRAMES = 512;

test('matches direct convolution and the float32 twin with three blocks in flight', {
  timeout: 60_000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const longResponse = new Float32Array(33 * BLOCK_FRAMES + 8);
  longResponse[0] = 0.37;
  longResponse[BLOCK_FRAMES - 1] = 0.12;
  longResponse[BLOCK_FRAMES] = -0.11;
  longResponse[32 * BLOCK_FRAMES + 5] = -0.2;
  longResponse[longResponse.length - 1] = 0.21;
  const denseResponse = Float32Array.from(
    {length: 733},
    (_, frame) => 0.06 * Math.sin(frame * 0.4)
  );
  const spec: MimoConvolverSpec = {
    inputCount: 3,
    outputCount: 3,
    responses: [
      [longResponse, undefined],
      [denseResponse, Float32Array.of(0.23, 0.09)],
      [undefined, Float32Array.of(-0.1, 0, 0.36), new Float32Array(0)]
    ]
  };
  const gpu = await createGPUMimoConvolver(device, spec, {maximumBlocksInFlight: 3});
  const cpu = createCPUMimoConvolver(spec);
  const blockCount = 39;
  const frameCount = BLOCK_FRAMES * blockCount;
  const inputs = Array.from({length: spec.inputCount}, (_, inputIndex) =>
    Float32Array.from(
      {length: frameCount},
      (_, frame) =>
        0.51 * Math.sin((inputIndex + 1) * frame * 0.15) +
        0.23 * Math.cos(1.16 * frame + inputIndex)
    )
  );
  const direct = Array.from({length: spec.outputCount}, (_, outputIndex) => {
    const samples = new Float64Array(frameCount);
    for (const [inputIndex, input] of inputs.entries()) {
      const response = spec.responses[inputIndex]?.[outputIndex];
      response?.forEach((gain, delay) => {
        if (gain === 0) return;
        for (let frame = delay; frame < frameCount; frame++) {
          samples[frame] += input[frame - delay] * gain;
        }
      });
    }
    return samples;
  });
  const peaks = new Float64Array(spec.outputCount);
  const directErrors = new Float64Array(spec.outputCount);
  const twinErrors = new Float64Array(spec.outputCount);
  const completed: number[] = [];
  try {
    for (let batch = 0; batch < blockCount; batch += 3) {
      const pending = Array.from({length: 3}, (_, slot) => {
        const block = batch + slot;
        const start = block * BLOCK_FRAMES;
        const blockInputs = inputs.map(channel => channel.subarray(start, start + BLOCK_FRAMES));
        const gpuOutputs = Array.from({length: spec.outputCount}, () =>
          new Float32Array(BLOCK_FRAMES).fill(Number.NaN)
        );
        const cpuOutputs = Array.from(
          {length: spec.outputCount},
          () => new Float32Array(BLOCK_FRAMES)
        );
        const readback = gpu.process(blockInputs, gpuOutputs);
        cpu.process(blockInputs, cpuOutputs);
        return {
          gpuOutputs,
          cpuOutputs,
          blockInputs,
          done: Promise.resolve(readback).then(() => {
            completed.push(block);
          })
        };
      });
      if (batch === 0) {
        await expect(gpu.process(pending[0].blockInputs, pending[0].gpuOutputs)).rejects.toThrow(
          /maximumBlocksInFlight/
        );
      }
      await Promise.all(pending.map(result => result.done));
      for (const [slot, {gpuOutputs, cpuOutputs}] of pending.entries()) {
        const start = (batch + slot) * BLOCK_FRAMES;
        for (let outputIndex = 0; outputIndex < spec.outputCount; outputIndex++) {
          for (let frame = 0; frame < BLOCK_FRAMES; frame++) {
            const expected = direct[outputIndex][start + frame];
            const actual = gpuOutputs[outputIndex][frame];
            peaks[outputIndex] = Math.max(peaks[outputIndex], Math.abs(expected));
            directErrors[outputIndex] = Math.max(
              directErrors[outputIndex],
              Math.abs(actual - expected)
            );
            twinErrors[outputIndex] = Math.max(
              twinErrors[outputIndex],
              Math.abs(actual - cpuOutputs[outputIndex][frame])
            );
          }
        }
      }
    }
    expect(completed).toEqual(Array.from({length: blockCount}, (_, index) => index));
    const relativeDirect = Array.from(directErrors, (error, index) => error / (peaks[index] || 1));
    const relativeTwin = Array.from(twinErrors, (error, index) => error / (peaks[index] || 1));
    console.log({gpuVersusDirect: relativeDirect, gpuVersusTwin: relativeTwin});
    expect(Math.max(...relativeDirect)).toBeLessThanOrEqual(1e-5);
    expect(Math.max(...relativeTwin)).toBeLessThanOrEqual(1e-5);
    expect(directErrors[2]).toBe(0);

    const silence = Array.from({length: spec.inputCount}, () => new Float32Array(BLOCK_FRAMES));
    const beforeReset = Array.from(
      {length: spec.outputCount},
      () => new Float32Array(BLOCK_FRAMES)
    );
    const afterReset = Array.from({length: spec.outputCount}, () =>
      new Float32Array(BLOCK_FRAMES).fill(1)
    );
    const beforeResetReadback = gpu.process(silence, beforeReset);
    gpu.reset();
    const afterResetReadback = gpu.process(silence, afterReset);
    gpu.destroy();
    await Promise.all([beforeResetReadback, afterResetReadback]);
    expect(beforeReset[0].some(sample => Math.abs(sample) > 0.01)).toBe(true);
    expect(afterReset.every(channel => channel.every(sample => sample === 0))).toBe(true);
    await expect(gpu.process(silence, afterReset)).rejects.toThrow(/destroyed/);
  } finally {
    gpu.destroy();
    cpu.destroy();
  }
});

test('consumes a graph-produced input at a custom block size and respects packed view offsets', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const blockFrames = 32;
  const response = new Float32Array(blockFrames + 2);
  response[1] = 2;
  response[blockFrames + 1] = -0.5;
  const {layout, routing, spectra} = prepareMimoConvolver(
    {inputCount: 1, outputCount: 1, responses: [[response]]},
    blockFrames
  );
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const byteOffset = 24;
  function bind<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    data?: Float32Array | Uint32Array
  ) {
    const byteLength = byteOffset + length * (format === 'float32x2' ? 8 : 4);
    const usage = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
    const buffer = device.createBuffer({id, byteLength, usage});
    buffers.push(buffer);
    if (data) buffer.write(data, byteOffset);
    const resource = graph.importBuffer({id, byteLength, usage}, buffer);
    return {buffer, view: graph.createDataView(resource, {format, byteOffset, length})};
  }
  try {
    const inputs = createTransientView(graph, 'synthesized-pressure', 'float32', blockFrames);
    const output = bind('output', 'float32', blockFrames);
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'source',
        operation: 'test source',
        invocationCount: blockFrames,
        bindings: [getWGSLKernelBinding('inputs', inputs, 'read_write')],
        body: 'inputs[inputsOffset + index] = select(0.0, 1.0, index == 0u);'
      })
    );
    const convolver = new GPUMimoConvolver({
      ...layout,
      inputs,
      outputs: output.view,
      routing: bind('routing', 'uint32', routing.length, routing).view,
      spectra: bind('spectra', 'float32x2', spectra.length / 2, spectra).view,
      previousInput: bind('previous', 'float32', blockFrames).view,
      delayLine: bind('delay', 'float32x2', layout.partitionCount * (blockFrames + 1)).view,
      clock: bind('clock', 'uint32', 2).view
    });
    graph.add(convolver);
    const compiled = graph.compile();
    try {
      expect(compiled.stats.nodeOrder.length).toBe(convolver.estimatedCommandNodeCount + 1);
      for (const expected of [2, 1.5]) {
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        const bytes = await output.buffer.readAsync(byteOffset, blockFrames * 4);
        const samples = new Float32Array(bytes.buffer, bytes.byteOffset, blockFrames);
        for (let frame = 0; frame < blockFrames; frame++) {
          expect(samples[frame]).toBeCloseTo(frame === 1 ? expected : 0, 5);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

test('overwrites outputs with silence when every route is missing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const gpu = await createGPUMimoConvolver(device, {inputCount: 1, outputCount: 1, responses: []});
  try {
    const output = new Float32Array(BLOCK_FRAMES).fill(1);
    await gpu.process([new Float32Array(BLOCK_FRAMES).fill(1)], [output]);
    expect(output.every(sample => sample === 0)).toBe(true);
  } finally {
    gpu.destroy();
  }
});
