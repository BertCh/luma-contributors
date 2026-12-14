// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {GPUMimoConvolver} from '../../src/gpu-synthesis/gpu-mimo-convolver';
import {
  createCPUMimoConvolver,
  prepareMimoConvolver
} from '../../src/gpu-synthesis/mimo-convolver-cpu';
import type {MimoConvolverSpec} from '../../src/gpu-synthesis/mimo-convolver-types';

const BLOCK_FRAMES = 512;

test.each([
  {inputCount: 64, outputCount: 2, partitionCount: 188, tileCount: 768},
  {inputCount: 32, outputCount: 16, partitionCount: 47, tileCount: 1024},
  {inputCount: 1, outputCount: 1, partitionCount: 1, tileCount: 0}
])('declares valid WebGPU kernels for $inputCount inputs and $outputCount outputs', layout => {
  const {inputCount, outputCount, partitionCount, tileCount} = layout;
  const spectrumPartitionCount = tileCount === 0 ? 0 : inputCount * outputCount * partitionCount;
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const binCount = BLOCK_FRAMES + 1;
    const convolver = new GPUMimoConvolver({
      ...layout,
      spectrumPartitionCount,
      inputs: createTransientView(graph, 'inputs', 'float32', inputCount * BLOCK_FRAMES),
      outputs: createTransientView(graph, 'outputs', 'float32', outputCount * BLOCK_FRAMES),
      routing: createTransientView(graph, 'routing', 'uint32', outputCount + 1 + 4 * tileCount),
      spectra: createTransientView(
        graph,
        'spectra',
        'float32x2',
        Math.max(1, spectrumPartitionCount * binCount)
      ),
      previousInput: createTransientView(graph, 'previous', 'float32', inputCount * BLOCK_FRAMES),
      delayLine: createTransientView(
        graph,
        'delay',
        'float32x2',
        inputCount * partitionCount * binCount
      ),
      clock: createTransientView(graph, 'clock', 'uint32', 2)
    });
    const nodes = convolver.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(sources.size).toBe(convolver.estimatedCommandNodeCount);
    expect(sources.has('gpu-mimo-convolver-multiply')).toBe(tileCount > 0);
  } finally {
    device.destroy();
  }
});

function convolveDirect(spec: MimoConvolverSpec, inputs: Float32Array[]): Float64Array[] {
  const frameCount = inputs[0].length;
  return Array.from({length: spec.outputCount}, (_, outputIndex) => {
    const result = new Float64Array(frameCount);
    for (let inputIndex = 0; inputIndex < spec.inputCount; inputIndex++) {
      const response = spec.responses[inputIndex]?.[outputIndex];
      if (!response) continue;
      for (let tap = 0; tap < response.length; tap++) {
        const gain = response[tap];
        if (gain === 0) continue;
        for (let frame = tap; frame < frameCount; frame++) {
          result[frame] += inputs[inputIndex][frame - tap] * gain;
        }
      }
    }
    return result;
  });
}

test('matches time-domain MIMO across unequal routes, many partitions and delay-line wrap', () => {
  const longResponse = new Float32Array(34 * BLOCK_FRAMES + 7);
  for (let partition = 0; partition <= 34; partition++) {
    longResponse[partition * BLOCK_FRAMES + (partition % 7)] =
      (0.22 * Math.cos(partition * 1.7)) / (1 + partition);
  }
  longResponse[BLOCK_FRAMES - 1] = -0.3;
  const denseResponse = Float32Array.from(
    {length: 2 * BLOCK_FRAMES + 73},
    (_, frame) => 0.03 * Math.sin(frame * 0.46) * Math.exp(-frame / 240)
  );
  const spec: MimoConvolverSpec = {
    inputCount: 4,
    outputCount: 3,
    responses: [
      [longResponse, undefined],
      [Float32Array.of(0.23, -0.08), denseResponse],
      [new Float32Array(0), Float32Array.of(0, 0.17)]
    ]
  };
  const {layout, routing} = prepareMimoConvolver(spec);
  expect(layout.partitionCount).toBe(35);
  expect(layout.spectrumPartitionCount).toBe(40);
  expect(routing.subarray(0, spec.outputCount + 1)).toEqual(Uint32Array.of(0, 3, 5, 5));

  const blockCount = 41;
  const input = Array.from({length: spec.inputCount}, (_, inputIndex) =>
    Float32Array.from(
      {length: blockCount * BLOCK_FRAMES},
      (_, frame) =>
        0.43 * Math.sin(0.037 * (inputIndex + 1) * frame) +
        0.11 * Math.cos(0.31 * frame + inputIndex)
    )
  );
  const expected = convolveDirect(spec, input);
  const twin = createCPUMimoConvolver(spec);
  const output = Array.from({length: spec.outputCount}, () => new Float32Array(BLOCK_FRAMES));
  const peaks = new Float64Array(spec.outputCount);
  const errors = new Float64Array(spec.outputCount);
  for (let block = 0; block < blockCount; block++) {
    const start = block * BLOCK_FRAMES;
    for (const channel of output) channel.fill(Number.NaN);
    twin.process(
      input.map(channel => channel.subarray(start, start + BLOCK_FRAMES)),
      output
    );
    for (let channel = 0; channel < spec.outputCount; channel++) {
      for (let frame = 0; frame < BLOCK_FRAMES; frame++) {
        const reference = expected[channel][start + frame];
        peaks[channel] = Math.max(peaks[channel], Math.abs(reference));
        errors[channel] = Math.max(errors[channel], Math.abs(output[channel][frame] - reference));
      }
    }
  }
  const relativeErrors = Array.from(errors, (error, channel) => error / (peaks[channel] || 1));
  console.log({cpuVersusDirect: relativeErrors});
  expect(Math.max(...relativeErrors)).toBeLessThanOrEqual(1e-5);
  expect(errors[2]).toBe(0);
  twin.destroy();
});

test('reset discards the previous window and delayed partitions, while keeping responses', () => {
  const response = new Float32Array(4 * BLOCK_FRAMES + 1);
  response[0] = 1;
  response[1] = -0.25;
  response[4 * BLOCK_FRAMES] = 0.75;
  const twin = createCPUMimoConvolver({inputCount: 1, outputCount: 1, responses: [[response]]});
  const input = new Float32Array(BLOCK_FRAMES);
  const output = new Float32Array(BLOCK_FRAMES);
  input[0] = 1;
  input[BLOCK_FRAMES - 1] = 0.5;
  twin.process([input], [output]);
  const firstBlock = output.slice();
  expect(firstBlock[0]).toBeCloseTo(1, 6);
  expect(firstBlock[1]).toBeCloseTo(-0.25, 6);
  twin.reset();
  for (let block = 0; block < 6; block++) {
    twin.process([new Float32Array(BLOCK_FRAMES)], [output]);
    expect(output.every(sample => sample === 0)).toBe(true);
  }
  twin.reset();
  twin.process([input], [output]);
  expect(output).toEqual(firstBlock);
  twin.destroy();
  expect(() => twin.process([input], [output])).toThrow(/destroyed/);
});
