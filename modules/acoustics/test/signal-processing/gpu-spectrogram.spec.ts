// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeSpectrogramOnCPU,
  CPUSpectrogramOperation,
  getGPUSpectrogramParameterValues,
  GPU_SPECTROGRAM_PARAMETER_LENGTH,
  GPUSpectrogram,
  GPUSpectrogramOperation,
  type GPUSpectrogramSettings,
  type SpectrogramOperationProps
} from '@luma-contributors/acoustics/signal-processing';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../analysis/test/utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';

function createChirpWithNoise(length: number): Float32Array {
  const sampleRate = 48000;
  const startingFrequency = 200;
  const sweepRate = 36000;
  let randomState = 123456789;
  return Float32Array.from({length}, (_, sampleIndex) => {
    const time = sampleIndex / sampleRate;
    const cycles = startingFrequency * time + (sweepRate * time ** 2) / 2;
    randomState = (Math.imul(randomState, 1664525) + 1013904223) >>> 0;
    const noise = randomState / 2 ** 32 - 0.5;
    return 0.8 * Math.sin(2 * Math.PI * cycles) + 0.05 * noise;
  });
}

function compareSpectrograms(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  settings: GPUSpectrogramSettings
) {
  const {decibels = 0, floorDecibels = -120} = settings;
  expect(actual).toHaveLength(expected.length);
  let maximumMagnitude = 0;
  let maximumError = 0;
  let maximumErrorAboveFloor = 0;
  let maximumErrorNearFloor = 0;
  for (let index = 0; index < actual.length; index++) {
    expect(Number.isFinite(actual[index]) && Number.isFinite(expected[index])).toBe(true);
    const error = Math.abs(actual[index] - expected[index]);
    maximumMagnitude = Math.max(maximumMagnitude, Math.abs(expected[index]));
    maximumError = Math.max(maximumError, error);
    if (decibels) {
      expect(actual[index]).toBeGreaterThanOrEqual(Math.fround(floorDecibels));
      if (expected[index] > floorDecibels + 20) {
        maximumErrorAboveFloor = Math.max(maximumErrorAboveFloor, error);
      } else {
        maximumErrorNearFloor = Math.max(maximumErrorNearFloor, error);
      }
    }
  }
  if (decibels) {
    // Below floor + 20 dB the logarithm amplifies float32 FFT error in the quiet bins.
    expect(maximumErrorAboveFloor).toBeLessThan(0.01);
    expect(maximumErrorNearFloor).toBeLessThan(0.1);
    return {maximumErrorAboveFloor, maximumErrorNearFloor};
  }
  expect(maximumError).toBeLessThan(1e-4 * maximumMagnitude + 1e-6);
  return {maximumError, maximumMagnitude};
}

const SCENARIOS = [
  {
    name: '1024-sample Blackman–Harris chirp frames',
    signal: createChirpWithNoise(4817),
    shape: {frameSize: 1024, hopSize: 256, frameCount: 16, window: 'blackman-harris'}
  },
  {
    name: 'two-sample rectangular frames over a one-sample signal',
    signal: Float32Array.of(0.5),
    shape: {frameSize: 2, hopSize: 0xffffffff, frameCount: 3, window: 'rectangular'}
  }
] as const;

for (const {name, signal, shape} of SCENARIOS) {
  test(`GPU and CPU operation parity for ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const props: SpectrogramOperationProps = {
      ...shape,
      signal: 'samples',
      signalLength: signal.length,
      parameters: 'settings',
      output: {magnitudes: 'gpuMagnitudes'}
    };
    for (const settings of [
      {gain: 0.75},
      {decibels: 1, gain: 1.25, floorDecibels: -60, startSample: signal.length > 1 ? 17 : 0}
    ] as const) {
      const {gpuMagnitudes, cpuMagnitudes} = await runOperationGraph(device, {
        inputs: {
          samples: {format: 'float32', values: signal},
          settings: {format: 'float32', values: getGPUSpectrogramParameterValues(settings)}
        },
        operations: [
          new GPUSpectrogramOperation(props),
          new CPUSpectrogramOperation({
            ...props,
            id: 'cpu-spectrogram',
            output: {magnitudes: 'cpuMagnitudes'}
          })
        ],
        outputs: ['gpuMagnitudes', 'cpuMagnitudes']
      });
      expect(gpuMagnitudes).toHaveLength(shape.frameCount * (shape.frameSize / 2 + 1));
      const errors = compareSpectrograms(gpuMagnitudes, cpuMagnitudes, settings);
      if (shape.frameSize === 2) {
        const paddedValue = 'floorDecibels' in settings ? settings.floorDecibels : 0;
        expect(Array.from(gpuMagnitudes.subarray(2))).toEqual(Array(4).fill(paddedValue));
      }
      console.log({name, settings, ...errors});
    }
  });
}

test('replays a compiled spectrogram with new scale, gain, floor and offset values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const signal = Float32Array.of(0.25, -0.75, 0.5, 0.125, 0.5);
  const shape = {frameSize: 4, hopSize: 2, frameCount: 3, window: 'hann'} as const;
  const magnitudeCount = shape.frameCount * (shape.frameSize / 2 + 1);
  const inputBuffer = createInputBuffer(device, Float32Array.of(-99, ...signal));
  const outputBuffer = createOutputBuffer(device, magnitudeCount);
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'spectrogram-settings',
    format: 'float32',
    length: GPU_SPECTROGRAM_PARAMETER_LENGTH
  });
  const graph = new GPUCommandGraph(device);
  const input = graph.importBuffer(
    {id: 'signal', byteLength: inputBuffer.byteLength, usage: inputBuffer.usage},
    inputBuffer
  );
  const output = graph.importBuffer(
    {id: 'magnitudes', byteLength: outputBuffer.byteLength, usage: outputBuffer.usage},
    outputBuffer
  );
  graph.add(
    new GPUSpectrogram({
      ...shape,
      signal: graph.createDataView(input, {
        format: 'float32',
        length: signal.length,
        byteOffset: 4
      }),
      parameters: parameterBuffer.importToGraph(graph),
      output: {
        magnitudes: graph.createDataView(output, {format: 'float32', length: magnitudeCount})
      }
    })
  );
  const compiled = await graph.compileAsync();
  try {
    const values = new Float32Array(GPU_SPECTROGRAM_PARAMETER_LENGTH);
    const submissions: GPUSpectrogramSettings[] = [
      {},
      {gain: 2},
      {gain: 2, decibels: 1},
      {gain: 0.5, decibels: 1, floorDecibels: -24, startSample: 1},
      {gain: 0, decibels: 1, floorDecibels: -33},
      {startSample: 2 ** 24}
    ];
    for (const settings of submissions) {
      parameterBuffer.write(getGPUSpectrogramParameterValues(settings, values));
      submitGraph(device, compiled, undefined);
      const actual = await readFloat32(outputBuffer, magnitudeCount);
      const expected = computeSpectrogramOnCPU(signal, values, shape);
      compareSpectrograms(actual, expected, settings);
      if (settings.gain === 0 || settings.startSample === 2 ** 24) {
        expect(actual).toEqual(Array(magnitudeCount).fill(settings.gain === 0 ? -33 : 0));
      }
    }
  } finally {
    compiled.destroy();
    parameterBuffer.destroy();
    outputBuffer.destroy();
    inputBuffer.destroy();
  }
});
