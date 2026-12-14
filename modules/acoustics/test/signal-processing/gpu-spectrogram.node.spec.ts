// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeSpectrogramOnCPU,
  CPUSpectrogramOperation,
  getGPUSpectrogramParameterValues,
  GPUSpectrogram,
  GPUSpectrogramOperation,
  type GPUSpectrogramProps,
  type GPUSpectrogramSettings,
  type SpectrogramOperationProps,
  type WindowName
} from '@luma-contributors/acoustics/signal-processing';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, test, describe} from 'vitest';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../../analysis/test/utils/gpu-contributor-test-utils';

function computeWindowWeight(window: WindowName, phase: number): number {
  switch (window) {
    case 'rectangular':
      return 1;
    case 'hann':
      return Math.sin(phase / 2) ** 2;
    case 'blackman-harris': {
      const cosine = Math.cos(phase);
      // Express the second and third harmonics as polynomials of the first.
      return 0.21747 - 0.45325 * cosine + 0.28256 * cosine ** 2 - 0.04672 * cosine ** 3;
    }
  }
}

function computeDirectSpectrogram(
  signal: Float32Array,
  {
    frameSize,
    hopSize,
    frameCount,
    window = 'hann'
  }: Pick<SpectrogramOperationProps, 'frameSize' | 'hopSize' | 'frameCount' | 'window'>,
  {startSample = 0, gain = 1, decibels = 0, floorDecibels = -120}: GPUSpectrogramSettings
): number[] {
  const result: number[] = [];
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    for (let binIndex = 0; binIndex <= frameSize / 2; binIndex++) {
      let real = 0;
      let imaginary = 0;
      for (let sampleIndex = 0; sampleIndex < frameSize; sampleIndex++) {
        const phase = (2 * Math.PI * sampleIndex) / frameSize;
        const sample = signal[startSample + frameIndex * hopSize + sampleIndex] ?? 0;
        const weightedSample = sample * computeWindowWeight(window, phase);
        real += weightedSample * Math.cos(binIndex * phase);
        imaginary -= weightedSample * Math.sin(binIndex * phase);
      }
      const magnitude = gain * Math.sqrt(real ** 2 + imaginary ** 2);
      result.push(decibels ? Math.max(floorDecibels, 20 * Math.log10(magnitude)) : magnitude);
    }
  }
  return result;
}

describe('computeSpectrogramOnCPU', () => {
  const signal = Float32Array.of(1, -0.25, 0.5, 0.125, -0.75, 0.0625, -0.125);
  const scenarios: {
    frameSize: number;
    hopSize: number;
    frameCount: number;
    window: WindowName;
    settings: GPUSpectrogramSettings;
  }[] = [
    {frameSize: 4, hopSize: 2, frameCount: 3, window: 'rectangular', settings: {}},
    {
      frameSize: 4,
      hopSize: 2,
      frameCount: 6,
      window: 'hann',
      settings: {decibels: 1, gain: 1.5, floorDecibels: -60}
    },
    {frameSize: 8, hopSize: 3, frameCount: 3, window: 'hann', settings: {startSample: 1, gain: 2}},
    {
      frameSize: 4,
      hopSize: 3,
      frameCount: 3,
      window: 'blackman-harris',
      settings: {startSample: 2, gain: 0.25, decibels: 1, floorDecibels: -42}
    },
    {
      frameSize: 2,
      hopSize: 0xffffffff,
      frameCount: 3,
      window: 'rectangular',
      settings: {startSample: 1, decibels: 1}
    }
  ];
  for (const {settings, ...shape} of scenarios) {
    test(`matches a direct DFT for ${shape.window}, frame size ${shape.frameSize}`, () => {
      const actual = computeSpectrogramOnCPU(
        signal,
        getGPUSpectrogramParameterValues(settings),
        shape
      );
      const expected = computeDirectSpectrogram(signal, shape, settings);
      expect(actual).toHaveLength(expected.length);
      for (let index = 0; index < actual.length; index++) {
        expect(Math.abs(actual[index] - expected[index])).toBeLessThan(
          settings.decibels ? 4e-6 : 2e-7
        );
      }
    });
  }

  test('peaks at a bin-centered sine with unnormalized one-sided magnitude', () => {
    const frameSize = 64;
    const peakBin = 7;
    const signal = Float32Array.from({length: frameSize}, (_, sampleIndex) =>
      Math.sin((2 * Math.PI * peakBin * sampleIndex) / frameSize)
    );
    const actual = computeSpectrogramOnCPU(signal, getGPUSpectrogramParameterValues(), {
      frameSize,
      hopSize: frameSize,
      frameCount: 1,
      window: 'rectangular'
    });
    for (let binIndex = 0; binIndex < actual.length; binIndex++) {
      const expected = binIndex === peakBin ? frameSize / 2 : 0;
      expect(Math.abs(actual[binIndex] - expected)).toBeLessThan(2e-6);
    }
  });

  test('applies scaling before rounding the magnitude to float32', () => {
    const actual = computeSpectrogramOnCPU(
      Float32Array.of(1, 2 ** -24),
      getGPUSpectrogramParameterValues({gain: 3}),
      {frameSize: 2, hopSize: 2, frameCount: 1, window: 'rectangular'}
    );
    expect(actual[0]).toBe(Math.fround(3 * (1 + 2 ** -24)));
    expect(actual[0]).toBeGreaterThan(3);
  });
});

describe('spectrogram construction and parameters', () => {
  test('packs defaults and validates mutable parameter values', () => {
    expect(getGPUSpectrogramParameterValues()).toEqual(Float32Array.of(0, -120, 1, 0));
    const target = new Float32Array(5).fill(99);
    expect(getGPUSpectrogramParameterValues({decibels: 1, gain: 0, startSample: 7}, target)).toBe(
      target
    );
    expect(target).toEqual(Float32Array.of(1, -120, 0, 7, 99));
    expect(() => getGPUSpectrogramParameterValues({gain: -1})).toThrow(/^gpu-spectrogram.*gain/);
    expect(() => getGPUSpectrogramParameterValues({gain: Number.MAX_VALUE})).toThrow(
      /^gpu-spectrogram.*gain/
    );
    expect(() => getGPUSpectrogramParameterValues({floorDecibels: Infinity})).toThrow(
      /^gpu-spectrogram.*floorDecibels/
    );
    expect(() => getGPUSpectrogramParameterValues({startSample: 2 ** 24 + 1})).toThrow(
      /^gpu-spectrogram.*startSample/
    );
    expect(() => getGPUSpectrogramParameterValues({}, new Float32Array(3))).toThrow(
      /^gpu-spectrogram.*target/
    );
  });

  test('validates shapes, packed views and the command estimate before execution', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const props: GPUSpectrogramProps = {
        id: 'spectrogram-shape',
        frameSize: 8,
        hopSize: 3,
        frameCount: 2,
        signal: createTransientView(graph, 'signal', 'float32', 10),
        parameters: createTransientView(graph, 'parameters', 'float32', 4),
        output: {magnitudes: createTransientView(graph, 'magnitudes', 'float32', 10)}
      };
      expect(() => new GPUSpectrogram({...props, frameSize: 3})).toThrow(
        /^spectrogram-shape.*frameSize.*power of two/
      );
      expect(() => new GPUSpectrogram({...props, frameSize: 4096})).toThrow(
        /^spectrogram-shape.*frameSize.*2048/
      );
      expect(() => new GPUSpectrogram({...props, frameCount: 0})).toThrow(
        /^spectrogram-shape.*frameCount/
      );
      expect(() => new GPUSpectrogram({...props, frameCount: 2 ** 29})).toThrow(
        /^spectrogram-shape.*frameCount.*frameSize/
      );
      expect(() => new GPUSpectrogram({...props, hopSize: 0})).toThrow(
        /^spectrogram-shape.*hopSize/
      );
      expect(() => new GPUSpectrogram({...props, signalLength: 9})).toThrow(
        /^spectrogram-shape.*signal.*9 rows/
      );
      expect(() => new GPUSpectrogram({...props, window: 'unknown' as WindowName})).toThrow(
        /^spectrogram-shape.*window/
      );
      expect(() => new GPUSpectrogram({...props, output: {magnitudes: props.parameters}})).toThrow(
        /^spectrogram-shape.*output.magnitudes.*10 rows/
      );
      expect(() => new GPUSpectrogram({...props, output: {magnitudes: props.signal}})).toThrow(
        /^spectrogram-shape.*output.magnitudes.*signal/
      );

      const wrongFormat = createTransientView(graph, 'wrong', 'uint32', 10);
      expect(
        () =>
          new GPUSpectrogram({...props, signal: wrongFormat as unknown as GraphDataView<'float32'>})
      ).toThrow(/^spectrogram-shape.*signal.*float32/);

      const contributor = new GPUSpectrogram(props);
      props.frameSize = 4;
      props.output.magnitudes = props.parameters;
      createTransientView(graph, 'spectrogram-shape-internal-windowed', 'float32x2', 16);
      const nodes = contributor.getCommandNodes(graph);
      expect(contributor.estimatedCommandNodeCount).toBe(6);
      expect(nodes).toHaveLength(6);
      expect(nodes[0].id).toBe('spectrogram-shape-gather');
      expect(nodes.at(-1)?.id).toBe('spectrogram-shape-magnitude');
      const kernels = getParsedKernelSources(nodes);
      expect(kernels.configurations).toHaveLength(nodes.length);
      expect(kernels.constantsById.get('spectrogram-shape-gather')?.['INVOCATION_COUNT']).toBe(16);
      expect(kernels.constantsById.get('spectrogram-shape-magnitude')?.['INVOCATION_COUNT']).toBe(
        10
      );
    } finally {
      device.destroy();
    }
  });

  test('rejects oversize FFT scratch before declaring any scratch views', () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const frameSize = 2048;
      const frameCount =
        Math.floor(device.limits.maxStorageBufferBindingSize / (frameSize * 8)) + 1;
      const contributor = new GPUSpectrogram({
        id: 'spectrogram-preflight',
        frameSize,
        hopSize: 256,
        frameCount,
        signal: createTransientView(graph, 'signal', 'float32', 1),
        parameters: createTransientView(graph, 'parameters', 'float32', 4),
        output: {
          magnitudes: createTransientView(
            graph,
            'magnitudes',
            'float32',
            frameCount * (frameSize / 2 + 1)
          )
        }
      });
      expect(contributor.estimatedCommandNodeCount).toBe(14);
      expect(() => contributor.getCommandNodes(graph)).toThrow(
        /^spectrogram-preflight.*frameCount \* frameSize complex scratch.*limit/
      );
      expect(() =>
        createTransientView(graph, 'spectrogram-preflight-internal-windowed', 'float32x2', 1)
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  test('both graph operations validate names and output geometry at construction', () => {
    const props: SpectrogramOperationProps = {
      id: 'spectrogram-operation',
      signal: 'signal',
      signalLength: 5,
      parameters: 'settings',
      frameSize: 4,
      hopSize: 2,
      frameCount: 2,
      output: {magnitudes: 'magnitudes'}
    };
    for (const Operation of [GPUSpectrogramOperation, CPUSpectrogramOperation]) {
      expect(new Operation(props).id).toBe('spectrogram-operation');
      expect(() => new Operation({...props, frameCount: 0})).toThrow(
        /^spectrogram-operation.*frameCount/
      );
      expect(() => new Operation({...props, output: {magnitudes: 'signal'}})).toThrow(
        /^spectrogram-operation.*output.*signal/
      );
    }
  });
});
