// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUMimoConvolver} from '../../src/gpu-synthesis/gpu-mimo-convolver';
import {prepareMimoConvolver} from '../../src/gpu-synthesis/mimo-convolver-cpu';

const BLOCK_FRAMES = 512;
const SAMPLE_RATE = 48_000;
const WARMUP_BLOCKS = 6;
const MEASURED_BLOCKS = 12;

test.skipIf(import.meta.env['VITE_GPU_MIMO_CONVOLVER_BENCHMARK'] !== 'true')(
  'measures full-history 512-frame convolution at 48 kHz',
  {timeout: 180_000},
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const measurements = [];
    for (const inputCount of [16, 32, 64]) {
      measurements.push(await measureConvolver(device, inputCount, 2, 2));
    }
    measurements.push(await measureConvolver(device, 32, 16, 0.5));
    console.log('GPU MIMO convolver throughput', device.info.renderer || device.info.vendor);
    for (const measurement of measurements) {
      console.log(JSON.stringify(measurement));
    }
  }
);

async function measureConvolver(
  device: Device,
  inputCount: number,
  outputCount: number,
  responseSeconds: number
) {
  const responseLength = responseSeconds * SAMPLE_RATE;
  let noiseState = 97;
  const responses = Array.from({length: inputCount}, () =>
    Array.from({length: outputCount}, () =>
      Float32Array.from({length: responseLength}, (_, frame) => {
        noiseState = (Math.imul(noiseState, 1664525) + 1013904223) >>> 0;
        return 0.01 * (noiseState / 0x80000000 - 1) * Math.exp((-4 * frame) / responseLength);
      })
    )
  );
  const {layout, routing, spectra} = prepareMimoConvolver({inputCount, outputCount, responses});
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const queue = (device.handle as GPUDevice).queue;
  function bind<Format extends 'float32' | 'float32x2' | 'uint32'>(
    id: string,
    format: Format,
    length: number,
    data?: Float32Array | Uint32Array
  ) {
    const byteLength = length * (format === 'float32x2' ? 8 : 4);
    const usage = Buffer.STORAGE;
    const buffer = device.createBuffer({id, byteLength, usage, data});
    buffers.push(buffer);
    const resource = graph.importBuffer({id, byteLength, usage}, buffer);
    return graph.createDataView(resource, {format, length});
  }

  try {
    const input = Float32Array.from({length: inputCount * BLOCK_FRAMES}, (_, index) =>
      Math.sin(index * 0.137)
    );
    graph.add(
      new GPUMimoConvolver({
        ...layout,
        inputs: bind('inputs', 'float32', input.length, input),
        outputs: bind('outputs', 'float32', outputCount * BLOCK_FRAMES),
        routing: bind('routing', 'uint32', routing.length, routing),
        spectra: bind('spectra', 'float32x2', spectra.length / 2, spectra),
        previousInput: bind('previous', 'float32', input.length),
        delayLine: bind(
          'delay',
          'float32x2',
          inputCount * layout.partitionCount * (BLOCK_FRAMES + 1)
        ),
        // New buffers are zeroed, so this starts with a full delay line of silent blocks.
        clock: bind('clock', 'uint32', 2, Uint32Array.of(0, layout.partitionCount))
      })
    );
    const compiled = graph.compile();
    const querySet = device.features.has('timestamp-query')
      ? device.createQuerySet({type: 'timestamp', count: 2 * (compiled.stats.nodeOrder.length + 1)})
      : undefined;
    try {
      function submitBlock(profile = false) {
        const encoder = device.createCommandEncoder({
          timeProfilingQuerySet: profile ? querySet : undefined
        });
        const encoding = compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
        return encoding;
      }
      for (let block = 0; block < WARMUP_BLOCKS; block++) submitBlock();
      await queue.onSubmittedWorkDone();
      const start = performance.now();
      for (let block = 0; block < MEASURED_BLOCKS; block++) submitBlock();
      await queue.onSubmittedWorkDone();
      const submitToCompletionMillisecondsPerBlock = (performance.now() - start) / MEASURED_BLOCKS;
      let gpuMillisecondsPerBlock: number | null = null;
      if (querySet) {
        let totalGpuMilliseconds = 0;
        for (let block = 0; block < MEASURED_BLOCKS; block++) {
          const timing = await submitBlock(true).readTimings();
          expect(timing.gpuStartTimeMilliseconds).toBeDefined();
          expect(timing.gpuEndTimeMilliseconds).toBeDefined();
          totalGpuMilliseconds += timing.gpuEndTimeMilliseconds! - timing.gpuStartTimeMilliseconds!;
        }
        gpuMillisecondsPerBlock = totalGpuMilliseconds / MEASURED_BLOCKS;
        expect(gpuMillisecondsPerBlock).toBeGreaterThan(0);
      }
      expect(submitToCompletionMillisecondsPerBlock).toBeGreaterThan(0);
      return {
        inputCount,
        outputCount,
        responseSeconds,
        gpuMillisecondsPerBlock,
        submitToCompletionMillisecondsPerBlock
      };
    } finally {
      querySet?.destroy();
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}
