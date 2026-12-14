// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import {GPUModalBank} from '../../src/gpu-synthesis/gpu-modal-bank';
import {packModalBankParameters} from '../../src/gpu-synthesis/modal-bank-parameters';
import {SYNTHESIS_SAMPLE_RATE} from '../../src/gpu-synthesis/gpu-synthesis-types';
import type {ModalModel} from '../../src/modal-analysis/modal-model';

const BLOCK_FRAMES = 512;
const WARMUP_BLOCKS = 8;
const MEASURED_BLOCKS = 31;

test.skipIf(import.meta.env['VITE_GPU_MODAL_BANK_BENCHMARK'] !== 'true')(
  'measures modal ringing throughput against the 512-frame spike reference',
  {timeout: 120_000},
  async () => {
    const testDevice = await getWebGPUTestDevice();
    requireTestDevice(testDevice);
    const device = testDevice;
    const queue = (device.handle as GPUDevice).queue;
    const timestamp = device.features.has('timestamp-query');
    const querySet = timestamp ? device.createQuerySet({type: 'timestamp', count: 2}) : undefined;
    const rows = [];
    try {
      // The 512-frame timestamp rows in the GPU audio spike's results/kernels.json.
      for (const [elementCount, modeCount, spikeMedian, spikeP95] of [
        [1024, 32, 1.937762, 2.666676],
        [256, 128, 1.664849, 2.013342],
        [64, 512, 1.646768, 2.064143]
      ]) {
        const frequencies = Float64Array.from({length: modeCount}, (_, index) => 125 + index * 39);
        const model: ModalModel = {
          modeCount,
          vertexCount: 1,
          vertexPositions: new Float32Array(3),
          frequencies,
          dampingRatios: frequencies.map(
            (frequency, index) =>
              Math.log(1000) / ((0.8 + (index % 7) / 10) * 2 * Math.PI * frequency)
          ),
          modeShapes: new Float32Array(modeCount).fill(1),
          radiationWeights: new Float64Array(modeCount).fill(1 / modeCount)
        };
        const elements = Array.from({length: elementCount}, () => ({model}));
        const {layout, parameters, shapes} = packModalBankParameters(elements, {
          blockFrames: BLOCK_FRAMES,
          sampleRate: SYNTHESIS_SAMPLE_RATE,
          excitationCapacity: 1
        });
        const state = new Float32Array(layout.stateLength);
        for (const element of layout.elements) {
          for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
            state[element.stateOffset + 2 * modeIndex + 1] = 0.01 * Math.cos(0.32 * modeIndex);
          }
        }
        const graph = new GPUCommandGraph(device);
        const buffers: Buffer[] = [];
        function bind(id: string, data: Float32Array) {
          const buffer = device.createBuffer({id, data, usage: Buffer.STORAGE | Buffer.COPY_DST});
          buffers.push(buffer);
          const resource = graph.importBuffer(
            {id, byteLength: buffer.byteLength, usage: buffer.usage},
            buffer
          );
          return graph.createDataView(resource, {format: 'float32' as const, length: data.length});
        }

        try {
          graph.add(
            new GPUModalBank({
              layout,
              parameters: bind('parameters', parameters),
              shapes: bind('shapes', shapes),
              state: bind('state', state),
              excitations: bind('excitations', createExcitationRecords(1)),
              output: bind('pressure', new Float32Array(layout.outputLength))
            })
          );
          const compiled = graph.compile();
          try {
            const submitBlock = async (measure: boolean): Promise<number> => {
              const encoder = device.createCommandEncoder(
                measure && querySet
                  ? {
                      measureExecutionTime: true,
                      timeProfilingQuerySet: querySet
                    }
                  : {}
              );
              const encoding = compiled.encode(encoder, {parameters: undefined});
              const start = performance.now();
              device.submit(encoder.finish());
              if (measure && timestamp) {
                const result = await encoding.readTimings();
                expect(result.gpuTimeMilliseconds).toBeDefined();
                return result.gpuTimeMilliseconds!;
              }
              await queue.onSubmittedWorkDone();
              return performance.now() - start;
            };
            for (let block = 0; block < WARMUP_BLOCKS; block++) await submitBlock(false);
            const timings: number[] = [];
            for (let block = 0; block < MEASURED_BLOCKS; block++)
              timings.push(await submitBlock(true));
            timings.sort((left, right) => left - right);
            const medianMilliseconds = timings[Math.floor(timings.length / 2)];
            const p95Milliseconds = timings[Math.ceil(0.95 * timings.length) - 1];
            expect(medianMilliseconds).toBeGreaterThan(0);
            expect(Number.isFinite(p95Milliseconds)).toBe(true);
            rows.push({
              elementCount,
              modeCount,
              medianMilliseconds,
              p95Milliseconds,
              spikeMedian,
              spikeP95
            });
          } finally {
            compiled.destroy();
          }
        } finally {
          for (const buffer of buffers) buffer.destroy();
        }
      }
    } finally {
      querySet?.destroy();
    }
    console.log(timestamp ? 'Timestamp queries, GPU duration' : 'Submit to completion, wall time');
    console.log(
      [
        'Elements | Modes | Median ms | p95 ms | Spike median ms | Spike p95 ms',
        ...rows.map(row =>
          [
            row.elementCount,
            row.modeCount,
            row.medianMilliseconds.toFixed(3),
            row.p95Milliseconds.toFixed(3),
            row.spikeMedian.toFixed(3),
            row.spikeP95.toFixed(3)
          ].join(' | ')
        )
      ].join('\n')
    );
  }
);
