// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getStableTimeStep,
  getWaveEquationParameterValues,
  GPUWaveEquation2D
} from '@luma-contributors/acoustics/wave-simulation';
import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';

const STEP_COUNT = 64;
const SAMPLE_COUNT = 5;

test.skipIf(import.meta.env['VITE_WAVE_EQUATION_THROUGHPUT_BENCHMARK'] !== 'true').each([
  {cellCountX: 1_765, cellCountY: 882, cellSize: 0.017},
  {cellCountX: 512, cellCountY: 256, cellSize: 30 / 512}
])(
  'measures warm wave throughput at $cellCountX by $cellCountY cells',
  {timeout: 120_000},
  async ({cellCountX, cellCountY, cellSize}) => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const queue = (device.handle as GPUDevice).queue;
    const graph = new GPUCommandGraph(device);
    const simulation = {boundary: 'free', stiffness: 0, damping: 0} as const;
    const spatialGrid = {dimensions: 2 as const, cellCountX, cellCountY, cellSize, waveSpeed: 343};
    const grid = {...spatialGrid, timeStep: getStableTimeStep(spatialGrid, simulation, 0.95)};
    const cellCount = cellCountX * cellCountY;
    const initialField = new Float32Array(cellCount);
    initialField[Math.floor(cellCountY / 2) * cellCountX + Math.floor(cellCountX / 2)] = 1;
    const buffers: Buffer[] = [];

    const createView = (id: string, values: Float32Array) => {
      const buffer = device.createBuffer({
        id,
        data: values,
        usage: Buffer.STORAGE | Buffer.COPY_DST
      });
      buffers.push(buffer);
      const resource = graph.importBuffer(
        {id, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      return graph.createDataView(resource, {format: 'float32', length: values.length});
    };

    try {
      graph.add(
        new GPUWaveEquation2D({
          grid,
          simulation,
          stepCount: STEP_COUNT,
          parameters: createView('settings', getWaveEquationParameterValues({damping: 0})),
          output: {
            current: createView('current', initialField),
            previous: createView('previous', initialField)
          }
        })
      );
      const compiled = graph.compile();
      try {
        const submitWaveSteps = () => {
          const encoder = device.createCommandEncoder({id: 'wave-equation-throughput'});
          compiled.encode(encoder, {parameters: undefined});
          device.submit(encoder.finish());
          return queue.onSubmittedWorkDone();
        };

        await submitWaveSteps();
        const elapsedMilliseconds: number[] = [];
        for (let sample = 0; sample < SAMPLE_COUNT; sample++) {
          const startTime = performance.now();
          await submitWaveSteps();
          elapsedMilliseconds.push(performance.now() - startTime);
        }
        const elapsedSeconds =
          elapsedMilliseconds.reduce((total, elapsed) => total + elapsed, 0) / 1_000;
        const cellUpdatesPerSubmission = cellCount * STEP_COUNT;
        const cellUpdatesPerSecond = (cellUpdatesPerSubmission * SAMPLE_COUNT) / elapsedSeconds;
        expect(Number.isFinite(cellUpdatesPerSecond) && cellUpdatesPerSecond > 0).toBe(true);
        console.log(
          `WAVE_EQUATION_THROUGHPUT_BENCHMARK ${JSON.stringify({
            renderer: device.info.renderer || device.info.vendor,
            cellCountX,
            cellCountY,
            cellCount,
            stepCount: STEP_COUNT,
            cellUpdatesPerSubmission,
            elapsedMilliseconds,
            cellUpdatesPerSecond
          })}`
        );
      } finally {
        compiled.destroy();
      }
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
);
