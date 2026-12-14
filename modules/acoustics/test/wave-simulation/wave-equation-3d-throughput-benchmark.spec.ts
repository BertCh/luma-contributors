// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUWaveEquation3D} from '../../src/wave-simulation/gpu-wave-equation-3d';
import {
  getStableTimeStep3D,
  getWaveEquation3DParameterValues
} from '../../src/wave-simulation/wave-equation-3d-grid';

const STEP_COUNT = 64;
const SAMPLE_COUNT = 5;

test.skipIf(import.meta.env['VITE_WAVE_EQUATION_THROUGHPUT_BENCHMARK'] !== 'true').each([100, 160])(
  'measures warm acoustic wave throughput on a %i cubed grid',
  {timeout: 120_000},
  async cellCountPerAxis => {
    const testDevice = await getWebGPUTestDevice();
    requireTestDevice(testDevice);
    const device = testDevice;
    const queue = (device.handle as GPUDevice).queue;
    const graph = new GPUCommandGraph(device);
    const cellSize = 0.25;
    const waveSpeed = 343;
    const timeStep = getStableTimeStep3D(cellSize, waveSpeed);
    const grid = {
      cellCountX: cellCountPerAxis,
      cellCountY: cellCountPerAxis,
      cellCountZ: cellCountPerAxis,
      cellSize,
      waveSpeed,
      timeStep,
      origin: [0, 0, 0] as const
    };
    const cellCount = cellCountPerAxis ** 3;
    const planeSize = cellCountPerAxis ** 2;
    const initialField = new Float32Array(cellCount);
    const centre = Math.floor(cellCountPerAxis / 2);
    initialField[centre * (planeSize + cellCountPerAxis + 1)] = 1;
    const materials = new Uint32Array(cellCount).fill(1);
    const lower = Math.floor(cellCountPerAxis / 4);
    const upper = Math.floor(cellCountPerAxis / 3);
    for (let z = lower; z < upper; z++) {
      for (let y = lower; y < upper; y++) {
        const rowStart = z * planeSize + y * cellCountPerAxis;
        materials.fill(0, rowStart + lower, rowStart + upper);
      }
    }
    const buffers: Buffer[] = [];
    function createView<Format extends 'float32' | 'uint32'>(
      id: string,
      data: Float32Array | Uint32Array,
      format: Format
    ) {
      const buffer = device.createBuffer({id, data, usage: Buffer.STORAGE | Buffer.COPY_DST});
      buffers.push(buffer);
      const resource = graph.importBuffer(
        {id, byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      return graph.createDataView(resource, {format, length: data.length});
    }
    try {
      graph.add(
        new GPUWaveEquation3D({
          grid,
          stepCount: STEP_COUNT,
          parameters: createView('settings', getWaveEquation3DParameterValues({}), 'float32'),
          materialAdmittances: createView('admittances', Float32Array.of(0, 0), 'float32'),
          cellMaterials: createView('cell-materials', materials, 'uint32'),
          output: {
            current: createView('current', initialField, 'float32'),
            previous: createView('previous', initialField, 'float32')
          }
        })
      );
      const compiled = graph.compile();
      try {
        const submitWaveSteps = () => {
          const encoder = device.createCommandEncoder({id: 'wave-equation-3d-throughput'});
          compiled.encode(encoder, {parameters: undefined});
          device.submit(encoder.finish());
          return queue.onSubmittedWorkDone();
        };
        await submitWaveSteps();
        const elapsedMilliseconds: number[] = [];
        for (let sample = 0; sample < SAMPLE_COUNT; sample++) {
          const start = performance.now();
          await submitWaveSteps();
          elapsedMilliseconds.push(performance.now() - start);
        }
        const elapsedSeconds =
          elapsedMilliseconds.reduce((total, elapsed) => total + elapsed, 0) / 1000;
        const stepsPerSecond = (STEP_COUNT * SAMPLE_COUNT) / elapsedSeconds;
        expect(stepsPerSecond).toBeGreaterThan(0);
        expect(Number.isFinite(stepsPerSecond)).toBe(true);
        console.log(
          `WAVE_EQUATION_3D_THROUGHPUT_BENCHMARK ${JSON.stringify({
            renderer: device.info.renderer || device.info.vendor,
            cellCountPerAxis,
            cellCount,
            stepCount: STEP_COUNT,
            elapsedMilliseconds,
            cellUpdatesPerSecond: cellCount * stepsPerSecond,
            stepsPerSecond,
            timeStep,
            stepsPerFrameAt60Hz: stepsPerSecond / 60,
            slowedTimeFactor: 1 / (stepsPerSecond * timeStep)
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
