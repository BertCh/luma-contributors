// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import type {SynthesisElement} from '../../src/gpu-synthesis/synthesis-engine-types';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

const SAMPLE_RATE = 48000;
const BLOCK_FRAMES = 512;
const WINDOW_BLOCKS = 60;
const STRING_POINTS = 100;
const MODES_PER_MODAL = 128;

function createModalModel(modeCount: number, frequency: number): ModalModel {
  return {
    modeCount,
    vertexCount: 1,
    vertexPositions: Float32Array.of(0, 0, 0),
    frequencies: Float64Array.from({length: modeCount}, (_, index) => frequency + index * 101),
    dampingRatios: Float64Array.from({length: modeCount}, () => 0.003),
    modeShapes: Float32Array.from({length: modeCount}, (_, index) => 0.28 * Math.cos(index * 0.9)),
    radiationWeights: Float64Array.from({length: modeCount}, (_, index) => 1 / (index + 1))
  };
}

test.skipIf(import.meta.env['VITE_GPU_SYNTHESIS_ENGINE_BENCHMARK'] !== 'true')(
  'measures the 512-frame synthesis ladder and scaling',
  {timeout: 180000},
  async () => {
    const device = await getWebGPUTestDevice('core-max');
    requireTestDevice(device);
    const rows = [];
    for (const [stringCount, modalCount] of [
      [96, 64],
      [256, 128],
      [512, 256],
      [1024, 512]
    ]) {
      const elements: SynthesisElement[] = [
        {
          id: 'head',
          kind: 'membrane',
          length: 0.22,
          tensionPerLength: 3500,
          arealDensity: 0.35,
          sigmaZero: 4
        }
      ];
      const bodyCount = Math.ceil(stringCount / 4);
      const body = createModalModel(12, 215);
      const modal = createModalModel(MODES_PER_MODAL, 200);
      for (let index = 0; index < bodyCount; index++)
        elements.push({id: `body-${index}`, kind: 'modal', model: body});
      for (let index = 0; index < modalCount; index++)
        elements.push({id: `bar-${index}`, kind: 'modal', model: modal});
      for (let index = 0; index < stringCount; index++) {
        elements.push({
          id: `string-${index}`,
          kind: 'string',
          bodyId: `body-${Math.floor(index / 4)}`,
          ...createStringPhysicalProperties({
            frequency: 100 + (index % 60),
            length: 0.65,
            diameter: 0.0005,
            material: 'steel'
          }),
          intervals: STRING_POINTS - 1
        });
      }
      const engine = new GPUSynthesisEngine({
        device,
        elements,
        readback: false,
        maximumBlocksInFlight: 3,
        blockFrames: BLOCK_FRAMES,
        sampleRate: SAMPLE_RATE,
        statsWindowBlocks: WINDOW_BLOCKS
      });
      try {
        const render = async (blocks: number) => {
          for (let index = 0; index < blocks; index += 3) {
            const base = engine.renderFrame;
            engine.schedule(`bar-${index % modalCount}`, base + 27, {
              kind: 'strike',
              position: 0,
              velocity: 0.3,
              time: 0
            });
            engine.schedule(`string-${index % stringCount}`, base + 181, {
              kind: 'pluck',
              position: 0.37,
              force: 2,
              duration: 0.02,
              time: 0
            });
            engine.schedule('head', base + 549, {
              kind: 'strike',
              position: [0.41, 0.51, 0],
              force: 5,
              duration: 0.011,
              time: 0
            });
            const batch = await Promise.all([
              engine.renderBlock(),
              engine.renderBlock(),
              engine.renderBlock()
            ]);
            for (const block of batch) engine.releaseBlock(block);
          }
        };
        await render(9);
        await render(WINDOW_BLOCKS);
        const {gpuMilliseconds, wallMilliseconds} = engine.getStats();
        expect(gpuMilliseconds.p50).toBeGreaterThan(0);
        expect(gpuMilliseconds.p95).toBeGreaterThanOrEqual(gpuMilliseconds.p50);
        rows.push({
          strings: stringCount,
          stringPoints: STRING_POINTS,
          bodies: bodyCount,
          membraneGrid: '64 x 64',
          modalElements: modalCount,
          modesPerModal: MODES_PER_MODAL,
          medianGpuMilliseconds: gpuMilliseconds.p50,
          p95GpuMilliseconds: gpuMilliseconds.p95,
          medianWallMilliseconds: wallMilliseconds.p50,
          realtimeFactor: (1000 * BLOCK_FRAMES) / SAMPLE_RATE / gpuMilliseconds.p50
        });
      } finally {
        engine.destroy();
      }
    }
    console.log(
      `GPU_SYNTHESIS_ENGINE_BENCHMARK ${JSON.stringify({
        renderer: device.info.renderer || device.info.vendor,
        timing: device.features.has('timestamp-query') ? 'timestamp-query' : 'submit-to-queue-done',
        rows
      })}`
    );
    console.table(rows);
  }
);
