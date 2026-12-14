// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import type {
  SynthesisElement,
  SynthesisEngine
} from '../../src/gpu-synthesis/synthesis-engine-types';
import {findNearestVertex} from '../../src/physical-synthesis/modal-resonator-bank';
import {createHarpSoundboardModel} from '../../src/physical-synthesis/modal-body';
import {createHarpString} from '../../src/physical-synthesis/string-instruments';

const BLOCK_FRAMES = 512;
const BLOCK_COUNT = 94;
const BOARD_LENGTH = 1.4;
const BOARD_WIDTH = 0.3;

async function renderHarp(engine: SynthesisEngine): Promise<Float32Array> {
  expect(
    engine.schedule('string', 0, {kind: 'pluck', time: 0, position: 0.28, force: 1}).status
  ).toBe('scheduled');
  const output = new Float32Array(BLOCK_COUNT * BLOCK_FRAMES);
  for (let block = 0; block < BLOCK_COUNT; block++) {
    const result = await engine.renderBlock();
    output.set(result.samples!.subarray(0, BLOCK_FRAMES), block * BLOCK_FRAMES);
    engine.releaseBlock(result);
  }
  return output;
}

function findLag(actual: Float32Array, expected: Float32Array): number {
  let bestLag = 0;
  let best = -Infinity;
  for (let lag = -32; lag <= 32; lag++) {
    let sum = 0;
    for (let frame = Math.max(0, -lag); frame < 8192 && frame + lag < actual.length; frame++) {
      sum += actual[frame + lag] * expected[frame];
    }
    if (sum > best) {
      best = sum;
      bestLag = lag;
    }
  }
  return bestLag;
}

test('the GPU engine matches its CPU twin for harp strings on the tapered soundbox', {
  timeout: 120000
}, async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const model = createHarpSoundboardModel({
    lengthX: BOARD_LENGTH,
    lengthY: BOARD_WIDTH,
    body: 'tapered-soundbox'
  });
  const driveVertex = findNearestVertex(model, 0.46 * BOARD_LENGTH, 0.5 * BOARD_WIDTH, 0);
  const rows: string[] = [];
  for (const pitch of [36, 43, 53, 72]) {
    const {properties} = createHarpString(pitch, {sampleRate: 48000});
    const elements: SynthesisElement[] = [
      {
        id: 'body',
        kind: 'modal',
        model,
        outputGain: 1,
        driveVertex,
        radiationLaw: 'acceleration'
      },
      {id: 'string', kind: 'string', bodyId: 'body', ...properties}
    ];
    const gpu = new GPUSynthesisEngine({device, elements});
    const cpu = new CPUSynthesisEngine({elements});
    try {
      const [actual, expected] = [await renderHarp(gpu), await renderHarp(cpu)];
      let peak = 0;
      let error = 0;
      for (let frame = 0; frame < expected.length; frame++) {
        expect(Number.isFinite(actual[frame])).toBe(true);
        peak = Math.max(peak, Math.abs(expected[frame]));
        error = Math.max(error, Math.abs(actual[frame] - expected[frame]));
      }
      const relativeError = error / peak;
      const lag = findLag(actual, expected);
      rows.push(
        `| ${pitch} | ${model.modeCount} | ${relativeError.toExponential(3)} | ${lag} | ${peak.toExponential(3)} |`
      );
      expect(peak).toBeGreaterThan(0);
      expect(relativeError).toBeLessThan(1e-3);
      expect(lag).toBe(0);
    } finally {
      gpu.destroy();
      cpu.destroy();
    }
  }
  console.log(
    [
      '| MIDI | Body modes | GPU vs CPU peak error / peak | Lag | Peak |',
      '|---|---:|---:|---:|---:|',
      ...rows
    ].join('\n')
  );
});
