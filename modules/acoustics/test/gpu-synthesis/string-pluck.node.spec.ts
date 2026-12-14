// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ComputePipelineProps} from '@luma.gl/core';
import {expect, test} from 'vitest';
import {createNullWebGPUDevice} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {
  type BankExcitation,
  ExcitationScheduler
} from '../../src/gpu-synthesis/excitation-scheduler';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {EXCITATION_RECORD} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {
  getSynthesisArithmetic,
  getSynthesisPulseForce,
  StiffStringBankTwin
} from '../../src/gpu-synthesis/string-bank-cpu';
import {createStiffStringBankParameters} from '../../src/gpu-synthesis/string-bank-parameters';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import type {
  SynthesisModalElement,
  SynthesisStringElement
} from '../../src/gpu-synthesis/synthesis-engine-types';

const SAMPLE_RATE = 32768;
const STRING = {
  id: 'string',
  kind: 'string',
  bodyId: 'body',
  length: 1,
  tension: 90,
  linearDensity: 1e-5,
  diameter: 0.001,
  youngsModulus: 0,
  frequencyIndependentDecayRate: 0,
  frequencyDependentDecayCoefficient: 0,
  intervals: 8
} as const satisfies SynthesisStringElement;
const BODY: SynthesisModalElement = {
  id: 'body',
  kind: 'modal',
  outputGain: 1,
  model: {
    modeCount: 1,
    vertexCount: 1,
    vertexPositions: Float32Array.of(0, 0, 0),
    modeShapes: Float32Array.of(1),
    frequencies: Float64Array.of(196),
    dampingRatios: Float64Array.of(0.02),
    radiationWeights: Float64Array.of(1)
  }
};
const PLUCK = {kind: 'pluck', time: 0, position: 0.5, force: 4} as const;
const RAMP = {
  bank: 'string',
  kind: 'pluck',
  elementIndex: 0,
  pluckTiming: 'release',
  positionX: PLUCK.position,
  amplitude: PLUCK.force,
  duration: 5 / SAMPLE_RATE,
  width: 0.01
} as const satisfies BankExcitation;
const ARITHMETIC = getSynthesisArithmetic(Float32Array);

function readRamp(scheduler: ExcitationScheduler, blocks: number, blockFrames: number): number[] {
  const forces: number[] = [];
  for (let block = 0; block < blocks; block++) {
    scheduler.prepareBlock();
    const records = scheduler.records.string;
    for (let frame = 0; frame < blockFrames; frame++) {
      forces.push(
        records[EXCITATION_RECORD.ELEMENT] < 0
          ? 0
          : getSynthesisPulseForce(records, 0, frame, 1 / SAMPLE_RATE, true, ARITHMETIC)
      );
    }
  }
  return forces;
}

test('release ramps retain peak and release across blocks, compression, and frame wrap', () => {
  const start = 2 ** 31 - 2;
  const scheduler = new ExcitationScheduler(4, SAMPLE_RATE, 1, 'play-at-next-block', start);
  const release = (start + 6) | 0;
  expect(scheduler.schedule(release, RAMP)).toEqual({status: 'scheduled', frame: release});
  expect(readRamp(scheduler, 2, 4)).toEqual([0, 0, 1, 2, 3, 4, 0, 0]);
  expect(scheduler.compressedPluckCount).toBe(0);

  scheduler.resetTo(start);
  const compressedRelease = (start + 3) | 0;
  expect(scheduler.schedule(compressedRelease, RAMP)).toEqual({
    status: 'scheduled',
    frame: compressedRelease
  });
  const restored = new ExcitationScheduler(4, SAMPLE_RATE, 1, 'play-at-next-block', 0);
  restored.importState(start, scheduler.exportState());
  expect(readRamp(restored, 1, 4)).toEqual([0, 2, 4, 0]);
  expect(restored.lateExcitations).toBe(0);
  expect(restored.compressedPluckCount).toBe(1);

  for (const [frame, status] of [
    [start, 'scheduled'],
    [start - 1, 'late']
  ] as const) {
    restored.resetTo(start);
    expect(restored.schedule(frame, RAMP)).toEqual({status, frame: start});
    expect(readRamp(restored, 1, 4)).toEqual([4, 0, 0, 0]);
  }
  expect(restored.compressedPluckCount).toBe(3);
  expect(restored.lateExcitations).toBe(1);
  const dropped = new ExcitationScheduler(4, SAMPLE_RATE, 1, 'drop', start);
  expect(dropped.schedule(start - 1, RAMP)).toEqual({status: 'dropped', reason: 'late'});
  expect(dropped.compressedPluckCount).toBe(0);
});

test('capacity deferral shortens a ramp to its original release when lead remains', () => {
  const scheduler = new ExcitationScheduler(4, SAMPLE_RATE, 1, 'drop', 0);
  scheduler.schedule(0, {
    bank: 'modal',
    elementIndex: 0,
    kind: 'strike',
    positionX: 0,
    amplitude: 1
  });
  scheduler.schedule(6, RAMP);
  expect(readRamp(scheduler, 2, 4)).toEqual([0, 0, 0, 0, 0, 4, 0, 0]);
  expect(scheduler.deferredExcitations).toBe(1);
  expect(scheduler.compressedPluckCount).toBe(1);
  expect(scheduler.lateExcitations).toBe(0);
});

test('the release transient reaches the bridge at the event frame plus stencil propagation', () => {
  function render(release: number, durationFrames: number, amplitude: number): Float32Array {
    const blockFrames = 4;
    const scheduler = new ExcitationScheduler(blockFrames, SAMPLE_RATE, 1, 'drop', 0);
    const twin = new StiffStringBankTwin({strings: [STRING], blockFrames, sampleRate: SAMPLE_RATE});
    scheduler.schedule(release, {...RAMP, duration: durationFrames / SAMPLE_RATE, amplitude});
    const bridge = new Float32Array(12);
    for (let offset = 0; offset < bridge.length; offset += blockFrames) {
      scheduler.prepareBlock();
      twin.renderBlock(scheduler.records.string, bridge.subarray(offset, offset + blockFrames));
    }
    return bridge;
  }

  // The two ramps have the same slope and start, so subtracting them isolates the release.
  const bridge = render(5, 5, 4);
  const stillLoaded = render(9, 9, 8);
  const firstDifference = bridge.findIndex((force, frame) => force !== stillLoaded[frame]);
  expect(firstDifference).toBe(5 + (STRING.intervals * PLUCK.position - 1));
  expect(stillLoaded[7]).toBeGreaterThan(0);
});

test('implicit defaults and explicit onset+ramp produce identical pressure and displacement bytes', async () => {
  const elements = [BODY, STRING];
  const implicit = new CPUSynthesisEngine({elements, blockFrames: 128});
  const explicit = new CPUSynthesisEngine({
    elements: [BODY, {...STRING, pluckTiming: 'onset', pluckModel: 'ramp'}],
    blockFrames: 128
  });
  const bytes = (values: Float32Array) =>
    new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  try {
    for (const engine of [implicit, explicit]) {
      expect(engine.schedule(STRING.id, 79, PLUCK)).toEqual({status: 'scheduled', frame: 79});
    }
    expect((await implicit.exportState()).schedule.pending[0].duration).toBe(Math.fround(0.005));
    let peak = 0;
    for (let block = 0; block < 4; block++) {
      const [left, right] = await Promise.all([implicit.renderBlock(), explicit.renderBlock()]);
      expect(bytes(left.samples!)).toEqual(bytes(right.samples!));
      for (const sample of left.samples!) peak = Math.max(peak, Math.abs(sample));
      expect(bytes(implicit.getVisualStateBuffers().stringDisplacements!.buffer)).toEqual(
        bytes(explicit.getVisualStateBuffers().stringDisplacements!.buffer)
      );
      implicit.releaseBlock(left);
      explicit.releaseBlock(right);
    }
    expect(peak).toBeGreaterThan(0);
    expect(implicit.getStats().compressedPluckCount).toBe(0);
  } finally {
    implicit.destroy();
    explicit.destroy();
  }
});

test.each([
  0, 2e11
])('static release solves the pinned operator and bridge reaction (E = %s Pa)', youngsModulus => {
  const string = {...STRING, youngsModulus, diameter: 0.003, linearDensity: 3e-5};
  const options = {strings: [string], blockFrames: 1, sampleRate: SAMPLE_RATE};
  const parameters = createStiffStringBankParameters(options, Number);
  const scheduler = new ExcitationScheduler(1, SAMPLE_RATE, 2, 'drop', 0, parameters);
  const twin = new StiffStringBankTwin(options);
  const amplitude = 1.5;
  const positionX = 0.40625;
  scheduler.schedule(1, {
    bank: 'string',
    kind: 'pluck',
    elementIndex: 0,
    positionX,
    amplitude,
    releasedPluck: true
  });
  const bridge = new Float32Array(1);
  scheduler.prepareBlock();
  expect(scheduler.releasedPluckEnd).toBe(0);
  twin.renderBlock(scheduler.records.string, bridge);
  expect(bridge[0]).toBe(0);
  expect(twin.displacement.every(value => value === 0)).toBe(true);
  scheduler.prepareBlock();
  expect(scheduler.releasedPluckEnd).toBe(parameters.stateStride);
  twin.renderBlock(scheduler.records.string, bridge, scheduler.releasedPluckShapes);

  // The previous plane after one free step holds the injected initial displacement.
  const {stateStride} = parameters;
  const initial = twin.displacement.subarray(stateStride, 2 * stateStride);
  const intervals = string.intervals;
  const spacing = string.length / intervals;
  const tensionScale = string.tension / spacing;
  const bendingScale = (youngsModulus * Math.PI * string.diameter ** 4) / (64 * spacing ** 3);
  const curvature = new Float64Array(stateStride);
  expect(initial[0]).toBe(0);
  expect(initial[intervals]).toBe(0);
  for (let point = 1; point < intervals; point++) {
    curvature[point] = initial[point - 1] - 2 * initial[point] + initial[point + 1];
  }
  let residual = 0;
  for (let point = 1; point < intervals; point++) {
    const bending = curvature[point - 1] - 2 * curvature[point] + curvature[point + 1];
    const expected = amplitude * Math.max(0, 1 - Math.abs(point - positionX * intervals));
    residual = Math.max(
      residual,
      Math.abs(-tensionScale * curvature[point] + bendingScale * bending - expected)
    );
  }
  expect(residual).toBeLessThan(5e-7);
  expect(bridge[0]).toBeCloseTo(tensionScale * initial[1] - bendingScale * curvature[1], 6);
  const expectedTrianglePeak =
    (amplitude * 3 * (intervals - positionX * intervals)) / (intervals * tensionScale);
  if (youngsModulus === 0) expect(initial[3]).toBeCloseTo(expectedTrianglePeak, 9);
  else expect(1 - initial[3] / expectedTrianglePeak).toBeGreaterThan(0.1);
  const forceStep = parameters.models[0].forceScale * amplitude * 0.75;
  expect(initial[3] - twin.displacement[3]).toBeCloseTo(forceStep, 9);
  expect(scheduler.compressedPluckCount).toBe(0);
  console.log({
    youngsModulus,
    residual,
    bridgeForce: bridge[0],
    trianglePeakReduction: 1 - initial[3] / expectedTrianglePeak
  });
});

test('a CPU engine transfers pending static shapes and adds releases to a moving string', async () => {
  const elements = [BODY, {...STRING, pluckTiming: 'release', pluckModel: 'released'}] as const;
  const options = {elements, blockFrames: 1, sampleRate: SAMPLE_RATE};
  const engine = new CPUSynthesisEngine(options);
  const transferred = new CPUSynthesisEngine(options);
  const firstOnly = new CPUSynthesisEngine(options);
  const secondOnly = new CPUSynthesisEngine(options);
  const second = {...PLUCK, force: -1.5, position: 0.71, duration: 0.08};
  const engines = [engine, transferred, firstOnly, secondOnly];
  try {
    for (const target of [engine, firstOnly]) target.schedule(STRING.id, 0, PLUCK);
    for (const target of [engine, secondOnly]) target.schedule(STRING.id, 2, second);
    for (const target of [engine, firstOnly, secondOnly])
      target.releaseBlock(await target.renderBlock());
    transferred.importState(await engine.exportState());
    for (let frame = 1; frame < 5; frame++) {
      for (const target of engines) target.releaseBlock(await target.renderBlock());
      const [actual, replay, first, second] = engines.map(
        target => target.getVisualStateBuffers().stringDisplacements!.buffer
      );
      expect(actual).toEqual(replay);
      for (let point = 0; point < actual.length; point++) {
        expect(actual[point]).toBeCloseTo(first[point] + second[point], 8);
      }
    }
    expect(engine.getStats().compressedPluckCount).toBe(0);
  } finally {
    for (const target of engines) target.destroy();
  }
});

test('the GPU graph binds static displacement scratch only for scenes with static releases', async () => {
  const device = createNullWebGPUDevice();
  const shapeBindings: boolean[] = [];
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: ({id = '', shaderLayout}: ComputePipelineProps) => {
      if (id === 'gpu-stiff-string-bank') {
        expect(shaderLayout).toBeDefined();
        shapeBindings.push(
          shaderLayout!.bindings.some(binding => binding.name === 'releasedPluckShapes')
        );
      }
      return {id, hash: '', destroy() {}};
    }
  });
  try {
    for (const pluckModel of ['ramp', 'released'] as const) {
      const engine = new GPUSynthesisEngine({
        device,
        elements: [BODY, {...STRING, pluckModel}],
        readback: false
      });
      try {
        await engine.ready;
      } finally {
        engine.destroy();
      }
    }
    expect(shapeBindings).toEqual([false, true]);
  } finally {
    device.destroy();
  }
});
