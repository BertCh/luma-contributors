// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {MODAL_CONTACT_STATE} from '../../src/gpu-synthesis/modal-bank-parameters';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import type {
  SynthesisBlock,
  SynthesisElement,
  SynthesisModalElement,
  SynthesisScheduledExcitation
} from '../../src/gpu-synthesis/synthesis-engine-types';
import {MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

const BLOCK_FRAMES = 512;

function createModal(id: string, frequency: number): SynthesisModalElement {
  return {
    id,
    kind: 'modal',
    mallet: MALLETS.yarn,
    outputGain: 0.7,
    model: {
      modeCount: 12,
      vertexCount: 2,
      vertexPositions: Float32Array.of(0, 0, 0, 0.28, 0, 0),
      frequencies: Float64Array.from({length: 12}, (_, modeIndex) => frequency + modeIndex * 119),
      dampingRatios: Float64Array.from({length: 12}, () => 0.008),
      modeShapes: Float32Array.from({length: 24}, (_, index) => 0.25 * Math.cos(index * 0.9)),
      radiationWeights: Float64Array.from({length: 12}, (_, index) => 1 / (index + 1))
    }
  };
}

function accumulateError(
  actual: SynthesisBlock,
  expected: SynthesisBlock,
  peaks: Float64Array,
  errors: Float64Array
): void {
  expect(actual.startFrame).toBe(expected.startFrame);
  expect(actual.samples).toBeDefined();
  expect(expected.samples).toBeDefined();
  for (let emitterIndex = 0; emitterIndex < peaks.length; emitterIndex++) {
    const offset = emitterIndex * expected.blockFrames;
    for (let frameIndex = 0; frameIndex < expected.blockFrames; frameIndex++) {
      const reference = expected.samples![offset + frameIndex];
      peaks[emitterIndex] = Math.max(peaks[emitterIndex], Math.abs(reference));
      errors[emitterIndex] = Math.max(
        errors[emitterIndex],
        Math.abs(actual.samples![offset + frameIndex] - reference)
      );
    }
  }
}

function getRelativeErrors(peaks: Float64Array, errors: Float64Array): number[] {
  expect(peaks.every(peak => peak > 0)).toBe(true);
  return Array.from(errors, (error, index) => error / peaks[index]);
}

test.each([
  {priorBlock: false},
  {priorBlock: true}
])('GPU warm-up preserves state (prior block: $priorBlock)', {
  timeout: 120000
}, async ({priorBlock}) => {
  const device = await getWebGPUTestDevice('core-max');
  requireTestDevice(device);
  const elements: SynthesisElement[] = [
    createModal('bar', 350),
    createModal('body', 225),
    {
      id: 'low',
      kind: 'string',
      bodyId: 'body',
      ...createStringPhysicalProperties({
        frequency: 110,
        length: 0.65,
        diameter: 0.0005,
        material: 'steel'
      })
    },
    {
      id: 'head',
      kind: 'membrane',
      length: 0.22,
      tensionPerLength: 3500,
      arealDensity: 0.35,
      sigmaZero: 4,
      sigmaOne: 2e-4
    }
  ];
  const startFrame = 73;
  const blockFrames = 64;
  const props = {
    device,
    elements,
    startFrame,
    blockFrames,
    interactionTimeline: true,
    outputChannels: {bar: 0, body: 1, head: 1}
  };
  const warmed = new GPUSynthesisEngine(props);
  const reference = new GPUSynthesisEngine(props);
  const strike = {kind: 'strike', velocity: 0.35, position: 0, time: 0} as const;
  const pluck = {kind: 'pluck', force: 2, duration: 0.011, position: 0.29, time: 0} as const;
  const membraneStrike = {
    kind: 'strike',
    force: 4,
    duration: 0.011,
    position: [0.34, 0.59, 0],
    time: 0
  } as const;

  try {
    await Promise.all([warmed.ready, reference.ready]);
    expect(Number.isFinite(warmed.getStats().pipelineCreateMs)).toBe(true);
    expect(warmed.getStats().firstBlockMs).toBeUndefined();
    if (priorBlock) {
      for (const engine of [warmed, reference]) {
        expect(engine.schedule('bar', startFrame, strike).status).toBe('scheduled');
        expect(engine.schedule('low', startFrame, pluck).status).toBe('scheduled');
        expect(engine.schedule('head', startFrame, membraneStrike).status).toBe('scheduled');
      }
      const pending = warmed.renderBlock();
      await expect(warmed.warmUp()).rejects.toThrow('outstanding blocks');
      warmed.releaseBlock(await pending);
      reference.releaseBlock(await reference.renderBlock());
    }
    const frame = warmed.renderFrame;
    for (const engine of [warmed, reference]) {
      expect(engine.schedule('bar', frame + 3, strike).status).toBe('scheduled');
    }
    const visualFrame = warmed.getVisualStateFrame();
    const timeline = structuredClone(warmed.getInteractionTimeline());
    const liveOutput = await warmed.getOutputBuffer().readAsync();
    const state = await warmed.exportState();
    const stats = warmed.getStats();
    if (priorBlock) expect(liveOutput.some(value => value !== 0)).toBe(true);

    const warmUp = warmed.warmUp();
    expect(warmed.warmUp()).toBe(warmUp);
    await expect(warmed.renderBlock()).rejects.toThrow('warmUp to settle');
    await warmUp;
    expect(warmed.warmUp()).toBe(warmUp);
    expect(warmed.renderFrame).toBe(frame);
    expect(warmed.getVisualStateFrame()).toBe(visualFrame);
    expect(warmed.getInteractionTimeline()).toEqual(timeline);
    expect(await warmed.getOutputBuffer().readAsync()).toEqual(liveOutput);
    expect(await warmed.exportState()).toEqual(state);
    const {pipelineCreateMs, firstBlockMs} = warmed.getStats();
    expect(Number.isFinite(pipelineCreateMs)).toBe(true);
    expect(pipelineCreateMs).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(firstBlockMs)).toBe(true);
    expect(firstBlockMs).toBeGreaterThanOrEqual(0);
    console.log(`GPU warm-up: pipelineCreateMs ${pipelineCreateMs}, firstBlockMs ${firstBlockMs}`);
    expect(warmed.getStats()).toEqual({...stats, firstBlockMs});

    for (const engine of [warmed, reference]) {
      expect(engine.schedule('low', frame + blockFrames + 9, pluck).status).toBe('scheduled');
      expect(engine.schedule('head', frame + blockFrames + 12, membraneStrike).status).toBe(
        'scheduled'
      );
    }
    for (let blockIndex = 0; blockIndex < 4; blockIndex++) {
      const actual = await warmed.renderBlock();
      const expected = await reference.renderBlock();
      expect(actual.startFrame).toBe(expected.startFrame);
      expect(new Uint32Array(actual.samples!.buffer)).toEqual(
        new Uint32Array(expected.samples!.buffer)
      );
      expect(warmed.getInteractionTimeline()).toEqual(reference.getInteractionTimeline());
      expect(warmed.getVisualStateFrame()).toBe(reference.getVisualStateFrame());
      warmed.releaseBlock(actual);
      reference.releaseBlock(expected);
    }
    expect(warmed.getStats().firstBlockMs).toBe(firstBlockMs);
    expect(reference.getStats().firstBlockMs).toBeGreaterThanOrEqual(0);
  } finally {
    warmed.destroy();
    reference.destroy();
  }
});

test('mixed GPU synthesis agrees with CPU through three in-flight blocks and a state handoff', {
  timeout: 120000
}, async () => {
  const device = await getWebGPUTestDevice('core-max');
  requireTestDevice(device);
  const elements: SynthesisElement[] = [
    createModal('bar', 350),
    createModal('body', 225),
    {
      id: 'head',
      kind: 'membrane',
      length: 0.22,
      tensionPerLength: 3500,
      arealDensity: 0.35,
      sigmaZero: 4
    }
  ];
  for (const [id, frequency] of [
    ['low', 110],
    ['high', 220]
  ] as const) {
    elements.push({
      id,
      kind: 'string',
      bodyId: 'body',
      ...createStringPhysicalProperties({
        frequency,
        length: 0.65,
        diameter: 0.0005,
        material: 'steel'
      }),
      hammer: {mass: 0.008, stiffness: 5e7, exponent: 2.5}
    });
  }
  const props = {
    elements,
    membraneGridSize: 64,
    maximumBlocksInFlight: 3,
    gpuBudgetMilliseconds: 0
  };
  const gpu = new GPUSynthesisEngine({...props, device});
  const cpu = new CPUSynthesisEngine(props);
  const fallback = new CPUSynthesisEngine(props);
  const blocksBeforeTransfer = 42;
  const handoffFrame = blocksBeforeTransfer * BLOCK_FRAMES;
  const events: SynthesisScheduledExcitation[] = [];
  for (const frame of [109, 511, 3178, 9810, 18729, handoffFrame - 21]) {
    events.push(
      {elementId: 'bar', frame, event: {kind: 'strike', velocity: 0.23, position: 0.4, time: 0}},
      {
        elementId: 'low',
        frame: frame + 9,
        event: {kind: 'pluck', force: 2, duration: 0.013, position: 0.29, time: 0}
      },
      {
        elementId: 'high',
        frame: frame + 11,
        event: {kind: 'hammer', velocity: 0.2, position: 0.65, time: 0}
      },
      {
        elementId: 'head',
        frame: frame + 14,
        event: {kind: 'strike', force: 4, duration: 0.011, position: [0.34, 0.59, 0], time: 0}
      }
    );
  }
  events.push({
    elementId: 'bar',
    frame: handoffFrame + 808,
    event: {kind: 'hammer', velocity: 0.5, position: 0.9, time: 0}
  });

  try {
    expect(gpu.emitterIds).toEqual(['bar', 'body', 'head']);
    expect(cpu.scheduleExcitations(events).every(result => result.status === 'scheduled')).toBe(
      true
    );
    expect(gpu.scheduleExcitations(events).every(result => result.status === 'scheduled')).toBe(
      true
    );
    const peaks = new Float64Array(3);
    const errors = new Float64Array(3);
    const completionOrder: number[] = [];
    for (let batch = 0; batch < blocksBeforeTransfer; batch += 3) {
      const pendingGPU = Array.from({length: 3}, () =>
        gpu.renderBlock().then(block => {
          completionOrder.push(block.startFrame);
          return block;
        })
      );
      if (batch === 0) await expect(gpu.renderBlock()).rejects.toThrow('slots are busy');
      const cpuBlocks = await Promise.all(Array.from({length: 3}, () => cpu.renderBlock()));
      const gpuBlocks = await Promise.all(pendingGPU);
      for (const [index, block] of gpuBlocks.entries()) {
        expect(block.gpuMilliseconds).toBeGreaterThanOrEqual(0);
        accumulateError(block, cpuBlocks[index], peaks, errors);
        gpu.releaseBlock(block);
        cpu.releaseBlock(cpuBlocks[index]);
      }
    }

    expect(completionOrder).toEqual(
      Array.from({length: blocksBeforeTransfer}, (_, index) => index * BLOCK_FRAMES)
    );
    const relative = getRelativeErrors(peaks, errors);
    console.log('GPU synthesis peak-normalized errors by emitter', relative);
    expect(Math.max(...relative)).toBeLessThanOrEqual(1e-4);
    const stats = gpu.getStats();
    expect(stats).toMatchObject({
      backend: 'gpu',
      blocksRendered: blocksBeforeTransfer,
      lateExcitations: 0,
      droppedExcitations: 0
    });
    expect(stats.gpuMilliseconds.p95).toBeGreaterThan(0);
    expect(stats.wallMilliseconds.p99).toBeGreaterThan(0);
    expect(stats.overBudgetBlocks).toBeGreaterThanOrEqual(3);
    expect(stats.budgetState).toBe('over');
    expect(gpu.getVisualStateBuffers().stringDisplacements?.buffer).toBeInstanceOf(Buffer);

    const snapshot = await gpu.exportState();
    expect(snapshot.renderFrame).toBe(handoffFrame);
    expect(snapshot.schedule.active).toHaveLength(2);
    expect(snapshot.schedule.pending).toHaveLength(1);
    const {buffer: modalState, layout: modalLayout} = snapshot.visualState.modalStates!;
    expect(
      [...modalState.subarray(modalLayout.elements[0].contactOffset)].some(
        (value, index) =>
          index % MODAL_CONTACT_STATE.length === MODAL_CONTACT_STATE.active && value === 1
      )
    ).toBe(true);
    fallback.importState(snapshot);
    peaks.fill(0);
    errors.fill(0);
    for (let index = 0; index < 6; index++) {
      const actual = await gpu.renderBlock();
      const expected = await fallback.renderBlock();
      accumulateError(actual, expected, peaks, errors);
      gpu.releaseBlock(actual);
      fallback.releaseBlock(expected);
    }
    const handoffErrors = getRelativeErrors(peaks, errors);
    console.log('GPU-to-CPU handoff peak-normalized errors by emitter', handoffErrors);
    expect(Math.max(...handoffErrors)).toBeLessThanOrEqual(1e-4);

    gpu.importState(snapshot);
    fallback.importState(snapshot);
    const [, restored] = await Promise.all([cpu.exportState(), gpu.exportState()]);
    expect(restored.visualState.modalStates?.buffer).toEqual(modalState);
    gpu.resetTo(-256);
    const silence = await gpu.renderBlock();
    expect(silence.startFrame).toBe(-256);
    expect(silence.samples?.every(sample => sample === 0)).toBe(true);
    expect((await gpu.exportState()).schedule.pending).toHaveLength(0);
    gpu.releaseBlock(silence);
  } finally {
    gpu.destroy();
    cpu.destroy();
    fallback.destroy();
  }
});

test('GPU-only output can be consumed on the queue before the next render overwrites it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const gpu = new GPUSynthesisEngine({
    device,
    elements: [createModal('bar', 321)],
    readback: false
  });
  const output = gpu.getOutputBuffer();
  const staging = device.createBuffer({
    byteLength: output.byteLength,
    usage: Buffer.MAP_READ | Buffer.COPY_DST
  });
  try {
    gpu.schedule('bar', 0, {kind: 'strike', velocity: 1, position: 0, time: 0});
    const first = gpu.renderBlock();
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer({
      sourceBuffer: output,
      destinationBuffer: staging,
      size: output.byteLength
    });
    device.submit(encoder.finish());
    const second = gpu.renderBlock();
    const [captured, firstBlock, secondBlock] = await Promise.all([
      staging.readAsync(),
      first,
      second
    ]);
    const samples = new Float32Array(captured.buffer, captured.byteOffset, captured.byteLength / 4);
    // A modal strike sounds on its own frame, as in ModalResonatorBank clips.
    expect(samples[0]).not.toBe(0);
    expect(samples[1]).not.toBe(0);
    expect(firstBlock.samples).toBeUndefined();
    expect(gpu.getStats().pipelineCreateMs).toBeGreaterThanOrEqual(0);
    expect(gpu.getStats().firstBlockMs).toBeGreaterThanOrEqual(0);
    gpu.releaseBlock(firstBlock);
    gpu.releaseBlock(secondBlock);
  } finally {
    gpu.destroy();
    staging.destroy();
  }
});

test('GPU channel sums and shared targets agree with CPU across three in-flight blocks', {
  timeout: 120000
}, async () => {
  const device = await getWebGPUTestDevice('core-max');
  requireTestDevice(device);
  const elements: SynthesisElement[] = [
    createModal('first', 350),
    createModal('second', 500),
    {
      id: 'head',
      kind: 'membrane',
      length: 0.22,
      tensionPerLength: 3500,
      arealDensity: 0.35,
      sigmaZero: 4
    },
    {...createModal('external', 800), backend: 'external'}
  ];
  const startFrame = -7;
  const props = {
    elements,
    outputChannels: {head: 1, second: 0, first: 0, external: 2},
    interactionTimeline: true,
    startFrame,
    maximumBlocksInFlight: 3
  };
  const gpu = new GPUSynthesisEngine({...props, device, readback: false});
  const cpu = new CPUSynthesisEngine(props);
  const targets = Array.from({length: 3}, () => {
    // Shared WebAssembly memory supplies a local SharedArrayBuffer without requiring COOP/COEP.
    const {buffer} = new WebAssembly.Memory({initial: 1, maximum: 1, shared: true});
    return new Float32Array(buffer, 4, gpu.channelCount * BLOCK_FRAMES + 1).fill(-3);
  });
  const events: SynthesisScheduledExcitation[] = [
    {
      elementId: 'first',
      frame: startFrame + 507,
      event: {kind: 'strike', position: 0, velocity: 0.35, time: 0}
    },
    {
      elementId: 'second',
      frame: startFrame + 701,
      event: {kind: 'strike', position: 0.9, velocity: 0.46, time: 0}
    },
    {
      elementId: 'head',
      frame: startFrame + 511,
      event: {kind: 'strike', position: [0.45, 0.55, 0], force: 4, time: 0}
    },
    {
      elementId: 'first',
      frame: startFrame + 3157,
      event: {kind: 'strike', position: 0.8, velocity: 0.4, time: 0}
    }
  ];
  const peaks = new Float64Array(2);
  const errors = new Float64Array(2);
  const completed: number[] = [];

  try {
    expect(gpu.channelCount).toBe(3);
    expect(gpu.getOutputBuffer().byteLength).toBe(3 * BLOCK_FRAMES * 4);
    expect(gpu.externalElementIds).toEqual(['external']);
    expect(gpu.getVisualStateFrame()).toBe(startFrame);
    gpu.scheduleExcitations(events);
    cpu.scheduleExcitations(events);

    for (let batch = 0; batch < 24; batch += 3) {
      const pending = targets.map((target, index) =>
        gpu.renderBlockInto(target).then(block => {
          const timeline = gpu.getInteractionTimeline();
          expect(timeline.startFrame).toBe(startFrame + (batch + index) * BLOCK_FRAMES);
          expect(timeline.endFrame).toBe(block.startFrame + BLOCK_FRAMES);
          if (batch === 0 && index === 0) {
            expect(timeline.elements[0].events[0]).toMatchObject({
              frame: events[0].frame,
              phase: 'start',
              exciterKind: 'mallet'
            });
            expect(timeline.elements[0].state.layout.displacementCount).toBe(12);
          }
          completed.push(block.startFrame);
          return block;
        })
      );
      expect(gpu.getVisualStateFrame()).toBe(startFrame + (batch + 3) * BLOCK_FRAMES);
      if (batch === 0) {
        expect(gpu.getInteractionTimeline().startFrame).toBeUndefined();
        await expect(gpu.renderBlockInto(targets[0])).rejects.toThrow('slots are busy');
      }
      const blocks = await Promise.all(pending);
      for (const [index, actual] of blocks.entries()) {
        const expected = await cpu.renderBlock();
        expect(actual.samples?.buffer).toBe(targets[index].buffer);
        expect(actual.samples?.byteOffset).toBe(targets[index].byteOffset);
        expect(actual.samples?.length).toBe(3 * BLOCK_FRAMES);
        expect(targets[index].at(-1)).toBe(-3);
        expect(actual.samples!.subarray(2 * BLOCK_FRAMES).every(value => value === 0)).toBe(true);
        accumulateError(actual, expected, peaks, errors);
        cpu.releaseBlock(expected);
      }
    }
    expect(completed).toEqual(
      Array.from({length: 24}, (_, index) => startFrame + index * BLOCK_FRAMES)
    );
    const relative = getRelativeErrors(peaks, errors);
    console.log('GPU mapped synthesis peak-normalized errors by channel', relative);
    expect(Math.max(...relative)).toBeLessThanOrEqual(1e-4);
    gpu.resetTo(100);
    expect(gpu.getVisualStateFrame()).toBe(100);
    expect(gpu.getInteractionTimeline().startFrame).toBeUndefined();
  } finally {
    gpu.destroy();
    cpu.destroy();
  }
});
