// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {cpuUsage} from 'node:process';
import type {ComputePipelineProps} from '@luma.gl/core';
import {expect, test} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {createNullWebGPUDevice} from '../../../analysis/test/utils/gpu-contributor-test-utils';
import {GPUSynthesisEngine} from '../../src/gpu-synthesis/gpu-synthesis-engine';
import {
  clearExcitationRecords,
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {MembraneBankTwin} from '../../src/gpu-synthesis/membrane-bank-cpu';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {MODAL_CONTACT_STATE} from '../../src/gpu-synthesis/modal-bank-parameters';
import {StiffStringBankTwin} from '../../src/gpu-synthesis/string-bank-cpu';
import {CPUSynthesisEngine} from '../../src/gpu-synthesis/synthesis-engine-cpu';
import type {
  SynthesisElement,
  SynthesisMembraneElement,
  SynthesisModalElement,
  SynthesisScheduledExcitation,
  SynthesisStringElement
} from '../../src/gpu-synthesis/synthesis-engine-types';
import {MATERIALS} from '../../src/modal-analysis/materials';
import {computeHertzianContact, MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {INTERACTION_FIELD} from '../../src/physical-synthesis/interaction-state';
import {
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  createStringPhysicalProperties
} from '../../src/physical-synthesis/string-physics';
import {
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from '../../src/signal-processing/fourier-transform';

const SAMPLE_RATE = 48000;
const BLOCK_FRAMES = 512;
const MEMBRANE = {
  id: 'head',
  kind: 'membrane',
  length: 0.22,
  tensionPerLength: 3500,
  arealDensity: 0.35,
  sigmaZero: 3,
  boundary: 'circle'
} as const satisfies SynthesisMembraneElement;

function createModal(id: string, frequency: number, dampingRatio = 0.006): SynthesisModalElement {
  return {
    id,
    kind: 'modal',
    outputGain: 0.8,
    mallet: MALLETS.yarn,
    model: {
      modeCount: 1,
      vertexCount: 1,
      vertexPositions: Float32Array.of(0, 0, 0),
      modeShapes: Float32Array.of(1),
      frequencies: Float64Array.of(frequency),
      dampingRatios: Float64Array.of(dampingRatio),
      radiationWeights: Float64Array.of(0.7)
    }
  };
}

function createString(id: string, frequency: number): SynthesisStringElement & {diameter: number} {
  return {
    id,
    bodyId: 'body',
    kind: 'string',
    ...createStringPhysicalProperties({
      frequency,
      length: 0.65,
      diameter: 0.0005,
      material: 'steel'
    })
  };
}

const BAR = createModal('bar', 438);
const BODY = createModal('body', 269);
const STRINGS = [createString('low', 220), createString('high', 330)];
const MIXED: readonly SynthesisElement[] = [MEMBRANE, BAR, STRINGS[0], BODY, STRINGS[1]];

test('compiles the mixed GPU graph at core limits with contiguous emitter storage', async () => {
  const device = createNullWebGPUDevice();
  const kernelIds: string[] = [];
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: ({id = '', shader}: ComputePipelineProps) => {
      if (id === 'route-bridge-forces' || id === 'sum-synthesis-channels') {
        new WgslReflect(shader.source);
      }
      kernelIds.push(id);
      return {id, hash: '', destroy() {}};
    }
  });
  try {
    const engine = new GPUSynthesisEngine({device, elements: MIXED, readback: false});
    try {
      await engine.ready;
      expect(kernelIds.slice(0, 3)).toEqual([
        'gpu-stiff-string-bank',
        'route-bridge-forces',
        'gpu-modal-bank-advance'
      ]);
      expect(engine.emitterIds).toEqual(['bar', 'body', 'head']);
      expect(engine.getOutputBuffer().byteLength).toBe(
        3 * BLOCK_FRAMES * Float32Array.BYTES_PER_ELEMENT
      );
      expect(engine.getVisualStateBuffers().stringDisplacements?.layout.elementCount).toBe(2);
      expect(engine.getVisualStateBuffers().membraneDisplacements?.layout.gridSize).toBe(64);
    } finally {
      engine.destroy();
    }
    const mapped = new GPUSynthesisEngine({
      device,
      elements: MIXED,
      outputChannels: {head: 1, bar: 0, body: 0},
      readback: false
    });
    try {
      await mapped.ready;
      expect(kernelIds.at(-1)).toBe('sum-synthesis-channels');
      expect(mapped.getOutputBuffer().byteLength).toBe(2 * BLOCK_FRAMES * 4);
    } finally {
      mapped.destroy();
    }
    const external = new GPUSynthesisEngine({
      device,
      elements: [{...BAR, backend: 'external'}],
      readback: false
    });
    expect(external.channelCount).toBe(0);
    await external.ready;
    external.destroy();
  } finally {
    device.destroy();
  }
});

test('CPU warm-up preserves the score and render state and times the first real block', async () => {
  const startFrame = 41;
  const props = {
    elements: MIXED,
    blockFrames: 16,
    membraneGridSize: 8,
    startFrame,
    interactionTimeline: true
  };
  const warmed = new CPUSynthesisEngine(props);
  const reference = new CPUSynthesisEngine(props);
  const strike = {kind: 'strike', velocity: 0.55, position: 0, time: 0} as const;
  try {
    await warmed.ready;
    for (const engine of [warmed, reference]) {
      expect(engine.schedule('bar', startFrame + 3, strike).status).toBe('scheduled');
    }
    const state = await warmed.exportState();
    const timeline = structuredClone(warmed.getInteractionTimeline());
    const stats = warmed.getStats();
    expect(stats.pipelineCreateMs).toBe(0);
    expect(stats.firstBlockMs).toBeUndefined();

    const warmUp = warmed.warmUp();
    expect(warmed.warmUp()).toBe(warmUp);
    await warmUp;
    expect(warmed.renderFrame).toBe(startFrame);
    expect(warmed.getVisualStateFrame()).toBe(startFrame);
    expect(warmed.getInteractionTimeline()).toEqual(timeline);
    expect(await warmed.exportState()).toEqual(state);
    expect(warmed.getStats()).toEqual(stats);

    for (const engine of [warmed, reference]) {
      expect(
        engine.schedule('head', startFrame + 23, {
          kind: 'strike',
          position: [0.5, 0.5, 0],
          force: 4,
          duration: 24 / SAMPLE_RATE,
          time: 0
        }).status
      ).toBe('scheduled');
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
      if (blockIndex === 0) {
        expect(actual.samples!.some(sample => sample !== 0)).toBe(true);
        expect(warmed.getStats().firstBlockMs).toBeGreaterThanOrEqual(0);
        expect(reference.getStats().firstBlockMs).toBeGreaterThanOrEqual(0);
      }
      warmed.releaseBlock(actual);
      reference.releaseBlock(expected);
    }
  } finally {
    warmed.destroy();
    reference.destroy();
  }
});

test('channel maps sum two bars bit-exactly and leave sparse channels silent', async () => {
  const secondBar = createModal('second-bar', 659);
  const elements = [BAR, secondBar];
  const direct = new CPUSynthesisEngine({elements, blockFrames: 64});
  const mapped = new CPUSynthesisEngine({
    elements,
    blockFrames: 64,
    outputChannels: {'second-bar': 1, bar: 1},
    channelCount: 3
  });
  const strike = {kind: 'strike', position: 0, velocity: 0.55, time: 0} as const;
  for (const engine of [direct, mapped]) {
    engine.schedule('bar', 7, strike);
    engine.schedule('second-bar', 18, strike);
  }
  for (let index = 0; index < 3; index++) {
    const expected = await direct.renderBlock();
    const actual = await mapped.renderBlock();
    const expectedSum = expected
      .samples!.subarray(0, 64)
      .map((sample, frame) => Math.fround(sample + expected.samples![64 + frame]));
    expect(expectedSum.some(sample => sample !== 0)).toBe(true);
    expect(expected.channelCount).toBe(2);
    expect(actual).toMatchObject({channelCount: 3, emitterCount: 2});
    expect(
      actual
        .samples!.subarray(64, 128)
        .every((sample, frame) => Object.is(sample, expectedSum[frame]))
    ).toBe(true);
    expect(actual.samples!.subarray(0, 64)).toEqual(new Float32Array(64));
    expect(actual.samples!.subarray(128)).toEqual(new Float32Array(64));
    direct.releaseBlock(expected);
    mapped.releaseBlock(actual);
  }
  expect(mapped.getVisualStateBuffers()).toEqual(direct.getVisualStateBuffers());
  direct.destroy();
  mapped.destroy();

  expect(() => new CPUSynthesisEngine({elements, outputChannels: {bar: 0}})).toThrow(
    /outputChannels is missing emitter "second-bar"/
  );
  expect(() => new CPUSynthesisEngine({elements: MIXED, outputChannels: {low: 0}})).toThrow(
    /cannot map string "low".*bodyId/
  );
  expect(
    () =>
      new CPUSynthesisEngine({elements, outputChannels: {bar: 0, 'second-bar': 2}, channelCount: 2})
  ).toThrow(/channelCount/);
});

test('external elements keep their IDs and channels while leaving simulation to the caller', async () => {
  const externalBody = {...BODY, backend: 'external'} as const;
  const externalHead = {...MEMBRANE, backend: 'external'} as const;
  const externalString = {...STRINGS[1], bodyId: BAR.id, backend: 'external'} as const;
  const elements = [STRINGS[0], externalBody, BAR, externalHead, externalString];
  const engine = new CPUSynthesisEngine({elements, outputChannels: {bar: 0, body: 1, head: 2}});
  const strike = {kind: 'strike', position: 0, velocity: 0.55, time: 0} as const;
  expect(engine.emitterIds).toEqual(['bar']);
  expect(engine.externalElementIds).toEqual(['low', 'body', 'head', 'high']);
  for (const id of engine.externalElementIds) {
    expect(engine.schedule(id, 0, strike)).toEqual({
      status: 'rejected',
      reason: 'external-element'
    });
  }
  expect(engine.schedule('bar', 0, strike)).toEqual({status: 'scheduled', frame: 0});
  const block = await engine.renderBlock();
  expect(block).toMatchObject({emitterCount: 1, channelCount: 3});
  expect(block.samples!.subarray(0, BLOCK_FRAMES).some(sample => sample !== 0)).toBe(true);
  expect(block.samples!.subarray(BLOCK_FRAMES)).toEqual(new Float32Array(2 * BLOCK_FRAMES));
  expect(engine.getVisualStateBuffers().modalStates?.elementIds).toEqual(['bar']);
  engine.releaseBlock(block);
  engine.destroy();

  expect(
    () => new CPUSynthesisEngine({elements: [externalBody, {...STRINGS[0], backend: 'gpu'}]})
  ).toThrow(/gpu string "low" cannot drive an external body/);
  const allExternal = new CPUSynthesisEngine({elements: [externalBody], outputChannels: {body: 0}});
  const silent = await allExternal.renderBlock();
  expect(silent).toMatchObject({emitterCount: 0, channelCount: 1});
  expect(silent.samples).toEqual(new Float32Array(BLOCK_FRAMES));
  allExternal.releaseBlock(silent);
  allExternal.destroy();
});

test.each([true, false])('caller-owned CPU blocks work with readback=%s', async readback => {
  const props = {elements: [BAR, BODY], outputChannels: {bar: 0, body: 0}, blockFrames: 32};
  const direct = new CPUSynthesisEngine(props);
  const into = new CPUSynthesisEngine({...props, readback, maximumBlocksInFlight: 1});
  const strike = {kind: 'strike', position: 0, velocity: 0.5, time: 0} as const;
  direct.schedule('bar', 2, strike);
  into.schedule('bar', 2, strike);
  await expect(into.renderBlockInto(new Float32Array(31))).rejects.toThrow('at least 32 floats');
  expect(into.renderFrame).toBe(0);
  const storage = new SharedArrayBuffer(36 * Float32Array.BYTES_PER_ELEMENT);
  const target = new Float32Array(storage, 4, 34).fill(-2);
  for (let index = 0; index < 4; index++) {
    const pending = into.renderBlockInto(target);
    await expect(into.renderBlockInto(new Float32Array(32))).rejects.toThrow('slots are busy');
    const expected = await direct.renderBlock();
    const actual = await pending;
    expect(actual.samples).toEqual(expected.samples);
    expect(actual.startFrame).toBe(expected.startFrame);
    expect(actual.samples?.buffer).toBe(storage);
    expect(actual.samples?.byteOffset).toBe(target.byteOffset);
    expect(target.subarray(32)).toEqual(Float32Array.of(-2, -2));
    expect(() => into.releaseBlock(actual)).toThrow('leased block');
    direct.releaseBlock(expected);
  }
  direct.destroy();
  into.destroy();
});

test('timeline publishes scheduled onsets and bank peaks at block completion', async () => {
  const startFrame = 0x7ffffff0;
  const engine = new CPUSynthesisEngine({
    elements: [BAR],
    startFrame,
    blockFrames: 16,
    interactionTimeline: true
  });
  const impactFrame = (startFrame + 3) | 0;
  const strike = {kind: 'strike', position: 0, velocity: 0.55, time: 0} as const;
  engine.schedule('bar', impactFrame, strike);
  expect(engine.getVisualStateFrame()).toBe(startFrame);
  expect(engine.getInteractionTimeline().elements).toEqual([]);
  const completed: number[] = [];
  const reportedPeaks: number[] = [];
  const releases: number[] = [];
  const pending = Array.from({length: 3}, () =>
    engine.renderBlock().then(block => {
      const timeline = engine.getInteractionTimeline();
      const track = timeline.elements[0];
      expect(timeline.startFrame).toBe(block.startFrame);
      expect(timeline.endFrame).toBe((block.startFrame + 16) | 0);
      expect(track.state.layout.displacementCount).toBe(1);
      if (block.startFrame === startFrame) {
        expect(track.events[0]).toMatchObject({
          elementId: 'bar',
          frame: impactFrame,
          exciterKind: 'mallet',
          phase: 'start',
          contactPosition: 0,
          exciterVelocity: -Math.fround(0.55),
          active: true
        });
      }
      for (const event of track.events) {
        if (event.phase === 'peak') {
          reportedPeaks.push(event.normalForce);
          expect(track.state.frames[INTERACTION_FIELD.PEAK_NORMAL_FORCE]).toBe(event.normalForce);
        }
        if (event.phase === 'release') releases.push(event.frame);
      }
      completed.push(block.startFrame);
      engine.releaseBlock(block);
    })
  );
  expect(engine.getInteractionTimeline().startFrame).toBeUndefined();
  expect(engine.getVisualStateFrame()).toBe((startFrame + 48) | 0);
  await Promise.all(pending);
  expect(completed).toEqual([startFrame, (startFrame + 16) | 0, (startFrame + 32) | 0]);
  for (let blockIndex = 0; blockIndex < 32 && releases.length === 0; blockIndex++) {
    const block = await engine.renderBlock();
    for (const event of engine.getInteractionTimeline().elements[0].events) {
      if (event.phase === 'peak') reportedPeaks.push(event.normalForce);
      if (event.phase === 'release') releases.push(event.frame);
    }
    engine.releaseBlock(block);
  }
  const {buffer, layout} = engine.getVisualStateBuffers().modalStates!;
  const track = engine.getInteractionTimeline().elements[0];
  const {contactOffset, stateOffset} = layout.elements[0];
  expect(Math.max(...reportedPeaks)).toBeGreaterThan(0);
  expect(Math.max(...reportedPeaks)).toBe(buffer[contactOffset + MODAL_CONTACT_STATE.peakForce]);
  expect(releases.length).toBe(1);
  expect(track.state.frames[track.state.layout.displacementOffset]).toBe(buffer[stateOffset]);
  expect(track.state.frames[track.state.layout.velocityOffset]).toBe(buffer[stateOffset + 1]);
  engine.resetTo(17);
  expect(engine.getVisualStateFrame()).toBe(17);
  expect(engine.getInteractionTimeline().startFrame).toBeUndefined();
  engine.destroy();
});

test('timeline follows prescribed contact across blocks with string and membrane state', async () => {
  const engine = new CPUSynthesisEngine({
    elements: MIXED,
    blockFrames: 16,
    membraneGridSize: 8,
    readback: false,
    interactionTimeline: true
  });
  engine.schedule('low', 8, {
    kind: 'pluck',
    position: 0.45,
    force: 2,
    duration: 24 / SAMPLE_RATE,
    time: 0
  });
  engine.schedule('head', 9, {
    kind: 'strike',
    position: [0.5, 0.5, 0],
    force: 4,
    duration: 32 / SAMPLE_RATE,
    time: 0
  });
  const block = await engine.renderBlock();
  expect(block.samples).toBeUndefined();
  const first = engine.getInteractionTimeline();
  const string = first.elements.find(element => element.elementId === 'low')!;
  const membrane = first.elements.find(element => element.elementId === 'head')!;
  expect(string.events[0]).toMatchObject({phase: 'start', frame: 8, exciterKind: 'pluck'});
  expect(membrane.events[0]).toMatchObject({
    phase: 'start',
    frame: 9,
    contactPosition: 0.5,
    contactPositionY: 0.5
  });
  expect(string.state.frames[INTERACTION_FIELD.CONTACT_FRACTION]).toBe(0.5);
  expect(membrane.state.frames[INTERACTION_FIELD.ELEMENT_DISPLACEMENT]).not.toBe(0);
  const {layout, frames} = string.state;
  expect(layout.displacementKind).toBe('string-profile');
  expect(layout.bodyModeCount).toBe(1);
  expect(
    frames.subarray(layout.displacementOffset, layout.velocityOffset).some(value => value !== 0)
  ).toBe(true);
  engine.releaseBlock(block);

  const next = await engine.renderBlock();
  expect(string.events.some(event => event.phase === 'start')).toBe(false);
  expect(string.events.at(-1)).toMatchObject({phase: 'snapshot', active: true, frame: 32});
  const peak = membrane.events.find(event => event.phase === 'peak');
  expect(peak?.frame).toBe(25);
  expect(peak?.normalForce).toBeCloseTo(4, 5);
  engine.releaseBlock(next);
  const last = await engine.renderBlock();
  // The packed float32 duration exceeds 24 steps on the bank's float32 clock.
  expect(string.events.at(-1)).toMatchObject({phase: 'release', active: false, frame: 33});
  engine.releaseBlock(last);
  engine.destroy();
});

test('mixed engine output equals direct bank twins and reports CPU render speed', {
  timeout: 20000
}, async () => {
  const excitationCapacity = 8;
  const engine = new CPUSynthesisEngine({elements: MIXED, excitationCapacity});
  const modal = new ModalBankTwin([BAR, {...BODY, driveVertex: 0}], {excitationCapacity});
  const string = new StiffStringBankTwin({strings: STRINGS});
  const membrane = new MembraneBankTwin({membranes: [MEMBRANE], gridSize: 64});
  const modalRecords = createExcitationRecords(excitationCapacity);
  const stringRecords = createExcitationRecords(excitationCapacity);
  const membraneRecords = createExcitationRecords(excitationCapacity);
  const bridge = new Float32Array(2 * BLOCK_FRAMES);
  const drive = new Float32Array(2 * BLOCK_FRAMES);
  const expected = new Float32Array(3 * BLOCK_FRAMES);
  const modalOutput = expected.subarray(0, 2 * BLOCK_FRAMES);
  const membraneOutput = expected.subarray(2 * BLOCK_FRAMES);
  const {peakForce} = computeHertzianContact({
    mallet: MALLETS.yarn,
    impactVelocity: 1,
    surfaceYoungsModulus: MATERIALS.steel.youngsModulus,
    surfacePoissonRatio: MATERIALS.steel.poissonRatio
  });
  const strikeVelocity = 0.58;
  const events: SynthesisScheduledExcitation[] = [
    {
      elementId: 'bar',
      frame: 70,
      event: {kind: 'strike', position: 0.5, force: peakForce * strikeVelocity ** (6 / 5), time: -1}
    },
    {
      elementId: 'low',
      frame: 492,
      event: {kind: 'pluck', position: 0.39, force: 3, duration: 0.02, time: 0}
    },
    {
      elementId: 'high',
      frame: 295,
      event: {kind: 'strike', position: 0.7, force: 2, duration: 0.016, time: 0}
    },
    {
      elementId: 'head',
      frame: 511,
      event: {kind: 'strike', position: [0.4, 0.51, 0], force: 8, duration: 0.014, time: 0}
    }
  ];
  expect(engine.emitterIds).toEqual(['bar', 'body', 'head']);
  expect(engine.scheduleExcitations(events).every(result => result.status === 'scheduled')).toBe(
    true
  );
  expect(engine.schedule('low', 0, {kind: 'bow', position: 0.5, time: 0})).toEqual({
    status: 'rejected',
    reason: 'unsupported-kind'
  });
  expect(engine.schedule('other', 0, events[0].event)).toEqual({
    status: 'rejected',
    reason: 'unknown-element'
  });

  const blockCount = 12;
  let engineMicroseconds = 0;
  for (let blockIndex = 0; blockIndex < blockCount; blockIndex++) {
    const start = blockIndex * BLOCK_FRAMES;
    clearExcitationRecords(modalRecords);
    clearExcitationRecords(stringRecords);
    clearExcitationRecords(membraneRecords);
    if (!blockIndex)
      writeExcitationRecord(modalRecords, 0, {
        kind: 'strike',
        elementIndex: 0,
        frameOffset: 70,
        positionX: 0,
        amplitude: strikeVelocity
      });
    let stringRecordIndex = 0;
    if (start < 295 + 0.016 * SAMPLE_RATE)
      writeExcitationRecord(stringRecords, stringRecordIndex++, {
        kind: 'strike',
        elementIndex: 1,
        frameOffset: 295 - start,
        positionX: 0.7,
        amplitude: 2,
        duration: 0.016
      });
    if (start < 492 + 0.02 * SAMPLE_RATE)
      writeExcitationRecord(stringRecords, stringRecordIndex, {
        kind: 'pluck',
        elementIndex: 0,
        frameOffset: 492 - start,
        positionX: 0.39,
        amplitude: 3,
        duration: 0.02
      });
    if (start < 511 + 0.014 * SAMPLE_RATE)
      writeExcitationRecord(membraneRecords, 0, {
        kind: 'strike',
        elementIndex: 0,
        frameOffset: 511 - start,
        positionX: 0.4,
        positionY: 0.51,
        amplitude: 8,
        duration: 0.014
      });

    string.renderBlock(stringRecords, bridge);
    for (let frameIndex = 0; frameIndex < BLOCK_FRAMES; frameIndex++) {
      drive[BLOCK_FRAMES + frameIndex] = Math.fround(
        bridge[frameIndex] + bridge[BLOCK_FRAMES + frameIndex]
      );
    }
    modal.renderBlock(modalRecords, modalOutput, drive);
    membrane.renderBlock(membraneRecords, membraneOutput);
    const started = cpuUsage();
    const block = await engine.renderBlock();
    const {user, system} = cpuUsage(started);
    engineMicroseconds += user + system;
    expect(block.startFrame).toBe(start);
    expect(block.samples?.every((sample, index) => Object.is(sample, expected[index]))).toBe(true);
    engine.releaseBlock(block);
  }
  const realtimeFactor = (blockCount * BLOCK_FRAMES) / SAMPLE_RATE / (engineMicroseconds / 1e6);
  console.log(`CPU synthesis mixed 64²: ${realtimeFactor.toFixed(3)} audio seconds per CPU second`);
  expect(realtimeFactor).toBeGreaterThan(0);
  const state = engine.getVisualStateBuffers();
  expect(state.modalStates?.buffer).toEqual(modal.state);
  expect(state.stringDisplacements?.buffer).toEqual(string.displacement);
  expect(state.membraneDisplacements?.buffer).toEqual(membrane.displacement);
  expect(engine.getStats()).toMatchObject({
    backend: 'cpu',
    blocksRendered: blockCount,
    budgetState: 'ok'
  });
  engine.destroy();
});

test('ten seconds of mixed synthesis are bit-exact at 512 and 4096 frames', {
  timeout: 20000
}, async () => {
  const frames = 10 * SAMPLE_RATE;
  const events: SynthesisScheduledExcitation[] = [];
  for (const frame of [511, 4095, 173021, 399997, 479500]) {
    events.push(
      {frame, elementId: 'bar', event: {kind: 'strike', position: 0, velocity: 0.35, time: 0}},
      {
        frame: frame + 5,
        elementId: 'low',
        event: {kind: 'pluck', position: 0.42, force: 4, duration: 0.029, time: 0}
      },
      {
        frame: frame + 91,
        elementId: 'high',
        event: {kind: 'strike', position: 0.3, force: 2, duration: 0.002, time: 0}
      },
      {
        frame: frame + 112,
        elementId: 'head',
        event: {kind: 'strike', position: [0.4, 0.55, 0], force: 10, duration: 0.03, time: 0}
      }
    );
  }
  async function render(blockFrames: number) {
    // Use a smaller head for the long continuity check. The direct twin test uses 64².
    const engine = new CPUSynthesisEngine({elements: MIXED, blockFrames, membraneGridSize: 8});
    const channels = engine.emitterIds.map(() => new Float32Array(frames));
    engine.scheduleExcitations(events);
    while (engine.renderFrame < frames) {
      const block = await engine.renderBlock();
      const count = Math.min(block.blockFrames, frames - block.startFrame);
      for (const [index, channel] of channels.entries()) {
        channel.set(
          block.samples!.subarray(index * blockFrames, index * blockFrames + count),
          block.startFrame
        );
      }
      engine.releaseBlock(block);
    }
    engine.destroy();
    return channels;
  }
  const fine = await render(512);
  const coarse = await render(4096);
  for (const [index, channel] of fine.entries()) {
    expect(channel.some(sample => sample !== 0)).toBe(true);
    expect(channel.every((sample, frame) => Object.is(sample, coarse[index][frame]))).toBe(true);
  }
});

test('dynamic modal strike first changes the sample at impact, including a block boundary', async () => {
  async function strike(frame: number) {
    const engine = new CPUSynthesisEngine({elements: [BAR], blockFrames: 16});
    engine.schedule('bar', frame, {kind: 'hammer', position: 0, velocity: 0.5, time: 0});
    const output = new Float32Array(32);
    const blocks = await Promise.all([engine.renderBlock(), engine.renderBlock()]);
    for (const block of blocks) {
      output.set(block.samples!, block.startFrame);
      engine.releaseBlock(block);
    }
    engine.destroy();
    return output;
  }
  const first = await strike(15);
  const shifted = await strike(16);
  expect(first.findIndex(sample => sample !== 0)).toBe(15);
  expect(shifted.findIndex(sample => sample !== 0)).toBe(16);
  expect(shifted.subarray(1)).toEqual(first.subarray(0, -1));
});

test('pooled blocks stay valid until release and state transfer preserves events and active pulses', async () => {
  const props = {elements: MIXED, blockFrames: 32, membraneGridSize: 8, maximumBlocksInFlight: 2};
  const source = new CPUSynthesisEngine(props);
  const destination = new CPUSynthesisEngine(props);
  source.schedule('low', 30, {kind: 'pluck', position: 0.5, duration: 0.01, time: 0});
  source.schedule('bar', 62, {kind: 'strike', position: 0, time: 0});
  source.schedule('head', 71, {kind: 'strike', position: 0.4, time: 0});
  const first = source.renderBlock();
  const second = source.renderBlock();
  await expect(source.renderBlock()).rejects.toThrow('slots are busy');
  const firstBlock = await first;
  const secondBlock = await second;
  expect(firstBlock.startFrame).toBe(0);
  expect(secondBlock.startFrame).toBe(32);
  const saved = secondBlock.samples!.slice();
  destination.importState(await source.exportState());
  source.releaseBlock(firstBlock);
  for (let index = 0; index < 5; index++) {
    const expected = await source.renderBlock();
    const actual = await destination.renderBlock();
    expect(actual.startFrame).toBe(expected.startFrame);
    expect(actual.samples).toEqual(expected.samples);
    source.releaseBlock(expected);
    destination.releaseBlock(actual);
  }
  expect(secondBlock.samples).toEqual(saved);
  source.releaseBlock(secondBlock);
  destination.resetTo(-8);
  const silence = await destination.renderBlock();
  expect(silence.startFrame).toBe(-8);
  expect(silence.samples?.every(sample => sample === 0)).toBe(true);
  destination.releaseBlock(silence);
  source.destroy();
  destination.destroy();
});

function getSpectralPeak(signal: Float32Array, minimum: number, maximum: number): number {
  const size = getNextPowerOfTwo(2 * signal.length);
  const plan = createRealFourierTransformPlan(size);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  const weighted = signal.map(
    (sample, index) => sample * (0.5 - 0.5 * Math.cos((2 * Math.PI * index) / signal.length))
  );
  computeRealFourierTransform(plan, weighted, real, imaginary);
  const binWidth = SAMPLE_RATE / size;
  const getPower = (bin: number) => real[bin] ** 2 + imaginary[bin] ** 2;
  let peakBin = Math.ceil(minimum / binWidth);
  for (let bin = peakBin + 1; bin <= Math.floor(maximum / binWidth); bin++) {
    if (getPower(bin) > getPower(peakBin)) peakBin = bin;
  }
  const left = Math.log(getPower(peakBin - 1));
  const center = Math.log(getPower(peakBin));
  const right = Math.log(getPower(peakBin + 1));
  const fractionalBin = (0.5 * (left - right)) / (left - 2 * center + right);
  return (peakBin + fractionalBin) * binWidth;
}

test('bridge-driven body pressure peaks at the analytic stiff-string pitch', {
  timeout: 20000
}, async () => {
  const string = createString('low', 220);
  const body = createModal('body', 198, 0.08);
  const engine = new CPUSynthesisEngine({elements: [string, body]});
  expect(engine.emitterIds).toEqual(['body']);
  engine.schedule('low', 0, {kind: 'pluck', position: 0.47, force: 1, duration: 0.025, time: 0});
  const signal = new Float32Array(128 * BLOCK_FRAMES);
  for (let offset = 0; offset < signal.length; offset += BLOCK_FRAMES) {
    const block = await engine.renderBlock();
    signal.set(block.samples!, offset);
    engine.releaseBlock(block);
  }
  engine.destroy();
  const analytic = computeStringPartialFrequency(220, computeStiffStringInharmonicity(string), 1);
  const measured = getSpectralPeak(signal.subarray(8192), 50, 1800);
  const cents = 1200 * Math.log2(measured / analytic);
  console.log(
    `Bridge-driven body pitch: ${measured.toFixed(4)} Hz, ${cents.toFixed(3)} cents versus analytic`
  );
  expect(signal.some(sample => Math.abs(sample) > 1e-5)).toBe(true);
  expect(Math.abs(cents)).toBeLessThan(1);
});
