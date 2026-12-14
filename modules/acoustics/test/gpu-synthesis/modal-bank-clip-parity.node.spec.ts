// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createExcitationRecords} from '../../src/gpu-synthesis/excitation-records';
import type {ModalModel} from '../../src/modal-analysis/modal-model';
import {INTERACTION_FIELD} from '../../src/physical-synthesis/interaction-state';
import {ModalResonatorBank} from '../../src/physical-synthesis/modal-resonator-bank';
import {SYNTHESIS_BLOCK_FRAMES} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {ModalBankTwin} from '../../src/gpu-synthesis/modal-bank-cpu';
import {
  MODAL_CONTACT_STATE,
  MODAL_TUBE_STATE,
  resolveModalExcitationVertex
} from '../../src/gpu-synthesis/modal-bank-parameters';
import {
  appendClipBlock,
  CLIP_FRAMES,
  createClipParityCases,
  expectClipParity,
  packClipBlock,
  renderClipReferences,
  TWIN_CLIP_PARITY_LIMITS
} from './clip-parity-helpers';

test('the modal twin matches app percussion clips through overlapping strikes and block boundaries', () => {
  const cases = createClipParityCases(true, true);
  const twin = new ModalBankTwin(cases.map(({element}) => element));
  const records = createExcitationRecords(twin.layout.excitationCapacity);
  const block = new Float32Array(twin.layout.outputLength);
  const output = cases.map(() => new Float32Array(CLIP_FRAMES));
  for (let start = 0; start < CLIP_FRAMES; start += SYNTHESIS_BLOCK_FRAMES) {
    packClipBlock(cases, start, records);
    twin.renderBlock(records, block);
    if (start === 0) {
      for (const [elementIndex, {instrument, clip}] of cases.entries()) {
        if (clip !== 'score') continue;
        const {contactOffset} = twin.layout.elements[elementIndex];
        expect(twin.state[contactOffset + MODAL_CONTACT_STATE.active], instrument).toBe(1);
      }
    }
    appendClipBlock(output, block, start);
  }
  // Float32 contact rounding dominates the marimba transient. Rounded propagators accumulate
  // phase error in the freely ringing bell. Timpani stays within the original 1e-5 target.
  expectClipParity('twin', cases, output, renderClipReferences(cases), TWIN_CLIP_PARITY_LIMITS);
});

test('modal strike positions resolve in renderer priority order', () => {
  const mesh: ModalModel = {
    frequencies: new Float64Array(0),
    dampingRatios: new Float64Array(0),
    radiationWeights: new Float64Array(0),
    modeShapes: new Float32Array(0),
    modeCount: 0,
    vertexCount: 4,
    vertexPositions: Float32Array.of(1, 3, 2, 1, -3, 2, 1, 0, 2, 2, 0, 2)
  };
  const strike = {kind: 'strike', time: 0} as const;
  expect(
    resolveModalExcitationVertex(mesh, {...strike, position: [2, 0, 2], vertexIndex: 1}, 0)
  ).toBe(1);
  expect(resolveModalExcitationVertex(mesh, {...strike, position: [2, 0, 2]}, 0)).toBe(3);
  expect(resolveModalExcitationVertex(mesh, {...strike, position: 0}, 3)).toBe(1);
  expect(resolveModalExcitationVertex(mesh, {...strike, position: 0.5}, 3)).toBe(2);
  expect(resolveModalExcitationVertex(mesh, {...strike, position: 1}, 3)).toBe(0);
  expect(resolveModalExcitationVertex(mesh, {...strike, position: -1}, 3)).toBe(3);
});

test('flushes dormant modes at the capture cadence and gates subthreshold pressure', () => {
  const model: ModalModel = {
    frequencies: Float64Array.of(0),
    dampingRatios: Float64Array.of(0),
    radiationWeights: Float64Array.of(1),
    modeShapes: Float32Array.of(1),
    modeCount: 1,
    vertexCount: 1,
    vertexPositions: new Float32Array(3)
  };
  const blockFrames = 65;
  const twin = new ModalBankTwin([{model}, {model, outputGain: 1e-31}], {blockFrames});
  const records = createExcitationRecords(1);
  const pressure = new Float32Array(twin.layout.outputLength);
  const [{stateOffset: quietOffset}, {stateOffset: gatedOffset}] = twin.layout.elements;
  const quietVelocity = Math.fround(1e-16);
  twin.state[quietOffset + 1] = quietVelocity;
  twin.state[gatedOffset + 1] = 0.5;

  twin.renderBlock(records, pressure);
  expect(pressure.subarray(0, blockFrames).every(sample => sample === quietVelocity)).toBe(true);
  expect(pressure.subarray(blockFrames).every(sample => sample === 0)).toBe(true);
  expect(twin.state[gatedOffset + 1]).toBe(0.5);

  twin.renderBlock(records, pressure);
  expect([...pressure.subarray(62, 65)]).toEqual([quietVelocity, 0, 0]);
  expect([...twin.state.subarray(quietOffset, quietOffset + 2)]).toEqual([0, 0]);
});

test('the tube history gives the physical mouth pressure of the offline voice', () => {
  const [solo] = createClipParityCases();
  const {element, events} = solo;
  const twin = new ModalBankTwin([element]);
  const records = createExcitationRecords(twin.layout.excitationCapacity);
  packClipBlock([solo], 0, records);
  const block = new Float32Array(twin.layout.outputLength);
  twin.renderBlock(records, block);
  const {tubeOffset, tubePressureScale} = twin.layout.elements[0];

  const voice = new ModalResonatorBank(element.model, {...element, sampleRate: twin.sampleRate});
  const interaction = new Float32Array(voice.enableInteractionState().frameLength);
  voice.excite(events[0]);
  voice.renderBlock(block.fill(0), 0, block.length);
  voice.writeInteractionState(interaction, 0);
  const reference = interaction[INTERACTION_FIELD.RESONATOR_PRESSURE];
  const mouthPressure = twin.state[tubeOffset! + MODAL_TUBE_STATE.difference] * tubePressureScale!;
  expect(Math.abs(reference)).toBeGreaterThan(0);
  expect(mouthPressure / reference).toBeCloseTo(1, 4);
});
