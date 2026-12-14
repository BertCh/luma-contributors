// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {MembraneBankTwin} from '../../src/gpu-synthesis/membrane-bank-cpu';

const BLOCK_FRAMES = 512;
const TOTAL_FRAMES = BLOCK_FRAMES * 188;
const MEMBRANE = {
  length: 0.055,
  tensionPerLength: 3500,
  arealDensity: 0.35,
  sigmaZero: 12,
  sigmaOne: 2e-4,
  boundary: 'circle'
} as const;
const GRID_SIZE = 12;

test('membrane blocks preserve pulse tails with negative offsets and velocity-Laplacian loss', () => {
  const options = {membranes: [MEMBRANE], gridSize: GRID_SIZE};
  const long = new MembraneBankTwin({...options, blockFrames: TOTAL_FRAMES});
  const blocked = new MembraneBankTwin({...options, blockFrames: BLOCK_FRAMES});
  const records = createExcitationRecords(2);
  const strike = {
    kind: 'strike',
    elementIndex: 0,
    frameOffset: 492,
    positionX: 0.33,
    positionY: 0.64,
    amplitude: 2,
    duration: 0.035
  } as const;
  const later = {...strike, frameOffset: 48035, amplitude: -3, positionX: 0.4, width: 0.25};
  const expected = new Float32Array(TOTAL_FRAMES);
  writeExcitationRecord(records, 0, strike);
  writeExcitationRecord(records, 1, later);
  long.renderBlock(records, expected);
  const actual = new Float32Array(TOTAL_FRAMES);
  for (let start = 0; start < TOTAL_FRAMES; start += BLOCK_FRAMES) {
    writeExcitationRecord(records, 0, {...strike, frameOffset: strike.frameOffset - start});
    writeExcitationRecord(records, 1, {...later, frameOffset: later.frameOffset - start});
    blocked.renderBlock(records, actual.subarray(start, start + BLOCK_FRAMES));
  }
  expect(actual).toEqual(expected);
  expect(blocked.displacement).toEqual(long.displacement);
  expect(actual.some(sample => sample > 0.01)).toBe(true);
});

test('membrane strike timing and first-sample Rayleigh pressure use the total force in N', () => {
  const gridSize = 15;
  const twin = new MembraneBankTwin({membranes: [MEMBRANE], gridSize, blockFrames: 256});
  const records = createExcitationRecords(1);
  const baseline = new Float32Array(twin.blockFrames);
  const delayed = new Float32Array(twin.blockFrames);
  for (const [frameOffset, output] of [
    [0, baseline],
    [1, delayed]
  ] as const) {
    twin.reset();
    writeExcitationRecord(records, 0, {
      kind: 'strike',
      elementIndex: 0,
      frameOffset,
      positionX: 0.45,
      positionY: 0.5,
      duration: 2 / twin.sampleRate,
      amplitude: 1.75,
      width: 0.37
    });
    twin.renderBlock(records, output);
  }
  const pressure =
    ((1.2 / (2 * Math.PI)) * 1.75) /
    MEMBRANE.arealDensity /
    (1 + MEMBRANE.sigmaZero / twin.sampleRate);
  expect(baseline[0]).toBe(0);
  expect(baseline[1]).toBeCloseTo(pressure, 5);
  expect(delayed.slice(1)).toEqual(baseline.slice(0, -1));
});
