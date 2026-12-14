// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  clearExcitationRecords,
  createExcitationRecords,
  writeExcitationRecord
} from '../../src/gpu-synthesis/excitation-records';
import {StiffStringBankTwin} from '../../src/gpu-synthesis/string-bank-cpu';
import {createStringPhysicalProperties} from '../../src/physical-synthesis/string-physics';

const BLOCK_FRAMES = 512;
const TOTAL_FRAMES = BLOCK_FRAMES * 188;
const STRING = {
  ...createStringPhysicalProperties({
    frequency: 220,
    length: 0.65,
    diameter: 0.0005,
    material: 'steel'
  }),
  hammer: {mass: 0.008, stiffness: 5e7, exponent: 2.5}
};

test('string blocks preserve overlapping pluck, strike and hammer tails sample for sample', () => {
  const events = [
    {kind: 'pluck', frameOffset: 479, positionX: 0.7, amplitude: 1, duration: 0.037},
    {
      kind: 'strike',
      frameOffset: 989,
      positionX: 0.31,
      amplitude: 3,
      duration: 0.032,
      width: 0.024
    },
    {kind: 'hammer', frameOffset: 1534, positionX: 0.284, amplitude: 2},
    {kind: 'hammer', frameOffset: 1534, positionX: 0.31, amplitude: 1.5}
  ] as const;
  const options = {strings: [STRING], hammerCapacityPerString: 2};
  const long = new StiffStringBankTwin({...options, blockFrames: TOTAL_FRAMES});
  const blocked = new StiffStringBankTwin({...options, blockFrames: BLOCK_FRAMES});
  const records = createExcitationRecords(events.length);
  for (const [index, event] of events.entries())
    writeExcitationRecord(records, index, {...event, elementIndex: 0});
  const expected = new Float32Array(TOTAL_FRAMES);
  long.renderBlock(records, expected);
  const actual = new Float32Array(TOTAL_FRAMES);
  for (let start = 0; start < TOTAL_FRAMES; start += BLOCK_FRAMES) {
    clearExcitationRecords(records);
    for (const [index, event] of events.entries()) {
      const frameOffset = event.frameOffset - start;
      if (event.kind !== 'hammer' || (frameOffset >= 0 && frameOffset < BLOCK_FRAMES)) {
        writeExcitationRecord(records, index, {...event, frameOffset, elementIndex: 0});
      }
    }
    blocked.renderBlock(records, actual.subarray(start, start + BLOCK_FRAMES));
  }
  expect(actual).toEqual(expected);
  expect(blocked.displacement).toEqual(long.displacement);
  expect(actual.some(sample => sample > 0.01)).toBe(true);
});

test.each([
  'strike',
  'pluck',
  'hammer'
] as const)('moving a string %s by one frame moves every sample by one frame', kind => {
  const twin = new StiffStringBankTwin({strings: [STRING], blockFrames: 1024});
  const records = createExcitationRecords(1);
  const baseline = new Float32Array(twin.blockFrames);
  const delayed = new Float32Array(twin.blockFrames);
  for (const [offset, output] of [
    [0, baseline],
    [1, delayed]
  ] as const) {
    twin.reset();
    writeExcitationRecord(records, 0, {
      kind,
      elementIndex: 0,
      frameOffset: 12 + offset,
      positionX: 0.16,
      amplitude: 2,
      duration: kind === 'hammer' ? 0 : 0.003
    });
    twin.renderBlock(records, output);
  }
  expect(baseline.some(sample => Math.abs(sample) > 0.01)).toBe(true);
  expect(delayed.slice(1)).toEqual(baseline.slice(0, -1));
});
