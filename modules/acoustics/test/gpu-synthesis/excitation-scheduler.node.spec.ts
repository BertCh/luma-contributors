// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  type BankExcitation,
  ExcitationScheduler,
  getFrameForTime
} from '../../src/gpu-synthesis/excitation-scheduler';
import {
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS
} from '../../src/gpu-synthesis/gpu-synthesis-types';
import {SynthesisBudget} from '../../src/gpu-synthesis/synthesis-budget';

const ONSET = {bank: 'modal', kind: 'strike', elementIndex: 0, positionX: 0, amplitude: 1} as const;

function readRecords(scheduler: ExcitationScheduler, bank: BankExcitation['bank'] = 'modal') {
  const records = scheduler.records[bank];
  const entries: number[][] = [];
  for (let index = 0; index < records.length; index += EXCITATION_RECORD_FLOATS) {
    const element = records[index + EXCITATION_RECORD.ELEMENT];
    if (element >= 0) {
      entries.push([element, records[index + EXCITATION_RECORD.FRAME_OFFSET]]);
    }
  }
  return entries;
}

test('buckets ordered absolute onsets across the signed int32 boundary', () => {
  const start = 2 ** 31 - 4;
  const scheduler = new ExcitationScheduler(4, 48000, 4, 'play-at-next-block', start);
  scheduler.schedule((start + 7) | 0, {...ONSET, elementIndex: 3});
  scheduler.schedule((start + 4) | 0, {...ONSET, elementIndex: 2});
  scheduler.schedule(start + 3, {...ONSET, elementIndex: 1});
  scheduler.schedule(start + 3, {...ONSET, elementIndex: 4});
  scheduler.schedule(start, ONSET);

  expect(scheduler.prepareBlock()).toBe(start);
  expect(readRecords(scheduler)).toEqual([
    [0, 0],
    [1, 3],
    [4, 3]
  ]);
  expect(scheduler.prepareBlock()).toBe(-(2 ** 31));
  expect(readRecords(scheduler)).toEqual([
    [2, 0],
    [3, 3]
  ]);
  scheduler.prepareBlock();
  expect(readRecords(scheduler)).toEqual([]);
});

test('continues a pulse with negative offsets and defers new onsets when records are full', () => {
  const scheduler = new ExcitationScheduler(4, 32, 1, 'play-at-next-block', 20);
  const pulse = {...ONSET, bank: 'string', kind: 'pluck', duration: 7 / 32} as const;
  const records = scheduler.records.string;
  scheduler.schedule(23, pulse);
  scheduler.schedule(23, {...ONSET, elementIndex: 1});
  scheduler.schedule(24, {...ONSET, elementIndex: 2});
  scheduler.prepareBlock();
  expect(readRecords(scheduler, 'string')).toEqual([[0, 3]]);
  expect(readRecords(scheduler)).toEqual([]);

  const restored = new ExcitationScheduler(4, 32, 1, 'drop', 0);
  restored.importState(scheduler.renderFrame, scheduler.exportState());
  for (const offset of [-1, -5]) {
    scheduler.prepareBlock();
    restored.prepareBlock();
    expect(scheduler.records.string).toBe(records);
    expect(restored.records.string).toEqual(records);
    expect(readRecords(scheduler, 'string')).toEqual([[0, offset]]);
  }

  scheduler.prepareBlock();
  expect(readRecords(scheduler, 'string')).toEqual([]);
  expect(readRecords(scheduler)).toEqual([[1, 0]]);
  scheduler.prepareBlock();
  expect(readRecords(scheduler)).toEqual([[2, 0]]);
  expect(scheduler.deferredExcitations).toBe(6);
  expect(scheduler.droppedExcitations).toBe(0);
});

test('late policies count clamped and dropped onsets independently of wrap', () => {
  const frame = -(2 ** 31);
  const late = 2 ** 31 - 1;
  const clamped = new ExcitationScheduler(4, 48000, 2, 'play-at-next-block', frame);
  expect(clamped.schedule(late, ONSET)).toEqual({status: 'late', frame});
  clamped.prepareBlock();
  expect(readRecords(clamped)).toEqual([[0, 0]]);
  expect(clamped.lateExcitations).toBe(1);
  expect(clamped.droppedExcitations).toBe(0);
  const dropped = new ExcitationScheduler(4, 48000, 2, 'drop', frame);
  expect(dropped.schedule(late, ONSET)).toEqual({status: 'dropped', reason: 'late'});
  dropped.prepareBlock();
  expect(readRecords(dropped)).toEqual([]);
  expect(dropped.lateExcitations).toBe(1);
  expect(dropped.droppedExcitations).toBe(1);
  expect(dropped.schedule(0.25, ONSET)).toEqual({status: 'rejected', reason: 'invalid-frame'});
});

test('converts audio-clock time with nearest-frame rounding on both sides of the anchor', () => {
  const anchor = {seconds: 10, frame: 2 ** 31 - 2};
  expect(getFrameForTime(10 + 1.6 / 48000, anchor, 48000)).toBe(-(2 ** 31));
  expect(getFrameForTime(10 - 1.6 / 48000, anchor, 48000)).toBe(2 ** 31 - 4);
  expect(() => getFrameForTime(Infinity, anchor, 48000)).toThrow(RangeError);
});

test('GPU budget hysteresis uses consecutive blocks and a sliding timing window', () => {
  const budget = new SynthesisBudget(5, 2, 4);
  for (const milliseconds of [8, 4, 6]) budget.recordBlock(milliseconds + 1, milliseconds);
  expect(budget.budgetState).toBe('ok');
  budget.recordBlock(8, 7);
  expect(budget.budgetState).toBe('over');
  for (const milliseconds of [4, 6, 2, 1]) budget.recordBlock(milliseconds + 1, milliseconds);
  expect(budget.budgetState).toBe('ok');
  expect(budget.overBudgetBlocks).toBe(4);
  expect(budget.getGPUPercentiles()).toEqual({p50: 2, p95: 6, p99: 6});
  expect(budget.getWallPercentiles()).toEqual({p50: 3, p95: 7, p99: 7});
});
