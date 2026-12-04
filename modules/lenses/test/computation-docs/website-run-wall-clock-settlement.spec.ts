// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {
  RUN_SETTLEMENT_FRAME_LIMIT,
  waitForRunSettlement
} from '../../../../website/src/gpu/runs/define-run';

test('browser settlement allows more than 400 frames within the verifier budget', async () => {
  let frames = 0;
  const clock = vi.spyOn(performance, 'now').mockImplementation(() => frames * 10);
  try {
    const getPendingWork = () => (frames < 450 ? ['build' as const] : []);
    const advanceFrame = async () => {
      frames++;
    };
    await expect(waitForRunSettlement(getPendingWork, advanceFrame)).resolves.toEqual({
      status: 'pending',
      pendingWork: ['build']
    });
    expect(frames).toBe(RUN_SETTLEMENT_FRAME_LIMIT);

    frames = 0;
    await expect(waitForRunSettlement(getPendingWork, advanceFrame, 5000)).resolves.toEqual({
      status: 'settled'
    });
    expect(frames).toBe(450);
  } finally {
    clock.mockRestore();
  }
});

test('browser settlement reports pending work after a long frame consumes the budget', async () => {
  let time = 0;
  let frames = 0;
  const clock = vi.spyOn(performance, 'now').mockImplementation(() => time);
  try {
    const settle = (finishesOnFrame: boolean) =>
      waitForRunSettlement(
        () => (finishesOnFrame && frames > 0 ? [] : ['afterRun']),
        async () => {
          frames++;
          time += 60;
        },
        50
      );
    await expect(settle(false)).resolves.toEqual({status: 'pending', pendingWork: ['afterRun']});
    expect(frames).toBe(1);
    frames = 0;
    await expect(settle(true)).resolves.toEqual({status: 'pending', pendingWork: ['afterRun']});
    expect(frames).toBe(1);
  } finally {
    clock.mockRestore();
  }
});

test('the timed settlement wakes and reports pending work with no animation frames', async () => {
  const observation: {signal?: AbortSignal} = {};
  const advanceFrame = (signal?: AbortSignal) => {
    observation.signal = signal;
    return new Promise<void>(() => {});
  };
  await expect(waitForRunSettlement(() => ['afterRun'], advanceFrame, 25)).resolves.toEqual({
    status: 'pending',
    pendingWork: ['afterRun']
  });
  expect(observation.signal?.aborted).toBe(true);
});
