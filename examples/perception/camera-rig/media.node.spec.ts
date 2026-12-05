// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  captureTimestampMicroseconds,
  fileReplayClock,
  openMediaCaptures,
  restartFileCaptures
} from './src/media';
import {makeSynchronizer} from './src/synchronization';

function deferred<Value>() {
  let resolve!: (value: Value) => void;
  const promise = new Promise<Value>(finish => {
    resolve = finish;
  });
  return {promise, resolve};
}

it('stops acquired cameras during a pending permission prompt and also stops a late grant', async () => {
  class MockVideo extends EventTarget {
    static HAVE_METADATA = 1;
    readonly readyState = 1;
    pause() {}
    load() {}
    removeAttribute() {}
  }
  const firstStop = vi.fn();
  const lateStop = vi.fn();
  const late = deferred<{getTracks: () => {stop: typeof lateStop}[]}>();
  const secondRequested = deferred<void>();
  const getUserMedia = vi
    .fn()
    .mockResolvedValueOnce({getTracks: () => [{stop: firstStop}]})
    .mockImplementationOnce(() => {
      secondRequested.resolve();
      return late.promise;
    });
  vi.stubGlobal('HTMLMediaElement', MockVideo);
  vi.stubGlobal('document', {createElement: () => new MockVideo()});
  vi.stubGlobal('navigator', {mediaDevices: {getUserMedia}});
  const controller = new AbortController();
  try {
    const opening = openMediaCaptures(
      [
        {kind: 'device', id: 'first'},
        {kind: 'device', id: 'second'}
      ],
      controller.signal
    );
    const rejected = expect(opening).rejects.toMatchObject({name: 'AbortError'});
    await secondRequested.promise;
    controller.abort();
    expect(firstStop).toHaveBeenCalledTimes(1);
    expect(lateStop).not.toHaveBeenCalled();
    late.resolve({getTracks: () => [{stop: lateStop}]});
    await rejected;
    expect(firstStop).toHaveBeenCalledTimes(1);
    expect(lateStop).toHaveBeenCalledTimes(1);
  } finally {
    controller.abort();
    late.resolve({getTracks: () => [{stop: lateStop}]});
    vi.unstubAllGlobals();
  }
});

it('aligns recorded PTS separately from the device presentation clock and loops at the shortest file', () => {
  const simultaneous = 3_000;
  const shortTimestamp = {mediaTime: 0.1, expectedDisplayTime: simultaneous};
  const longTimestamp = {mediaTime: 1.1, expectedDisplayTime: simultaneous};
  expect(captureTimestampMicroseconds('device', shortTimestamp)).toBe(
    captureTimestampMicroseconds('device', longTimestamp)
  );
  const reference = fileReplayClock([
    {duration: 3, currentTime: 1.1, ended: false},
    {duration: 1, currentTime: 0.1, ended: false}
  ]);
  expect(reference).toEqual({timestampMicroseconds: 100000, restart: false});
  const set = makeSynchronizer(40, true).synchronize(
    reference.timestampMicroseconds,
    new Map([
      [
        'North',
        [
          {
            frameIndex: 0,
            timestampMicroseconds: captureTimestampMicroseconds('file', shortTimestamp),
            source: 'short'
          }
        ]
      ],
      [
        'East',
        [
          {
            frameIndex: 0,
            timestampMicroseconds: captureTimestampMicroseconds('file', longTimestamp),
            source: 'long'
          }
        ]
      ]
    ])
  );
  expect(set.cameras[0].status).toBe('fresh');
  expect(set.cameras[1]).toMatchObject({status: 'out-of-tolerance', skewMicroseconds: 1000000n});
  expect(
    fileReplayClock([
      {duration: 3, currentTime: 1.15, ended: false},
      {duration: 1, currentTime: 1, ended: true}
    ])
  ).toEqual({timestampMicroseconds: 1000000, restart: true});
});

it('waits until every file has rewound before playing any of the next cycle', async () => {
  const longSeek = deferred<void>();
  const first = {rewind: vi.fn(async () => {}), start: vi.fn(async () => {})};
  const second = {rewind: vi.fn(() => longSeek.promise), start: vi.fn(async () => {})};
  const restarting = restartFileCaptures([first, second]);
  await Promise.resolve();
  expect(first.rewind).toHaveBeenCalledTimes(1);
  expect(second.rewind).toHaveBeenCalledTimes(1);
  expect(first.start).not.toHaveBeenCalled();
  expect(second.start).not.toHaveBeenCalled();
  longSeek.resolve();
  await restarting;
  expect(first.start).toHaveBeenCalledTimes(1);
  expect(second.start).toHaveBeenCalledTimes(1);
});
