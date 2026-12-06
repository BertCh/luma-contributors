// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {
  captureTimestampMicroseconds,
  fileReplayClock,
  MediaCapture,
  openMediaCaptures,
  restartFileCaptures
} from './src/media';
import {getGPUCameraRigFrameStampValues} from '../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {depthAgeFrames, depthUpdates} from './src/live-publication';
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

it('preserves elapsed source frames from video callbacks through GPU stamps and depth age', async () => {
  let callback: VideoFrameRequestCallback;
  class MockVideo extends EventTarget {
    static HAVE_METADATA = 1;
    static HAVE_CURRENT_DATA = 2;
    readonly readyState = 2;
    readonly videoWidth = 640;
    readonly videoHeight = 480;
    readonly play = vi.fn(async () => {});
    readonly pause = vi.fn();
    readonly load = vi.fn();
    readonly removeAttribute = vi.fn();
    readonly cancelVideoFrameCallback = vi.fn();
    requestVideoFrameCallback(next: VideoFrameRequestCallback) {
      callback = next;
      return 1;
    }
  }
  const stop = vi.fn();
  const close = vi.fn();
  const video = new MockVideo();
  vi.stubGlobal('HTMLMediaElement', MockVideo);
  vi.stubGlobal(
    'VideoFrame',
    class {
      close = close;
    }
  );
  vi.stubGlobal('document', {createElement: () => video});
  vi.stubGlobal('navigator', {
    mediaDevices: {getUserMedia: async () => ({getTracks: () => [{stop}]})}
  });
  const controller = new AbortController();
  try {
    const capture = await MediaCapture.open({kind: 'device', id: 'north'}, controller.signal);
    await capture.start();
    const synchronizer = makeSynchronizer(40, true);
    const collect = (presentedFrames: number, expectedDisplayTime: number) => {
      callback(0, {presentedFrames, expectedDisplayTime} as VideoFrameCallbackMetadata);
      return synchronizer.synchronize(
        expectedDisplayTime * 1000,
        new Map([['North', capture.frames]])
      );
    };
    const first = collect(11, 1000);
    const depth = depthUpdates(first, Uint32Array.of(1, 0, 0, 0), [])[0]!;
    const second = collect(15, 1133);
    const firstStamp = getGPUCameraRigFrameStampValues(first);
    const secondStamp = getGPUCameraRigFrameStampValues(second);
    expect(firstStamp[0]).toBe(0);
    expect(secondStamp[0] - firstStamp[0]).toBe(4);
    expect(depthAgeFrames(depth, capture.frames.at(-1)?.frameIndex)).toBe(4);
    capture.destroy();
    capture.destroy();
    expect(close).toHaveBeenCalledTimes(2);
    expect(stop).toHaveBeenCalledTimes(1);
  } finally {
    controller.abort();
    vi.unstubAllGlobals();
  }
});
