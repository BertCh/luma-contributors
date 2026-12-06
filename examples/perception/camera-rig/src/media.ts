// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCameraRigFrame} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';

export type MediaSource = {kind: 'device'; id: string} | {kind: 'file'; file: File};

export function captureTimestampMicroseconds(
  kind: MediaSource['kind'],
  metadata: Pick<VideoFrameCallbackMetadata, 'mediaTime' | 'expectedDisplayTime'>
): number {
  // File PTS is in seconds from the start of the file timeline. Devices without a
  // common exposure clock fall back to presentation time in milliseconds.
  return kind === 'file'
    ? Math.round(metadata.mediaTime * 1_000_000)
    : Math.round(metadata.expectedDisplayTime * 1000);
}

type FilePosition = Pick<HTMLVideoElement, 'duration' | 'currentTime' | 'ended'>;

export function fileReplayClock(videos: readonly FilePosition[]) {
  const reference = videos.reduce((shortest, video) =>
    video.duration < shortest.duration ? video : shortest
  );
  return {
    timestampMicroseconds: Math.round(
      Math.min(reference.currentTime, reference.duration) * 1_000_000
    ),
    restart: reference.ended || reference.currentTime >= reference.duration
  };
}

function waitForMedia(
  video: HTMLVideoElement,
  event: 'loadedmetadata' | 'seeked',
  ready: () => boolean,
  signal: AbortSignal
): Promise<void> {
  signal.throwIfAborted();
  if (ready()) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const timeout = setTimeout(
      () => finish(new Error(`Timed out waiting for video ${event}`)),
      15000
    );
    const onError = () => finish(new Error('Browser could not decode a selected video source'));
    const onAbort = () => finish(signal.reason);
    const onReady = () => finish();
    function finish(reason?: unknown) {
      clearTimeout(timeout);
      video.removeEventListener(event, onReady);
      video.removeEventListener('error', onError);
      signal.removeEventListener('abort', onAbort);
      if (reason !== undefined) reject(reason);
      else resolve();
    }
    video.addEventListener(event, onReady);
    video.addEventListener('error', onError);
    signal.addEventListener('abort', onAbort, {once: true});
  });
}

function stopStream(stream: MediaStream): void {
  stream.getTracks().forEach(track => track.stop());
}

export class MediaCapture {
  readonly frames: GPUCameraRigFrame<VideoFrame>[] = [];
  private callback?: number;
  private lastFrameIndex = -1;
  private lastPresentedFrame?: number;
  private stream?: MediaStream;
  private url?: string;
  private closed = false;

  private constructor(
    readonly video: HTMLVideoElement,
    private readonly kind: MediaSource['kind'],
    private readonly signal: AbortSignal
  ) {
    signal.addEventListener('abort', this.abort, {once: true});
  }

  static async open(source: MediaSource, signal: AbortSignal): Promise<MediaCapture> {
    signal.throwIfAborted();
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    const capture = new MediaCapture(video, source.kind, signal);
    try {
      if (source.kind === 'device') {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {deviceId: {exact: source.id}, width: {ideal: 640}, height: {ideal: 480}},
          audio: false
        });
        // A permission prompt may resolve after the capture's abort handler already ran.
        if (signal.aborted) {
          stopStream(stream);
          signal.throwIfAborted();
        }
        capture.stream = stream;
        video.srcObject = stream;
      } else {
        capture.url = URL.createObjectURL(source.file);
        video.src = capture.url;
      }
      await waitForMedia(
        video,
        'loadedmetadata',
        () => video.readyState >= HTMLMediaElement.HAVE_METADATA,
        signal
      );
      signal.throwIfAborted();
      return capture;
    } catch (reason) {
      capture.destroy();
      throw reason;
    }
  }

  async start(): Promise<void> {
    this.signal.throwIfAborted();
    if (this.closed) throw new Error('Camera rig capture is closed');
    await this.video.play();
    this.signal.throwIfAborted();
    if (!this.closed) this.callback = this.video.requestVideoFrameCallback(this.receive);
  }

  async rewind(): Promise<void> {
    this.signal.throwIfAborted();
    if (this.closed) throw new Error('Camera rig capture is closed');
    this.clearFrames();
    this.lastPresentedFrame = undefined;
    this.video.pause();
    if (this.video.currentTime !== 0) this.video.currentTime = 0;
    await waitForMedia(this.video, 'seeked', () => !this.video.seeking, this.signal);
  }

  destroy(): void {
    if (this.closed) return;
    this.closed = true;
    this.signal.removeEventListener('abort', this.abort);
    this.clearFrames();
    this.video.pause();
    if (this.stream) stopStream(this.stream);
    this.video.srcObject = null;
    this.video.removeAttribute('src');
    if (this.url) URL.revokeObjectURL(this.url);
    this.video.load();
  }

  private readonly abort = () => this.destroy();

  private clearFrames(): void {
    if (this.callback !== undefined) {
      this.video.cancelVideoFrameCallback(this.callback);
      this.callback = undefined;
    }
    for (const frame of this.frames.splice(0)) frame.source.close();
  }

  private readonly receive: VideoFrameRequestCallback = (_now, metadata) => {
    if (this.closed) return;
    this.callback = this.video.requestVideoFrameCallback(this.receive);
    const time = captureTimestampMicroseconds(this.kind, metadata);
    if (
      this.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      !Number.isSafeInteger(time) ||
      time <= (this.frames.at(-1)?.timestampMicroseconds ?? -1)
    )
      return;
    if (this.video.videoWidth === 0 || this.video.videoHeight === 0) return;
    try {
      const source = new VideoFrame(this.video, {timestamp: time});
      // Count compositor frames skipped between successful captures, including missed callbacks.
      const presentedFrame = metadata.presentedFrames;
      const gap =
        this.lastPresentedFrame === undefined
          ? 1
          : Math.max(1, presentedFrame - this.lastPresentedFrame);
      this.lastPresentedFrame = presentedFrame;
      this.lastFrameIndex += gap;
      this.frames.push({timestampMicroseconds: time, frameIndex: this.lastFrameIndex, source});
      while (this.frames.length > 6) this.frames.shift()?.source.close();
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === 'InvalidStateError')) throw reason;
    }
  };
}

export async function openMediaCaptures(
  sources: readonly MediaSource[],
  signal: AbortSignal
): Promise<MediaCapture[]> {
  const captures: MediaCapture[] = [];
  try {
    for (const source of sources) captures.push(await MediaCapture.open(source, signal));
    signal.throwIfAborted();
    return captures;
  } catch (reason) {
    captures.forEach(capture => capture.destroy());
    throw reason;
  }
}

export async function restartFileCaptures(
  captures: readonly Pick<MediaCapture, 'rewind' | 'start'>[]
): Promise<void> {
  await Promise.all(captures.map(capture => capture.rewind()));
  await Promise.all(captures.map(capture => capture.start()));
}
