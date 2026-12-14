// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExternalImageSize, luma} from '@luma.gl/core/api';
import {WebGPUDevice, webgpuAdapter} from '@luma.gl/core/webgpu';
import type {GPUPinholeIntrinsics} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import {WalkaroundDisplay} from './display';
import {WalkaroundPipeline, type SourceFrame} from './pipeline';
import {askWalkaround} from './queries';
import {getWalkaroundVideoIntrinsics, MAP, REPLAY_FRAMES, REPLAY_RATE} from './scene';
import {
  PresentedFrameClock,
  settleFrame,
  STAGE_LABELS,
  VIDEO_TIMESTAMP_FEATURES,
  type StageName
} from './schedule';
import {loadWeights} from './weights';

type VideoInput = {kind: 'camera'} | {kind: 'clip'; file: File};
type Session = {
  pipeline: WalkaroundPipeline;
  video?: HTMLVideoElement;
  releaseVideo?: () => void;
  busy: boolean;
  stopped: boolean;
  videoCallback?: number;
  frameStartedAt: number;
  lastVideoTime: number;
  startedAt?: number;
  lastCompletedAt?: number;
};

function element<ElementType extends HTMLElement>(id: string): ElementType {
  const match = document.getElementById(id);
  if (!match) throw new Error(`walkaround is missing UI element ${id}`);
  return match as ElementType;
}

const status = element<HTMLParagraphElement>('status');
const clock = element<HTMLSpanElement>('clock');
const replayButton = element<HTMLButtonElement>('restart');
const toggleButton = element<HTMLButtonElement>('toggle');
const stepButton = element<HTMLButtonElement>('step');
const clip = element<HTMLInputElement>('clip');
const camera = element<HTMLButtonElement>('camera');
const answer = element<HTMLOutputElement>('answer');
const question = element<HTMLSelectElement>('query');
const mapCanvas = element<HTMLCanvasElement>('map');
const destinationColumn = element<HTMLInputElement>('goal-column');
const destinationRow = element<HTMLInputElement>('goal-row');

const timingRows = new Map<StageName, HTMLTableCellElement[]>();
const table = element<HTMLTableSectionElement>('timings');
for (const name of Object.keys(STAGE_LABELS) as StageName[]) {
  const row = table.insertRow();
  const label = document.createElement('th');
  label.scope = 'row';
  label.textContent = STAGE_LABELS[name];
  row.append(label);
  timingRows.set(name, [row.insertCell(), row.insertCell(), row.insertCell()]);
}

function showError(reason: unknown): void {
  status.textContent = reason instanceof Error ? reason.message : String(reason);
}

function readDisplayIntrinsics(): GPUPinholeIntrinsics | undefined {
  const inputs = ['fx', 'fy', 'cx', 'cy'].map(name => element<HTMLInputElement>(`video-${name}`));
  if (inputs.every(input => !input.value && !input.validity.badInput)) return undefined;
  const [fx, fy, cx, cy] = inputs.map(input => input.valueAsNumber);
  if (![fx, fy, cx, cy].every(Number.isFinite)) {
    throw new Error('Enter all four display calibration values as finite numbers.');
  }
  return {fx, fy, cx, cy};
}

async function readyVideo(video: HTMLVideoElement, signal: AbortSignal): Promise<void> {
  await video.play();
  signal.throwIfAborted();
  if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) return;
  await new Promise<void>((resolve, reject) => {
    const loaded = () => finish(resolve);
    const failed = () =>
      finish(() =>
        reject(new Error(video.error?.message || 'The browser could not decode this video.'))
      );
    const cancelled = () => finish(() => reject(signal.reason));
    const timer = window.setTimeout(
      () => finish(() => reject(new Error('Video frames did not arrive within 20 seconds.'))),
      20000
    );
    function finish(result: () => void): void {
      window.clearTimeout(timer);
      video.removeEventListener('loadeddata', loaded);
      video.removeEventListener('error', failed);
      signal.removeEventListener('abort', cancelled);
      result();
    }
    video.addEventListener('loadeddata', loaded);
    video.addEventListener('error', failed);
    signal.addEventListener('abort', cancelled);
  });
}

async function start(): Promise<void> {
  const device = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    optionalFeatures: [...VIDEO_TIMESTAMP_FEATURES],
    onError: showError
  });
  if (!(device instanceof WebGPUDevice)) {
    device.destroy();
    throw new Error('Open Walkaround in a WebGPU-enabled browser.');
  }
  const queue = device.handle.queue;
  const display = new WalkaroundDisplay(device, {
    rgb: element('rgb'),
    depth: element('depth'),
    labels: element('labels'),
    flow: element('flow'),
    map: mapCanvas,
    reconstruction: element('reconstruction')
  });
  let session: Session | undefined;
  let pendingSource: AbortController | undefined;
  let playing = true;
  let animation = 0;
  let step = false;
  let lastTimingUpdate = -Infinity;
  let ended = false;
  let displayBusy = false;

  function updateTransport(): void {
    toggleButton.textContent = playing ? 'Pause' : 'Play';
    toggleButton.disabled = !session || session.stopped || Boolean(session.video?.ended);
    stepButton.disabled = !session || session.stopped || Boolean(session.video);
  }

  function releaseCapture(current: Session): void {
    if (current.videoCallback !== undefined)
      current.video?.cancelVideoFrameCallback(current.videoCallback);
    current.videoCallback = undefined;
    const release = current.releaseVideo;
    current.releaseVideo = undefined;
    release?.();
  }

  function stopOnError(current: Session, reason: unknown): void {
    if (session !== current || current.stopped) return;
    current.stopped = true;
    current.busy = false;
    playing = false;
    step = false;
    releaseCapture(current);
    showError(reason);
    updateTransport();
  }

  function releaseSession(previous: Session): void {
    releaseCapture(previous);
    void queue.onSubmittedWorkDone().then(
      () => previous.pipeline.destroy(),
      () => previous.pipeline.destroy()
    );
  }

  function activate(
    pipeline: WalkaroundPipeline,
    video?: HTMLVideoElement,
    releaseVideo?: () => void,
    calibrated = false
  ): void {
    const previous = session;
    display.setColumns(pipeline.columns);
    const current: Session = {
      pipeline,
      video,
      releaseVideo,
      busy: false,
      stopped: false,
      frameStartedAt: -Infinity,
      lastVideoTime: -1
    };
    session = current;
    if (previous) releaseSession(previous);
    playing = true;
    step = false;
    answer.textContent = '';
    question.value = 'scene';
    destinationColumn.value = String(pipeline.goalIndex % MAP.width);
    destinationRow.value = String(Math.floor(pipeline.goalIndex / MAP.width));
    const depthRowLabel = timingRows.get('reproject')?.[0].parentElement?.querySelector('th');
    if (depthRowLabel)
      depthRowLabel.textContent = video ? 'Display depth transport' : 'Depth reprojection';
    element('source-mode').textContent = video
      ? video.srcObject
        ? 'Live camera'
        : 'Local clip'
      : 'Synthetic replay';
    element('label-mode').textContent = video ? 'Observed obstacle regions' : 'Instance masks';
    element('path-mode').textContent = video
      ? 'Measured keyframe path'
      : 'Scripted path · odometry in amber';
    status.textContent = video
      ? `MoGe-2 depth · ${calibrated ? 'caller-supplied' : 'assumed'} camera intrinsics`
      : 'Exact RGB-D fixture · simulated model scale drift';
    updateTransport();
    if (video) watchVideo(current, video);
  }

  function beginReplay(): void {
    pendingSource?.abort();
    pendingSource = undefined;
    let next: WalkaroundPipeline | undefined;
    try {
      next = new WalkaroundPipeline(device);
      activate(next);
    } catch (reason) {
      next?.destroy();
      showError(reason);
    }
  }

  async function beginVideo(input: VideoInput): Promise<void> {
    const weightsSource = {
      url: element<HTMLInputElement>('weights').value.trim(),
      sha256: element<HTMLInputElement>('weight-sha').value.trim(),
      bytes: element<HTMLInputElement>('weight-bytes').valueAsNumber
    };
    if (
      !weightsSource.url ||
      !/^[a-f\d]{64}$/i.test(weightsSource.sha256) ||
      !Number.isSafeInteger(weightsSource.bytes) ||
      weightsSource.bytes <= 0
    ) {
      status.textContent = 'Enter the weights URL, expected SHA-256 digest, and exact byte length.';
      return;
    }
    if (
      input.kind === 'camera' &&
      (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia)
    ) {
      status.textContent =
        'Camera access requires HTTPS or localhost and a browser camera permission.';
      return;
    }
    if (typeof HTMLVideoElement.prototype.requestVideoFrameCallback !== 'function') {
      status.textContent = 'Recorded and live video require presented-frame callbacks.';
      return;
    }
    let displayIntrinsics: GPUPinholeIntrinsics | undefined;
    try {
      displayIntrinsics = readDisplayIntrinsics();
    } catch (reason) {
      showError(reason);
      return;
    }
    pendingSource?.abort();
    const controller = new AbortController();
    pendingSource = controller;
    const {signal} = controller;
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.className = 'capture-source';
    video.setAttribute('aria-hidden', 'true');
    document.body.append(video);
    let localUrl: string | undefined;
    let stream: MediaStream | undefined;
    let pipeline: WalkaroundPipeline | undefined;
    const release = () => {
      stream?.getTracks().forEach(track => track.stop());
      video.pause();
      video.srcObject = null;
      video.removeAttribute('src');
      video.load();
      video.remove();
      if (localUrl) URL.revokeObjectURL(localUrl);
      localUrl = undefined;
    };
    signal.addEventListener('abort', release, {once: true});
    try {
      if (input.kind === 'camera') {
        status.textContent = 'Waiting for camera permission…';
        stream = await navigator.mediaDevices.getUserMedia({
          video: {width: {ideal: 640}, height: {ideal: 480}},
          audio: false
        });
        signal.throwIfAborted();
        video.srcObject = stream;
      } else {
        localUrl = URL.createObjectURL(input.file);
        video.src = localUrl;
      }
      await readyVideo(video, signal);
      const {width, height} = getExternalImageSize(video);
      getWalkaroundVideoIntrinsics({width, height, displayIntrinsics});
      // Keep a recorded clip at the beginning while the weights are prepared.
      if (input.kind === 'clip') {
        video.pause();
        video.currentTime = 0;
      }
      const weights = await loadWeights(weightsSource, device.limits, signal, message => {
        status.textContent = message;
      });
      signal.throwIfAborted();
      status.textContent = 'Compiling video perception stages…';
      pipeline = new WalkaroundPipeline(device, {
        kind: 'video',
        width,
        height,
        weights,
        displayIntrinsics
      });
      await video.play();
      signal.throwIfAborted();
      activate(pipeline, video, release, Boolean(displayIntrinsics));
      for (const track of stream?.getVideoTracks() ?? []) {
        track.addEventListener(
          'ended',
          () => {
            const current = session;
            if (current?.video === video) stopOnError(current, new Error('Camera stream ended.'));
          },
          {once: true}
        );
      }
      signal.removeEventListener('abort', release);
      element<HTMLDetailsElement>('video-options').open = false;
      pendingSource = undefined;
    } catch (reason) {
      pipeline?.destroy();
      release();
      if (pendingSource === controller) pendingSource = undefined;
      if (!signal.aborted) showError(reason);
    }
  }

  function updateReadings(current: Session, now: number): void {
    const frame = current.pipeline.frameIndex;
    clock.textContent = current.video
      ? `Source ${Math.max(0, current.pipeline.sourceFrameIndex)} · analyzed ${Math.max(0, frame + 1)} · ${Math.max(0, current.lastVideoTime).toFixed(2)} s`
      : `Frame ${Math.max(0, frame + 1)} / ${REPLAY_FRAMES} · ${(Math.max(0, frame) / REPLAY_RATE).toFixed(2)} s`;
    if (now - lastTimingUpdate < 180) return;
    lastTimingUpdate = now;
    // A pending submission already contributes to stage counts. Freeze the clock
    // at the latest completion only once playback is paused and the frame is idle.
    const endpoint = playing || current.busy ? now : (current.lastCompletedAt ?? now);
    const elapsed = Math.max(0.25, (endpoint - (current.startedAt ?? now)) / 1000);
    const readings = new Map(
      current.pipeline.stageReadings.map(reading => [reading.name, reading])
    );
    for (const [name, [rate, age, duration]] of timingRows) {
      const reading = readings.get(name);
      rate.textContent = reading ? (reading.submissions / elapsed).toFixed(1) : '—';
      age.textContent = reading
        ? `${current.pipeline.sourceFrameIndex - reading.sourceFrameId} f`
        : '—';
      duration.textContent = reading?.gpuMs?.toFixed(2) ?? '—';
    }
  }

  function setRouteGoal(column: number, row: number): void {
    destinationColumn.value = String(column);
    destinationRow.value = String(row);
    const current = session;
    if (!current) return;
    current.pipeline.setGoal(row * MAP.width + column);
    if (!playing && !current.busy && !current.stopped) current.pipeline.route();
  }

  function submitFrame(current: Session, now: number, identity?: SourceFrame): void {
    const video = current.video;
    let frame: VideoFrame | undefined;
    try {
      if (video && identity && typeof VideoFrame !== 'undefined') {
        frame = new VideoFrame(video, {timestamp: identity.timestampMicroseconds});
      }
      current.pipeline.step(current.pipeline.frameIndex + 1, frame ?? video, identity);
      if (identity) current.lastVideoTime = identity.timestampMicroseconds / 1e6;
      current.startedAt ??= now;
      current.busy = true;
      if (current.pipeline.isKeyframeBudgetLimited && !pendingSource) {
        status.textContent =
          'Fresh depth paused because the measured keyframe exceeds the GPU budget.';
      }
      void settleFrame(
        current,
        queue.onSubmittedWorkDone(),
        () => {
          current.lastCompletedAt = performance.now();
          if (session === current && !playing && !current.stopped) {
            try {
              current.pipeline.route();
            } catch (reason) {
              stopOnError(current, reason);
            }
          }
        },
        reason => stopOnError(current, reason)
      );
    } catch (reason) {
      stopOnError(current, reason);
    } finally {
      frame?.close();
    }
  }

  function watchVideo(current: Session, video: HTMLVideoElement): void {
    const sourceClock = new PresentedFrameClock(Boolean(video.srcObject));
    const presented = (now: number, metadata: VideoFrameCallbackMetadata) => {
      current.videoCallback = undefined;
      if (ended || current !== session || current.stopped) return;
      const identity = sourceClock.take(now, metadata, current.busy || !playing || video.seeking);
      if (identity) submitFrame(current, now, identity);
      if (!current.stopped) current.videoCallback = video.requestVideoFrameCallback(presented);
    };
    current.videoCallback = video.requestVideoFrameCallback(presented);
  }

  function render(now: number): void {
    if (ended) return;
    animation = requestAnimationFrame(render);
    const current = session;
    if (!current || current.stopped) return;
    try {
      const nextFrame = current.pipeline.frameIndex + 1;
      if (current.video?.ended || (!current.video && nextFrame === REPLAY_FRAMES)) {
        if (playing)
          status.textContent = current.video
            ? 'Local clip complete.'
            : 'Replay complete. Set a route goal or restart.';
        playing = false;
        toggleButton.disabled = true;
        stepButton.disabled = true;
      }
      const interval = 1000 / REPLAY_RATE;
      if (
        !current.video &&
        !current.busy &&
        nextFrame < REPLAY_FRAMES &&
        (step || (playing && now - current.frameStartedAt >= interval))
      ) {
        submitFrame(current, now);
        current.frameStartedAt = Math.max(current.frameStartedAt + interval, now - interval * 0.5);
        step = false;
      }
      if (!displayBusy && !current.stopped) {
        display.draw();
        displayBusy = true;
        void queue
          .onSubmittedWorkDone()
          .catch(reason => stopOnError(current, reason))
          .finally(() => {
            displayBusy = false;
          });
      }
      updateReadings(current, now);
    } catch (reason) {
      stopOnError(current, reason);
    }
  }

  replayButton.addEventListener('click', beginReplay);
  toggleButton.addEventListener('click', () => {
    const video = session?.video;
    playing = !playing;
    if (video) {
      if (playing) void video.play().catch(showError);
      else video.pause();
    }
    updateTransport();
  });
  stepButton.addEventListener('click', () => {
    playing = false;
    step = true;
    updateTransport();
  });
  clip.addEventListener('change', () => {
    const file = clip.files?.[0];
    clip.value = '';
    if (file) void beginVideo({kind: 'clip', file});
  });
  camera.addEventListener('click', () => void beginVideo({kind: 'camera'}));
  mapCanvas.addEventListener('click', event => {
    const bounds = mapCanvas.getBoundingClientRect();
    setRouteGoal(
      Math.max(
        0,
        Math.min(
          MAP.width - 1,
          Math.floor((MAP.width * (event.clientX - bounds.left)) / bounds.width)
        )
      ),
      Math.max(
        0,
        Math.min(
          MAP.height - 1,
          Math.floor((MAP.height * (event.clientY - bounds.top)) / bounds.height)
        )
      )
    );
  });
  element<HTMLFormElement>('goal-form').addEventListener('submit', event => {
    event.preventDefault();
    setRouteGoal(destinationColumn.valueAsNumber, destinationRow.valueAsNumber);
  });
  let queryIndex = 0;
  element<HTMLFormElement>('query-form').addEventListener('submit', event => {
    event.preventDefault();
    const current = session;
    if (!current) return;
    const request = ++queryIndex;
    answer.textContent = 'Reading the current scene…';
    void askWalkaround(current.pipeline, question.value)
      .then(result => {
        if (session === current && request === queryIndex) answer.textContent = result;
      })
      .catch(reason => {
        if (session === current && request === queryIndex) {
          answer.textContent = reason instanceof Error ? reason.message : String(reason);
        }
      });
  });
  device.handle.addEventListener('uncapturederror', event => {
    if (session) stopOnError(session, event.error);
    else showError(event.error);
  });
  window.addEventListener('pagehide', event => {
    if (event.persisted || ended) return;
    ended = true;
    cancelAnimationFrame(animation);
    pendingSource?.abort();
    if (session) releaseCapture(session);
    session?.pipeline.destroy();
    display.destroy();
    device.destroy();
  });
  beginReplay();
  animation = requestAnimationFrame(render);
}

void start().catch(showError);
