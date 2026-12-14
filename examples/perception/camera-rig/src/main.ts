// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma} from '@luma.gl/core/api';
import {WebGPUDevice, webgpuAdapter} from '@luma.gl/core/webgpu';
import type {GPUCameraRigFrameSet} from '../../../../modules/analysis/src/raster-analysis/camera-rig-frames/index';
import {GPU_MULTI_CAMERA_VISIBILITY} from '../../../../modules/analysis/src/pointcloud-analysis/multi-camera-association/index';
import type {CameraEstimate} from './calibration';
import {CAMERA_COLORS, RigDisplay, createLiveDisplay} from './display';
import type {LiveFrame, LiveRig} from './live';
import {openLiveRig} from './live-start';
import type {MediaSource} from './media';
import {depthAgeFrames} from './live-publication';
import {ReplayPipeline, type RigSnapshot, type Route} from './pipeline';
import {RigHistory, rigQuery, trackTrailSegments} from './queries';
import {
  CAMERAS,
  CLASS_NAME,
  DEFAULT_GOAL,
  FRAME_COUNT,
  IMAGE,
  STEP_MILLISECONDS,
  type Position
} from './scene';

function element<Element extends HTMLElement>(id: string): Element {
  const result = document.getElementById(id);
  if (!result) throw new Error(`Missing camera rig element ${id}`);
  return result as Element;
}

const status = element('status');
const replaySection = element('replay');
const liveSection = element('live');
const replayMode = element<HTMLButtonElement>('replay-mode');
const liveMode = element<HTMLButtonElement>('live-mode');
const playButton = element<HTMLButtonElement>('play');
const stepButton = element<HTMLButtonElement>('step');
const restartButton = element<HTMLButtonElement>('restart');
const startButton = element<HTMLButtonElement>('start-live');
const stopButton = element<HTMLButtonElement>('stop-live');
const destination = element<HTMLSelectElement>('query-camera');
const liveLayer = element<HTMLSelectElement>('live-layer');
const mapLayer = element<HTMLSelectElement>('map-layer');
const sensorLayer = element<HTMLSelectElement>('sensor-layer');
const locateButton = element<HTMLButtonElement>('locate');
const trackButton = element<HTMLButtonElement>('track');
const countButton = element<HTMLButtonElement>('count');
const queryResult = element<HTMLOutputElement>('query-result');
const deviceFields = element('devices');
const sourceKind = element<HTMLSelectElement>('media-kind');
const history = new RigHistory();

let device: WebGPUDevice | undefined;
let replay: ReplayPipeline | undefined;
let display: RigDisplay | undefined;
let live: LiveRig | undefined;
let presentedLive: LiveFrame | undefined;
let liveDisplay: ReturnType<typeof createLiveDisplay> | undefined;
let snapshot: RigSnapshot | undefined;
let chosenObject: number | undefined;
let chosenPixel: {x: number; y: number; view: string} | undefined;
let route: Route | undefined;
let goal = DEFAULT_GOAL;
let nextFrame = 0;
let latestFrame = -1;
let nextTime = 0;
let liveTime = 0;
let playing = true;
let busy = false;
let liveModeEnabled = false;
let shouldStep = false;
let shouldReset = false;
let routeRequested = false;
let dirtyDisplay = true;
let sourceController: AbortController | undefined;
let pending: (() => Promise<void>) | undefined;
let animation = 0;
let disposed = false;
let suspended = false;

function failure(reason: unknown): void {
  status.textContent = reason instanceof Error ? reason.message : String(reason);
}

function feedElements(container: HTMLElement, liveFeed: boolean) {
  return CAMERAS.map((camera, index) => {
    const figure = document.createElement('figure');
    figure.className = 'feed';
    figure.style.setProperty('--camera-color', `rgb(${CAMERA_COLORS[index].join(',')})`);
    const canvas = document.createElement('canvas');
    canvas.width = 4 * IMAGE.width;
    canvas.height = 4 * IMAGE.height;
    canvas.setAttribute('aria-label', `${camera.name} ${liveFeed ? 'live' : 'replay'} feed`);
    const caption = document.createElement('figcaption');
    const label = document.createElement('b');
    label.textContent = liveFeed ? `Feed ${index + 1}` : camera.name;
    const timing = document.createElement('span');
    timing.textContent = 'Waiting';
    caption.append(label, timing);
    figure.append(canvas, caption);
    container.append(figure);
    if (!liveFeed) {
      canvas.tabIndex = 0;
      canvas.addEventListener('click', event => {
        const rectangle = canvas.getBoundingClientRect();
        choosePixel(
          camera.name,
          Math.max(
            0,
            Math.min(
              IMAGE.width - 1,
              Math.floor((IMAGE.width * (event.clientX - rectangle.left)) / rectangle.width)
            )
          ),
          Math.max(
            0,
            Math.min(
              IMAGE.height - 1,
              Math.floor((IMAGE.height * (event.clientY - rectangle.top)) / rectangle.height)
            )
          )
        );
      });
      canvas.addEventListener('keydown', event => {
        if (event.key !== 'Enter' && event.key !== ' ') return;
        event.preventDefault();
        choosePixel(camera.name, Math.floor(IMAGE.width / 2), Math.floor(IMAGE.height / 2));
      });
    }
    return {canvas, timing};
  });
}

const feeds = feedElements(element('sensors'), false);
const liveFeeds = feedElements(element('live-sensors'), true);

for (const camera of CAMERAS) destination.add(new Option(camera.name, camera.name));
destination.selectedIndex = 1;

function choosePixel(view: string, x: number, y: number): void {
  chosenPixel = {view, x, y};
  if (destination.value === view)
    destination.selectedIndex = (destination.selectedIndex + 1) % CAMERAS.length;
  element('query-pixel').textContent = `${view} pixel (${x}, ${y})`;
  updateButtons();
}

function updateButtons(): void {
  playButton.disabled = !replay;
  playButton.textContent = playing ? 'Pause' : 'Play';
  stepButton.disabled = !replay;
  restartButton.disabled = !replay;
  startButton.disabled = !device || sourceController !== undefined;
  stopButton.disabled = sourceController === undefined;
  locateButton.disabled = !snapshot || !chosenPixel;
  countButton.disabled = !snapshot;
  trackButton.disabled = !snapshot || chosenObject === undefined;
}

function reportFeeds<Frame>(frameSet: GPUCameraRigFrameSet<Frame>, target: typeof feeds): void {
  for (const [index, selection] of frameSet.cameras.entries()) {
    const offset =
      target === feeds
        ? `${CAMERAS[index].offsetMilliseconds >= 0 ? '+' : ''}${CAMERAS[index].offsetMilliseconds} ms clock`
        : '';
    const skew =
      'skewMicroseconds' in selection
        ? `${(Number(selection.skewMicroseconds) / 1000).toFixed(1)} ms`
        : '';
    target[index].timing.textContent = [selection.status.replaceAll('-', ' '), skew, offset]
      .filter(Boolean)
      .join(' · ');
  }
}

function showCalibration(estimates: CameraEstimate[]): void {
  const table = element('calibration');
  const position = (values: Position) => values.map(value => value.toFixed(2)).join(', ');
  for (const [index, estimate] of estimates.entries()) {
    const row = document.createElement('tr');
    for (const field of [
      estimate.camera.name,
      position(CAMERAS[index].origin),
      position(estimate.camera.origin),
      `${(estimate.translationErrorMeters * 100).toFixed(2)} cm`,
      `${estimate.rotationErrorDegrees.toFixed(2)}°`,
      `${estimate.initialResidualMeters.toFixed(4)} → ${estimate.residualMeters.toFixed(4)}`
    ]) {
      const cell = document.createElement('td');
      cell.textContent = field;
      row.append(cell);
    }
    table.append(row);
  }
}

function showTracks(): void {
  const list = element('tracks');
  if (!snapshot) {
    list.replaceChildren();
    return;
  }
  const tracks = snapshot.tracks;
  if (!tracks.some(track => track.id === chosenObject)) chosenObject = tracks[0]?.id;
  // Preserve keyboard focus by updating row buttons keyed by contributor-owned global ID.
  for (const child of Array.from(list.children)) {
    if (
      child instanceof HTMLButtonElement &&
      !tracks.some(track => String(track.id) === child.dataset['object'])
    )
      child.remove();
  }
  for (const track of tracks) {
    let button = list.querySelector<HTMLButtonElement>(`[data-object="${track.id}"]`);
    if (!button) {
      button = document.createElement('button');
      button.type = 'button';
      button.dataset['object'] = String(track.id);
      button.addEventListener('click', () => {
        chosenObject = track.id;
        showTracks();
        updateButtons();
      });
      list.append(button);
    }
    button.setAttribute('aria-pressed', String(chosenObject === track.id));
    const seen = CAMERAS.filter(
      (_, index) => track.views[index] === GPU_MULTI_CAMERA_VISIBILITY.observed
    ).map(camera => camera.name);
    const cameras = seen.length ? seen.join(', ') : `retained for ${track.missedFrames} frames`;
    button.textContent = `Cart ${track.id} · ${cameras}`;
  }
  element('separation').textContent =
    snapshot.centreDistance === null
      ? 'Two current cart centres required for a distance'
      : `Centre separation ${snapshot.centreDistance.toFixed(2)} m`;
}

function drawReplay(): void {
  if (!replay || !display || !snapshot) return;
  const tracks = snapshot.tracks;
  const current = snapshot;
  const trails = tracks.flatMap(track =>
    trackTrailSegments(history.samples(track.id, current).slice(-28)).map(positions => ({
      id: track.id,
      positions
    }))
  );
  const mapMode = Number(mapLayer.value);
  display.drawOverview(
    mapMode,
    Number(sensorLayer.value),
    replay.cameras,
    tracks,
    trails,
    route?.cells ?? [],
    goal
  );
  const key = [
    [
      ['Free', '#337780'],
      ['Blocked', '#b17065']
    ],
    [
      ['Floor', '#1f5263'],
      ['Structure / cart', '#be804b']
    ],
    [
      ['One camera', '#214757'],
      ['Four cameras', '#47bde5']
    ]
  ][mapMode];
  [element('legend-primary'), element('legend-secondary')].forEach((entry, index) => {
    entry.querySelector('span')!.textContent = key[index][0];
    entry.querySelector('i')!.style.backgroundColor = key[index][1];
  });
  const routeStatus = route?.status;
  const labels = {
    'map-incomplete': 'Map incomplete · route unavailable',
    'map-unavailable': 'Waiting for the first certified map',
    'iteration-limit': 'Route budget exhausted',
    unreachable: 'No route through surveyed free cells'
  };
  element('route-status').textContent =
    routeStatus === 'found' && route
      ? `${route.cells.length} route cells · map f${snapshot.mapFrame + 1}`
      : labels[routeStatus === 'found' || !routeStatus ? 'map-unavailable' : routeStatus];
  dirtyDisplay = false;
}

async function advanceReplay(): Promise<void> {
  if (!replay) return;
  if (shouldReset || nextFrame === FRAME_COUNT) {
    replay.reset();
    history.clear();
    snapshot = undefined;
    queryResult.textContent = 'Choose a feed or a cart.';
    route = undefined;
    nextFrame = 0;
    shouldReset = false;
  }
  const frame = nextFrame++;
  const result = await replay.step(frame);
  if (disposed) return;
  latestFrame = frame;
  snapshot = result;
  route = result.route ?? route;
  history.push(result);
  reportFeeds(result.selection, feeds);
  element('frame').textContent = `Frame ${frame + 1} / ${FRAME_COUNT}`;
  showTracks();
  updateButtons();
  if (!suspended && !liveModeEnabled) drawReplay();
}

function scheduleQuery(
  action: (pipeline: ReplayPipeline, presented: RigSnapshot) => Promise<void>
): void {
  if (!replay || !snapshot) return;
  const pipeline = replay;
  const presented = snapshot;
  playing = false;
  pending = () => action(pipeline, presented);
  updateButtons();
}

locateButton.addEventListener('click', () => {
  const point = chosenPixel;
  const viewB = destination.value;
  if (!point) return;
  scheduleQuery(async (pipeline, presented) => {
    const location = await rigQuery(pipeline, presented, history).dispatch({
      name: 'locateInView',
      arguments: {point, viewB}
    });
    const projectedPoint = location.value.point;
    queryResult.textContent = location.status.inputIncomplete
      ? 'Both cameras need fresh depth and valid calibration.'
      : `${viewB} · ${location.value.visibility}${projectedPoint ? ` at (${projectedPoint.x.toFixed(1)}, ${projectedPoint.y.toFixed(1)})` : ''}`;
  });
});

countButton.addEventListener('click', () =>
  scheduleQuery(async (pipeline, presented) => {
    const answer = await rigQuery(pipeline, presented, history).dispatch({
      name: 'count',
      arguments: {class: CLASS_NAME}
    });
    queryResult.textContent = `${answer.value} retained global cart tracks${answer.status.complete ? '' : ' · association incomplete'}`;
  })
);

trackButton.addEventListener('click', () => {
  const object = chosenObject;
  if (object === undefined) return;
  scheduleQuery(async (pipeline, presented) => {
    const answer = await rigQuery(pipeline, presented, history).dispatch({
      name: 'track',
      arguments: {object}
    });
    const samples = answer.value.samples;
    const last = samples.at(-1);
    queryResult.textContent = last?.position
      ? `Cart ${object} · ${samples.length} samples · ${last.visibility} at (${last.position.map(value => value.toFixed(2)).join(', ')}) m`
      : last
        ? `Cart ${object} · ${samples.length} samples · last sample ${last.visibility}`
        : 'No retained samples for that ID';
  });
});

playButton.addEventListener('click', () => {
  playing = !playing;
  updateButtons();
});
stepButton.addEventListener('click', () => {
  playing = false;
  shouldStep = true;
  updateButtons();
});
restartButton.addEventListener('click', () => {
  shouldReset = true;
  shouldStep = true;
});
mapLayer.addEventListener('change', () => {
  dirtyDisplay = true;
});
sensorLayer.addEventListener('change', () => {
  dirtyDisplay = true;
});

function stopLive(): void {
  sourceController?.abort();
  sourceController = undefined;
  liveDisplay?.destroy();
  liveDisplay = undefined;
  live?.destroy();
  live = undefined;
  presentedLive = undefined;
  liveLayer.value = '0';
  liveLayer.options[1].disabled = true;
  element('live-depth-label').textContent = 'RGB preview';
  for (const feed of liveFeeds) feed.timing.textContent = 'Waiting';
  updateButtons();
}

function selectMode(nextLiveMode: boolean): void {
  if (nextLiveMode === liveModeEnabled) return;
  liveModeEnabled = nextLiveMode;
  replayMode.setAttribute('aria-pressed', String(!nextLiveMode));
  liveMode.setAttribute('aria-pressed', String(nextLiveMode));
  replaySection.hidden = nextLiveMode;
  liveSection.hidden = !nextLiveMode;
  if (nextLiveMode) {
    pending = undefined;
    status.textContent = 'Live sources run locally in this browser.';
  } else {
    stopLive();
    status.textContent = replay
      ? 'Synthetic room · deterministic replay · exact sensor depth'
      : 'Initializing WebGPU…';
    dirtyDisplay = true;
  }
}

replayMode.addEventListener('click', () => selectMode(false));
liveMode.addEventListener('click', () => selectMode(true));
sourceKind.addEventListener('change', () => {
  const cameras = sourceKind.value === 'cameras';
  element('file-field').hidden = cameras;
  element('device-field').hidden = !cameras;
});

element<HTMLButtonElement>('enumerate').addEventListener('click', async () => {
  try {
    if (!navigator.mediaDevices) throw new Error('Camera access requires HTTPS or localhost');
    const access = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    try {
      const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(
        entry => entry.kind === 'videoinput'
      );
      deviceFields.replaceChildren(
        ...CAMERAS.map((_, index) => {
          const label = document.createElement('label');
          label.textContent = `Camera ${index + 1}`;
          const select = document.createElement('select');
          for (const [cameraIndex, camera] of cameras.entries()) {
            select.add(new Option(camera.label || `Camera ${cameraIndex + 1}`, camera.deviceId));
          }
          select.selectedIndex = index < cameras.length ? index : -1;
          label.append(select);
          return label;
        })
      );
      status.textContent = `Found ${cameras.length} input device${cameras.length === 1 ? '' : 's'}.`;
    } finally {
      access.getTracks().forEach(track => track.stop());
    }
  } catch (reason) {
    failure(reason);
  }
});

function mediaSources(): MediaSource[] {
  if (sourceKind.value === 'files') {
    return Array.from(element<HTMLInputElement>('files').files ?? [], file => ({
      kind: 'file',
      file
    }));
  }
  const ids = Array.from(deviceFields.querySelectorAll('select'), select => select.value);
  if (ids.length !== CAMERAS.length || new Set(ids).size !== ids.length || ids.some(id => !id)) {
    throw new Error('Choose four distinct camera devices');
  }
  return ids.map(id => ({kind: 'device', id}));
}

startButton.addEventListener('click', async () => {
  if (!device || sourceController) return;
  const controller = new AbortController();
  sourceController = controller;
  updateButtons();
  try {
    const sources = mediaSources();
    if (sources.length !== CAMERAS.length) throw new Error('Choose exactly four local video files');
    const url = element<HTMLInputElement>('weights').value.trim();
    const weightSource = url
      ? {
          url,
          sha256: element<HTMLInputElement>('digest').value.trim(),
          bytes: Number(element<HTMLInputElement>('bytes').value)
        }
      : undefined;
    const opened = await openLiveRig(device, sources, weightSource, controller.signal, message => {
      status.textContent = message;
    });
    if (controller.signal.aborted) {
      opened.destroy();
      return;
    }
    live = opened;
    liveDisplay = createLiveDisplay(
      device,
      liveFeeds.map(feed => feed.canvas),
      live.displayBuffers
    );
    liveLayer.options[1].disabled = !live.hasModel;
    status.textContent =
      live.sourceKind === 'file'
        ? 'Recorded files · shared media time · loop at the shortest file'
        : 'Connected cameras · alignment uses browser presentation timestamps';
  } catch (reason) {
    if (!controller.signal.aborted) {
      stopLive();
      failure(reason);
    }
  }
});

stopButton.addEventListener('click', () => {
  stopLive();
  status.textContent = 'Live sources stopped.';
});

function showLiveFrame(rig: LiveRig, frame: LiveFrame): void {
  if (frame.showDepth) {
    for (const [index, feed] of liveFeeds.entries()) {
      const source = frame.depthSources[index];
      if (!source) {
        feed.timing.textContent = 'No depth yet';
        continue;
      }
      const age = depthAgeFrames(source, rig.latestSourceFrame(index));
      feed.timing.textContent = `Source frame ${source.frameIndex + 1} · ${age} frame${age === 1 ? '' : 's'} old`;
    }
  } else {
    reportFeeds(frame.selection, liveFeeds);
  }
  element('live-depth-label').textContent = frame.showDepth
    ? 'MoGe-2 Small · per-camera source frames'
    : 'RGB preview';
}

function animate(now: number): void {
  if (suspended || disposed) return;
  animation = requestAnimationFrame(animate);
  if (liveModeEnabled) {
    if (!live || !liveDisplay || now < liveTime) return;
    liveTime = now + 1000 / 24;
    const rig = live;
    const display = liveDisplay;
    const reportFailure = (reason: unknown) => {
      if (live !== rig) return;
      stopLive();
      failure(reason);
    };
    try {
      if (presentedLive) showLiveFrame(rig, presentedLive);
      const showDepth = liveLayer.value === '1';
      void rig
        .step(now, showDepth, () => display.draw(showDepth))
        ?.then(frame => {
          if (live !== rig) return;
          presentedLive = frame;
          showLiveFrame(rig, frame);
        })
        .catch(reportFailure);
    } catch (reason) {
      reportFailure(reason);
    }
    return;
  }

  if (busy || !replay) return;
  let task: (() => Promise<void>) | undefined;
  if (pending) {
    task = pending;
    pending = undefined;
  } else if (routeRequested && latestFrame >= 0) {
    routeRequested = false;
    task = async () => {
      route = await replay!.planLatestMap();
      if (!suspended && !disposed && !liveModeEnabled) drawReplay();
    };
  } else if (shouldStep || (playing && now >= nextTime)) {
    shouldStep = false;
    nextTime = now + STEP_MILLISECONDS;
    task = advanceReplay;
  } else if (dirtyDisplay && snapshot) {
    drawReplay();
  }
  if (!task) return;
  busy = true;
  void task()
    .catch(reason => {
      playing = false;
      failure(reason);
      updateButtons();
    })
    .finally(() => {
      busy = false;
    });
}

async function startReplay(): Promise<void> {
  const canvas = element<HTMLCanvasElement>('map');
  const created = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas},
    onError: failure
  });
  if (!(created instanceof WebGPUDevice) || disposed) {
    created.destroy();
    if (!disposed) throw new Error('This example requires a WebGPU browser and adapter.');
    return;
  }
  device = created;
  updateButtons();
  const {pipeline, estimates} = await ReplayPipeline.createCalibrated(device);
  if (disposed) {
    pipeline.destroy();
    return;
  }
  replay = pipeline;
  try {
    showCalibration(estimates);
    display = new RigDisplay(
      device,
      replay,
      canvas,
      feeds.map(feed => feed.canvas),
      element<HTMLCanvasElement>('surface'),
      cell => {
        if (cell === goal) return;
        goal = cell;
        replay?.setGoal(cell);
        routeRequested = true;
      }
    );
  } catch (reason) {
    replay.destroy();
    replay = undefined;
    throw reason;
  }
  if (!liveModeEnabled)
    status.textContent = 'Synthetic room · deterministic replay · exact sensor depth';
  updateButtons();
}

window.addEventListener('pagehide', event => {
  if (disposed) return;
  cancelAnimationFrame(animation);
  if (event.persisted) {
    suspended = true;
    return;
  }
  disposed = true;
  stopLive();
  display?.destroy();
  replay?.destroy();
  device?.destroy();
});
window.addEventListener('pageshow', event => {
  if (!event.persisted || !suspended || disposed) return;
  suspended = false;
  dirtyDisplay = true;
  animation = requestAnimationFrame(animate);
});

animation = requestAnimationFrame(animate);
void startReplay().catch(failure);
