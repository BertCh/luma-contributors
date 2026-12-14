// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma} from '@luma.gl/core/api';
import {WebGPUDevice} from '@luma.gl/core/webgpu';
import {getOrbitCamera, getDefaultOrbit} from './lab-camera';
import {
  element,
  getAnalysisRasterSize,
  getRasterSize,
  listenToDivider,
  listenToOrbit,
  setUpParameters
} from './lab-controls';
import {LabDisplay, readLabWords} from './lab-display';
import {isLabLensId, LAB_LENS_IDS, LAB_LENSES, type LabLensId} from './lab-lenses';
import {
  createLabPipeline,
  getDefaultLabSettings,
  LAB_FALLBACK_RASTER_AXIS,
  LAB_MAXIMUM_RASTER_AXIS,
  type LabImage,
  type LabPipeline
} from './lab-pipeline';
import {
  createLabHoverProbe,
  getLabDeviceOptions,
  getProbeSources,
  getProbeValues,
  presentWithLabFallback,
  withLabValidation,
  type LabProbe
} from './lab-runtime';
import {LAB_FALSE_ORIGIN, makeMountainScene, type LabScene} from './lab-scene';
import {getWorkedReference, makeWorkedScene} from './lab-worked-example';

type StatusValues = Record<string, Record<string, number>>;

declare global {
  interface Window {
    splatAnalysisLab: {
      ready: Promise<void>;
      lensIds: string[];
      setLens: (id: string) => Promise<void>;
      getStatus: () => StatusValues;
      getProbe: (column: number, row: number) => Promise<LabProbe>;
      errors: string[];
    };
  }
}

const DEFAULT_DEVICE_MINIMUM_BINDING = 32 * 1024 * 1024;
const STATUS_LOSS = new Set([
  'overflow',
  'candidateOverflow',
  'precisionCullCount',
  'invalidCount',
  'invalidDepthCount',
  'unresolvedCount',
  'stationOverflow'
]);
const url = new URLSearchParams(window.location.search);
const requestedLens = url.get('lens') ?? '';
let lens: LabLensId = isLabLensId(requestedLens) ? requestedLens : 'ambiguity';
const splitNumber = Number(url.get('split') ?? 0.5);
let split = Number.isFinite(splitNumber) ? Math.min(1, Math.max(0, splitNumber)) : 0.5;
const sizeNumber = Number(url.get('size'));
const maximumAxis =
  sizeNumber > 0 && Number.isFinite(sizeNumber)
    ? Math.max(8, Math.min(LAB_MAXIMUM_RASTER_AXIS, Math.floor(sizeNumber)))
    : LAB_MAXIMUM_RASTER_AXIS;
let rasterAxisLimit = maximumAxis;
const requestedScene = url.get('scene');
const scenePicker = element<HTMLSelectElement>('scene');
const message = element('message');
const stage = element('stage');
const canvas = element<HTMLCanvasElement>('view');
const divider = element('divider');
const errors: string[] = [];
const latest: StatusValues = {};
const lensButtons = new Map<LabLensId, HTMLButtonElement>();
let scene = loadScene(requestedScene);
let settings = getDefaultLabSettings(scene);
let device: WebGPUDevice | undefined;
let display: LabDisplay | undefined;
let pipeline: LabPipeline | undefined;
let presentedScene: LabScene | undefined;
let presentedImage: LabImage | undefined;
let presentedOrbit = settings.orbit;
let queued = Promise.resolve();
let pendingFrame = false;
let pendingRedraw = false;
let fallbackReason = '';

function loadScene(value: string | null): LabScene {
  return value === 'worked'
    ? makeWorkedScene()
    : makeMountainScene(value === 'small' ? 'small' : 'default');
}

function reportError(reason: unknown): void {
  const description = reason instanceof Error ? reason.message : String(reason);
  if (errors.at(-1) !== description) errors.push(description);
  message.textContent = errors.join('\n');
  message.hidden = false;
  const badge = element('status-badge');
  badge.textContent = 'Error';
  badge.classList.add('loss');
}

window.addEventListener('error', event => reportError(event.error ?? event.message));
window.addEventListener('unhandledrejection', event => reportError(event.reason));

function enqueue<Result>(work: () => Promise<Result>): Promise<Result> {
  const result = queued.then(work);
  queued = result.then(() => undefined, reportError);
  return result;
}

function withValidation<Result>(
  native: GPUDevice,
  run: () => Result | Promise<Result>
): Promise<Result> {
  return withLabValidation(native, run, reportError);
}

function updateDivider(): void {
  const percentage = split * 100;
  divider.style.left = `${percentage}%`;
  divider.setAttribute('aria-valuenow', String(Math.round(percentage)));
  element('left-label').hidden = split < 0.08;
  element('right-label').hidden = split > 0.92;
}

function selectInterface(): void {
  scenePicker.value = scene.kind;
  const [east, north, up] = LAB_FALSE_ORIGIN.map(value => value.toLocaleString());
  element('scene-note').textContent =
    `${scene.opacities.length.toLocaleString()} synthetic, procedurally generated splats. ` +
    `East, north and up are local metric axes. The fictional false origin is ${east} m east, ${north} m north and ${up} m up.` +
    (scene.kind === 'small' ? fallbackReason : '');
  for (const [id, button] of lensButtons) button.setAttribute('aria-pressed', String(id === lens));
  element('right-label').textContent = LAB_LENSES[lens].name;
  element('lens-classes').textContent = LAB_LENSES[lens].classes;
  element('worked-panel').hidden = scene.kind !== 'worked';
  element('profile-panel').hidden = lens !== 'section';
  setUpParameters(scene, lens, settings, change => {
    Object.assign(settings, change);
    requestFrame();
  });
}

function renderLegend(image: LabImage): void {
  const bar = element('legend-bar');
  const labels = element('legend-labels');
  const special = image.kind === 'raster' && image.mode === 'viewshed';
  element('legend-title').textContent = special ? 'Ground visibility' : image.units;
  bar.hidden = special;
  labels.replaceChildren();
  if (special) {
    for (const [label, color] of [
      ['Visible', '#55b68d'],
      ['Occluded', '#914d40'],
      ['Outside camera', '#303d47'],
      ['Unresolved', '#9c7330']
    ]) {
      const item = document.createElement('span');
      item.className = 'category-item';
      item.style.setProperty('--category-color', color);
      item.append(document.createElement('i'), label);
      labels.append(item);
    }
    return;
  }
  const mode = image.mode;
  bar.className = `legend-bar ${mode}`;
  const names =
    mode === 'normals'
      ? ['East · red', 'North · green', 'Up · blue']
      : mode === 'rgb'
        ? image.kind === 'points'
          ? ['Scene colour', 'Amber · colour unavailable']
          : ['Water', 'Forest', 'Rock', 'Snow']
        : [...image.range.map(number => Number(number.toFixed(1)).toLocaleString())];
  if (mode === 'difference') names.splice(1, 0, '0');
  for (const name of names) {
    const label = document.createElement('span');
    label.textContent = name;
    labels.append(label);
  }
}

const OBSERVATION_STATUS: Partial<Record<LabLensId, string[]>> = {
  rgb: ['RGB'],
  expected: ['Depth'],
  median: ['Depth'],
  'first-surface': ['Depth'],
  difference: ['Depth'],
  ambiguity: ['Dispersion', 'Coverage']
};
const SHARED_STATUS = new Set(Object.values(OBSERVATION_STATUS).flat());
const STATUS_LABELS: Record<string, string> = {
  candidateOverflow: 'candidate loss',
  precisionCullCount: 'projection precision culls',
  invalidCount: 'invalid',
  invalidDepthCount: 'invalid depths',
  unresolvedCount: 'unresolved',
  flaggedCount: 'flagged',
  validCount: 'valid',
  visibleCount: 'visible',
  ambiguousCount: 'ambiguous',
  requiredCount: 'required',
  beamsFired: 'beams fired',
  firstReturnCount: 'first returns',
  noReturnCount: 'no returns'
};

function renderStatus(
  active: LabPipeline,
  activeLens: LabLensId,
  words: DataView
): Record<string, number> {
  const result: Record<string, number> = {};
  let word = 0;
  let incomplete = false;
  const list = element('status-data');
  const summary = element('status-summary');
  list.replaceChildren();
  summary.replaceChildren();
  for (const [name, status] of Object.entries(active.status)) {
    const record: Record<string, number> = {};
    for (const field of Object.keys(status)) {
      const value = words.getUint32(4 * word++, true);
      record[field] = value;
      incomplete ||= field === 'complete' ? value === 0 : STATUS_LOSS.has(field) && value !== 0;
    }
    const capacity = active.capacities[name];
    if (capacity !== undefined) record['capacity'] = capacity;
    if (name === 'LiDAR') {
      record['beamsFired'] = capacity;
      record['noReturnCount'] = capacity - record['firstReturnCount'];
    }
    for (const [field, value] of Object.entries(record)) result[`${name}.${field}`] = value;
    const group = document.createElement('div');
    const title = document.createElement('dt');
    title.textContent = name;
    const entries = document.createElement('dd');
    entries.textContent = Object.entries(record)
      .map(([field, value]) => `${field} ${value.toLocaleString()}`)
      .join(' · ');
    group.append(title, entries);
    list.append(group);
    if (
      name === 'orbit-frame' ||
      (OBSERVATION_STATUS[activeLens]?.includes(name) ?? !SHARED_STATUS.has(name))
    ) {
      const compact = document.createElement('div');
      const label = document.createElement('dt');
      label.textContent = name === 'orbit-frame' ? 'Orbit frame' : name.replace('-frame', ' frame');
      const details = document.createElement('dd');
      const pairs = capacity !== undefined && name !== 'LiDAR';
      const fields = Object.entries(record)
        .filter(([field]) => field !== 'capacity' && (!pairs || field !== 'count'))
        .map(([field, value]) => {
          const description = STATUS_LABELS[field] ?? field;
          return `${value.toLocaleString()} ${description}`;
        });
      if (pairs)
        fields.unshift(`${record['count'].toLocaleString()} / ${capacity.toLocaleString()} pairs`);
      details.textContent = fields.join(' · ');
      compact.append(label, details);
      summary.append(compact);
    }
  }
  const badge = element('status-badge');
  badge.textContent = incomplete ? 'Incomplete' : 'Complete';
  badge.classList.toggle('loss', incomplete);
  return result;
}

function renderWorked(probe: LabProbe): void {
  const values = element('worked-values');
  values.replaceChildren();
  const reference = getWorkedReference();
  for (const [field, label] of [
    ['expected', 'Expected depth'],
    ['median', 'Median depth'],
    ['opacity', 'Accumulated opacity'],
    ['dispersion', 'Depth standard deviation']
  ] as const) {
    const print = (value: number | null) => {
      if (value === null) return 'No sample';
      return field === 'opacity'
        ? `${(Math.round(value * 1000) / 10).toFixed(1)}%`
        : `${value.toFixed(2)} m`;
    };
    const row = document.createElement('tr');
    for (const text of [label, print(reference[field]), print(probe[field])]) {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.append(cell);
    }
    values.append(row);
  }
}

function renderProfile(active: LabPipeline, data: DataView, start: number): void {
  const profile = active.profile;
  if (!profile) return;
  const chart = element<HTMLCanvasElement>('profile-chart');
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  chart.width = Math.round(width * ratio);
  chart.height = Math.round(height * ratio);
  const context = chart.getContext('2d');
  if (!context) return;
  context.scale(ratio, ratio);
  const left = 55;
  const right = 15;
  const top = 13;
  const bottom = 23;
  const [minimum, maximum] = profile.elevationRange;
  const count = profile.elevations.length;
  context.font = '11px system-ui';
  context.fillStyle = '#b5c3c0';
  context.strokeStyle = '#3e4c51';
  context.beginPath();
  for (const fraction of [0, 0.5, 1]) {
    const y = top + fraction * (height - top - bottom);
    context.moveTo(left, y);
    context.lineTo(width - right, y);
    context.fillText(`${Math.round(maximum - fraction * (maximum - minimum))} m`, 2, y + 4);
  }
  context.stroke();
  context.fillText('0 m', left, height - 5);
  const label = `${profile.distance} m along line`;
  context.fillText(label, width - right - context.measureText(label).width, height - 5);
  context.strokeStyle = '#aee2b9';
  context.lineWidth = 2;
  context.beginPath();
  let previous = false;
  for (let index = 0; index < count; index++) {
    const code = data.getUint32(4 * (start + count + index), true);
    const elevation = data.getFloat32(4 * (start + index), true);
    if (code === 0 && Number.isFinite(elevation)) {
      const x = left + (index / (count - 1)) * (width - right - left);
      const y = top + ((maximum - elevation) / (maximum - minimum)) * (height - bottom - top);
      if (previous) context.lineTo(x, y);
      else context.moveTo(x, y);
      previous = true;
    } else {
      previous = false;
    }
  }
  context.stroke();
}

async function present(): Promise<void> {
  if (!device || !display) throw new Error('The lab needs a WebGPU device to present this scene.');
  const native = device.handle;
  const renderer = display;
  const gpuDevice = device;
  const activeScene = scene;
  const activeLens = lens;
  const activeSettings = {...settings};
  const activeGroup = LAB_LENSES[activeLens].group;
  const maximumTexture = native.limits.maxTextureDimension2D;
  const unscaledWidth = Math.max(1, Math.round(canvas.clientWidth * window.devicePixelRatio));
  const unscaledHeight = Math.max(1, Math.round(canvas.clientHeight * window.devicePixelRatio));
  const presentationSize = getRasterSize(
    {width: unscaledWidth, height: unscaledHeight},
    maximumTexture
  );
  const size = getAnalysisRasterSize(
    presentationSize,
    rasterAxisLimit,
    Math.min(native.limits.maxStorageBufferBindingSize, native.limits.maxBufferSize)
  );
  if (canvas.width !== presentationSize.width) canvas.width = presentationSize.width;
  if (canvas.height !== presentationSize.height) canvas.height = presentationSize.height;
  const rebuild =
    !pipeline ||
    presentedScene !== activeScene ||
    pipeline.group !== activeGroup ||
    pipeline.size.width !== size.width ||
    pipeline.size.height !== size.height;
  const result = await withValidation(native, async () => {
    if (rebuild) {
      pipeline?.destroy();
      pipeline = undefined;
      pipeline = createLabPipeline(gpuDevice, activeScene, size, activeGroup);
    }
    const active = pipeline;
    const rgb = active?.images.rgb;
    const product = active?.images[activeLens];
    if (!active || rgb?.kind !== 'raster' || !product)
      throw new Error(`Missing lab product ${activeLens}.`);
    active.run(activeSettings);
    const camera = getOrbitCamera(activeScene, size, activeSettings.orbit);
    const orbitDepth =
      activeLens === 'expected' || activeLens === 'median' || activeLens === 'first-surface';
    const distance = activeSettings.orbit.distance;
    let image: LabImage =
      orbitDepth && activeScene.kind !== 'worked'
        ? {...product, range: [0.6 * distance, 1.36 * distance]}
        : product;
    if (product.kind === 'points' && product.mode === 'range') {
      image = {...product, range: [activeSettings.lidarMinimumRange, product.range[1]]};
    }
    renderer.draw(active, rgb, image, camera, split);
    const statusSources = Object.values(active.status).flatMap(status =>
      Object.values(status).map(view => ({view}))
    );
    const worked =
      activeScene.kind === 'worked'
        ? getProbeSources(active, Math.floor(size.width / 2), Math.floor(size.height / 2))
        : [];
    const profileSources = active.profile
      ? [
          {view: active.profile.elevations, length: active.profile.elevations.length},
          {view: active.profile.rowStatus, length: active.profile.rowStatus.length}
        ]
      : [];
    const data = await readLabWords(native, active, [
      ...statusSources,
      ...worked,
      ...profileSources
    ]);
    return {active, data, image, statusCount: statusSources.length, workedCount: worked.length};
  });
  const {active, data, image, statusCount, workedCount} = result;
  latest[activeLens] = renderStatus(active, activeLens, data);
  renderLegend(image);
  if (workedCount) renderWorked(getProbeValues(data, statusCount));
  renderProfile(active, data, statusCount + workedCount);
  presentedScene = activeScene;
  presentedImage = image;
  presentedOrbit = activeSettings.orbit;
  canvas.dataset['rasterWidth'] = String(size.width);
  canvas.dataset['rasterHeight'] = String(size.height);
  hoverProbe.refresh();
}

function requestFrame(): void {
  if (pendingFrame || !device) return;
  pendingFrame = true;
  requestAnimationFrame(() => {
    void enqueue(async () => {
      pendingFrame = false;
      await present();
    });
  });
}

function redraw(): void {
  if (pendingRedraw) return;
  pendingRedraw = true;
  void enqueue(async () => {
    pendingRedraw = false;
    const active = pipeline;
    const rgb = active?.images.rgb;
    const image = presentedImage;
    if (!active || !image || rgb?.kind !== 'raster' || !display || !device || !presentedScene)
      return;
    const camera = getOrbitCamera(presentedScene, active.size, presentedOrbit);
    await withValidation(device.handle, () => display?.draw(active, rgb, image, camera, split));
  });
}

function setLens(id: string): Promise<void> {
  return enqueue(async () => {
    if (!isLabLensId(id)) throw new Error(`Unknown splat lab lens: ${id}.`);
    lens = id;
    selectInterface();
    await present();
  });
}

function getProbe(column: number, row: number): Promise<LabProbe> {
  return enqueue(async () => {
    const active = pipeline;
    const native = device?.handle;
    if (!active || !native) throw new Error('No lab frame is available to probe.');
    if (
      !Number.isInteger(column) ||
      !Number.isInteger(row) ||
      column < 0 ||
      row < 0 ||
      column >= active.size.width ||
      row >= active.size.height
    ) {
      throw new Error(
        `Probe pixel is outside the ${active.size.width} × ${active.size.height} orbit raster.`
      );
    }
    const data = await withValidation(native, () =>
      readLabWords(native, active, getProbeSources(active, column, row))
    );
    return getProbeValues(data);
  });
}

const hoverProbe = createLabHoverProbe(
  ([fractionX, fractionY]) =>
    enqueue(async () => {
      const active = pipeline;
      const native = device?.handle;
      if (!active || !native || fractionX < 0 || fractionX >= 1 || fractionY < 0 || fractionY >= 1)
        return;
      if (
        fractionX >= split &&
        ((presentedImage?.kind === 'raster' && presentedImage.map) ||
          (presentedImage?.kind === 'points' && presentedImage.mode === 'range'))
      )
        return;
      const column = Math.floor(fractionX * active.size.width);
      const row = Math.floor(fractionY * active.size.height);
      const data = await withValidation(native, () =>
        readLabWords(native, active, getProbeSources(active, column, row))
      );
      return {column, row, probe: getProbeValues(data)};
    }),
  result => {
    const readout = element('probe-values');
    if (!result) {
      readout.textContent = 'Hover over the orbit image to sample depth, opacity and dispersion.';
      return;
    }
    const {column, row, probe} = result;
    const metres = (value: number | null) => (value === null ? '—' : `${value.toFixed(2)} m`);
    const opacity = `${(100 * probe.opacity).toFixed(1)}%${probe.opacityValid ? '' : ' (coverage invalid)'}`;
    readout.textContent =
      `Pixel ${column}, ${row} · Expected ${metres(probe.expected)} · ` +
      `Median ${metres(probe.median)} · Opacity ${opacity} · Dispersion ${metres(probe.dispersion)}`;
  },
  reportError
);

function initControls(): void {
  for (const [id, description] of Object.entries(LAB_LENSES)) {
    if (!isLabLensId(id)) continue;
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.type = 'button';
    button.title = description.classes;
    const title = document.createElement('strong');
    title.textContent = description.name;
    const detail = document.createElement('span');
    detail.textContent = description.summary;
    button.append(title, detail);
    button.addEventListener('click', () => {
      void setLens(id);
    });
    lensButtons.set(id, button);
    item.append(button);
    element('lens-list').append(item);
  }
  scenePicker.addEventListener('change', () => {
    const value = scenePicker.value;
    void enqueue(async () => {
      scene = loadScene(value);
      settings = getDefaultLabSettings(scene);
      selectInterface();
      await present();
    });
  });
  element('reset-orbit').addEventListener('click', () => {
    settings.orbit = getDefaultOrbit(scene);
    requestFrame();
  });
  listenToOrbit(
    canvas,
    () => settings.orbit,
    orbit => {
      settings.orbit = orbit;
      requestFrame();
    },
    () => scene,
    (fractionX, fractionY) => hoverProbe.move([fractionX, fractionY])
  );
  canvas.addEventListener('pointerleave', () => hoverProbe.move());
  canvas.addEventListener('pointerdown', () => hoverProbe.move());
  listenToDivider(
    divider,
    stage,
    () => split,
    position => {
      split = Math.min(1, Math.max(0, position));
      updateDivider();
      redraw();
      hoverProbe.refresh();
    }
  );
  const resize = new ResizeObserver(requestFrame);
  resize.observe(stage);
  window.addEventListener('resize', requestFrame);
  window.addEventListener('pagehide', event => {
    if (event.persisted) return;
    resize.disconnect();
    hoverProbe.move();
    display?.destroy();
    pipeline?.destroy();
    device?.destroy();
  });
  selectInterface();
  updateDivider();
}

const ready = enqueue(async () => {
  initControls();
  if (!navigator.gpu)
    throw new Error('WebGPU is unavailable. Open the lab in a WebGPU-enabled browser.');
  const created = await luma
    .createDevice(getLabDeviceOptions(url.has('debug'), reportError))
    .catch(reason => {
      throw new Error(
        `WebGPU device creation failed. ${reason instanceof Error ? reason.message : String(reason)}`,
        {cause: reason}
      );
    });
  if (!(created instanceof WebGPUDevice)) throw new Error('A WebGPU device could not be created.');
  created.handle.addEventListener('uncapturederror', event => reportError(event.error.message));
  void created.handle.lost.then(info => {
    if (info.reason !== 'destroyed') reportError(`WebGPU device lost: ${info.message}`);
  });
  const selectFallback = (reason: string) => {
    fallbackReason = reason;
    scene = makeMountainScene('small');
    settings = getDefaultLabSettings(scene);
    selectInterface();
  };
  if (
    scene.kind === 'default' &&
    created.handle.limits.maxStorageBufferBindingSize < DEFAULT_DEVICE_MINIMUM_BINDING
  ) {
    selectFallback(' The small mountain was selected for this device’s buffer capacity.');
  }
  display = await withValidation(created.handle, () => new LabDisplay(created.handle, canvas));
  device = created;
  await presentWithLabFallback(
    present,
    scene.kind === 'default'
      ? error => {
          reportError(error);
          rasterAxisLimit = Math.min(rasterAxisLimit, LAB_FALLBACK_RASTER_AXIS);
          selectFallback(
            ' The small mountain and a lower raster cap were selected after the full scene exceeded device memory.'
          );
        }
      : undefined
  );
});

window.splatAnalysisLab = {
  ready,
  lensIds: [...LAB_LENS_IDS],
  setLens,
  getStatus: () => structuredClone(latest),
  getProbe,
  errors
};
