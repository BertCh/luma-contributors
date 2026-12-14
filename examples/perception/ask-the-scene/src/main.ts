// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import './style.css';
import {luma, type Device} from '@luma.gl/core/api';
import {webgpuAdapter, WebGPUDevice} from '@luma.gl/core/webgpu';
import type {SpatialPerceptionToolCall} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createInspector, showMolmoReference} from './inspector';
import {addSyntheticInput, runScene, type SceneRun} from './pipeline';
import type {QueryExecution} from './query';
import {makeSceneView, type SceneHighlight} from './scene-view';

function element<ElementType extends HTMLElement>(id: string): ElementType {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Missing element ${id}.`);
  return node as ElementType;
}

const canvas = element<HTMLCanvasElement>('scene-canvas');
const summary = element('scene-summary');
const source = element('source-indicator');
const status = element('operation-message');
const queryKind = element<HTMLSelectElement>('query-kind');
const queryClass = element<HTMLSelectElement>('query-class');
const firstObject = element<HTMLSelectElement>('first-object');
const secondObject = element<HTMLSelectElement>('second-object');
const queryText = element<HTMLInputElement>('query-text');
const querySubmit = element<HTMLButtonElement>('submit-query');
const answerValue = element('answer-value');
const answerDetail = element('answer-detail');
const photoFile = element<HTMLInputElement>('photo-file');
const manifestFile = element<HTMLInputElement>('manifest-file');
const photoSubmit = element<HTMLButtonElement>('submit-photo');
const cancelPhoto = element<HTMLButtonElement>('cancel-photo');
const replay = element<HTMLButtonElement>('replay-room');
const showCloud = element<HTMLInputElement>('show-cloud');
const showBoxes = element<HTMLInputElement>('show-boxes');
const referenceFile = element<HTMLInputElement>('reference-file');
const referenceResult = element('reference-result');

const updateInspector = createInspector({
  list: element('stage-list'),
  summary: element('record-summary'),
  details: element<HTMLDetailsElement>('record-details'),
  selector: element<HTMLSelectElement>('stage-select'),
  graphText: element('stage-detail')
});

let device: Device | undefined;
let view: ReturnType<typeof makeSceneView> | undefined;
let current: SceneRun | undefined;
let activePhoto: AbortController | undefined;
let highlight: SceneHighlight = {objectIds: []};
let busy = false;
let queryBusy = false;
let disposed = false;
let referenceRevision = 0;

function resetReference(): void {
  referenceRevision++;
  referenceFile.value = '';
  referenceResult.replaceChildren();
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function setOptions(
  select: HTMLSelectElement,
  items: readonly (readonly [string, string])[]
): void {
  select.replaceChildren(...items.map(([value, name]) => new Option(name, value)));
}

function updateControls(): void {
  const kind = queryKind.value;
  const pair = kind === 'relate' || kind === 'measure';
  const text = kind === 'text';
  element('class-fields').hidden = pair || text;
  element('pair-fields').hidden = !pair;
  element('text-fields').hidden = !text;
  const invalidPair =
    firstObject.options.length === 0 ||
    (kind === 'relate' && firstObject.value === secondObject.value);
  querySubmit.disabled =
    !current ||
    busy ||
    queryBusy ||
    (pair ? invalidPair : text ? queryText.value.trim().length === 0 : !queryClass.value);
  photoSubmit.disabled = !device || busy || queryBusy;
  replay.disabled = !device || busy || queryBusy;
  cancelPhoto.hidden = !activePhoto;
}

function draw(): void {
  if (current) view?.show(current, highlight, showCloud.checked, showBoxes.checked);
}

function present(scene: SceneRun): void {
  const previous = current;
  current = scene;
  resetReference();
  highlight = {objectIds: []};
  source.textContent =
    scene.input.kind === 'synthetic' ? 'Synthetic room' : 'Photo · learned point map';
  summary.textContent = `${scene.input.size.width} × ${scene.input.size.height} · ${scene.boxes.length} fitted boxes`;
  const search = [...queryKind.options].find(option => option.value === 'text');
  if (scene.input.hasTextSearch && !search)
    queryKind.add(new Option('Find by text · TinyCLIP', 'text'));
  if (!scene.input.hasTextSearch && search) search.remove();

  setOptions(
    queryClass,
    Object.values(scene.input.classes).map(name => [name, name])
  );
  if (scene.input.kind === 'synthetic') queryClass.value = 'Chair';
  const objects = scene.boxes.map(
    box =>
      [
        String(box.objectId),
        scene.input.nameObject(box.objectId, scene.input.classes[box.classId])
      ] as const
  );
  setOptions(firstObject, objects);
  setOptions(secondObject, objects);
  if (objects.length > 1) secondObject.selectedIndex = 1;

  queryKind.value = 'count';
  answerValue.textContent = 'Choose a query to inspect this scene.';
  answerDetail.textContent = scene.relationComplete
    ? ''
    : 'The recorded scene has incomplete box or relation coverage.';
  view?.reset(scene);
  draw();
  updateInspector(scene, highlight);
  // Deck has seen the new attributes. Keep the previous buffers through its next scheduled redraw.
  if (previous) requestAnimationFrame(() => previous.destroy());
}

function getCall(): SpatialPerceptionToolCall {
  const className = queryClass.value;
  const first = Number(firstObject.value);
  const second = Number(secondObject.value);
  switch (queryKind.value) {
    case 'text':
      return {name: 'findObjects', arguments: {text: queryText.value.trim()}};
    case 'findObjects':
      return {name: 'findObjects', arguments: {class: className}};
    case 'measure':
      return {
        name: 'measure',
        arguments: {
          a: {kind: 'object', objectId: first},
          b: {kind: 'object', objectId: second}
        }
      };
    case 'relate':
      return {name: 'relate', arguments: {a: first, b: second}};
    default:
      return {name: 'count', arguments: {class: className}};
  }
}

function showAnswer(scene: SceneRun, execution: QueryExecution): void {
  const {call, answer} = execution;
  const sceneName = (id: number, className?: string) => scene.input.nameObject(id, className);
  highlight = {objectIds: []};
  let note = '';
  switch (answer.name) {
    case 'count': {
      const className = call.name === 'count' ? call.arguments.class.toLowerCase() : 'class';
      answerValue.textContent = `${answer.value} observed ${className} ${answer.value === 1 ? 'instance' : 'instances'}`;
      break;
    }
    case 'findObjects': {
      const {objects} = answer.value;
      highlight = {objectIds: objects.map(object => object.objectId)};
      answerValue.textContent =
        objects.map(object => sceneName(object.objectId, object.className)).join(', ') ||
        'No matching observed objects.';
      note = objects
        .filter(object => object.geometryStatus && object.geometryStatus !== 'ok')
        .map(
          object =>
            `${sceneName(object.objectId, object.className)} · ${object.geometryStatus?.replaceAll('-', ' ')}`
        )
        .join(' · ');
      break;
    }
    case 'measure':
    case 'relate': {
      const pair =
        call.name === 'relate'
          ? ([call.arguments.a, call.arguments.b] as const)
          : call.name === 'measure' &&
              call.arguments.a.kind === 'object' &&
              call.arguments.b.kind === 'object'
            ? ([call.arguments.a.objectId, call.arguments.b.objectId] as const)
            : undefined;
      const distance = answer.value.distanceMeters;
      if (pair && distance !== null)
        highlight = {
          objectIds: pair,
          pair: pair[0] === pair[1] ? undefined : pair
        };
      answerValue.textContent =
        distance === null ? 'Clearance unavailable.' : `${distance.toFixed(3)} m box clearance`;
      if (answer.name === 'relate') note = answer.value.relations.join(' · ');
      break;
    }
    default:
      answerValue.textContent = `Received ${call.name} answer.`;
  }
  const statusNote = answer.status.complete === 0 ? 'Partial evidence.' : '';
  const approximationNote = answer.status.approximation === 1 ? 'Estimated geometry.' : '';
  answerDetail.textContent = [note, statusNote, approximationNote].filter(Boolean).join(' · ');
  draw();
  updateInspector(scene, highlight, execution);
}

async function runQuery(): Promise<void> {
  if (!current || busy || queryBusy || querySubmit.disabled) return;
  const scene = current;
  const call = getCall();
  queryBusy = true;
  updateControls();
  try {
    const execution = await scene.query.dispatchRecorded(call);
    if (!disposed && current === scene) showAnswer(scene, execution);
  } catch (error) {
    answerValue.textContent = errorText(error);
    answerDetail.textContent = '';
  } finally {
    queryBusy = false;
    updateControls();
  }
}

async function replaceScene(build: () => Promise<SceneRun>): Promise<void> {
  if (busy || queryBusy || disposed) return;
  busy = true;
  updateControls();
  try {
    const scene = await build();
    if (disposed || !device || activePhoto?.signal.aborted) scene.destroy();
    else {
      present(scene);
      status.textContent = '';
    }
  } catch (error) {
    if (disposed || !device) return;
    status.textContent = activePhoto?.signal.aborted ? 'Photo load cancelled.' : errorText(error);
    if (!current) summary.textContent = 'Scene unavailable.';
  } finally {
    busy = false;
    activePhoto = undefined;
    updateControls();
  }
}

function replayRoom() {
  const target = device;
  if (!target) return;
  status.textContent = 'Rendering procedural room…';
  void replaceScene(() => runScene(target, addSyntheticInput));
}

element('query-form').addEventListener('submit', event => {
  event.preventDefault();
  void runQuery();
});
queryKind.addEventListener('change', updateControls);
firstObject.addEventListener('change', updateControls);
secondObject.addEventListener('change', updateControls);
queryText.addEventListener('input', updateControls);
showCloud.addEventListener('change', draw);
showBoxes.addEventListener('change', draw);
element('reset-view').addEventListener('click', () => view?.reset(current));
replay.addEventListener('click', replayRoom);
cancelPhoto.addEventListener('click', () => activePhoto?.abort());
element('photo-form').addEventListener('submit', event => {
  event.preventDefault();
  const target = device;
  const photograph = photoFile.files?.[0];
  const manifest = manifestFile.files?.[0];
  if (!target || !photograph || !manifest || busy || queryBusy) return;
  const controller = new AbortController();
  activePhoto = controller;
  status.textContent = 'Loading caller-supplied checkpoints…';
  void replaceScene(async () => {
    const [{addPhotoInput, decodePhoto}, {loadPhotoWeights}] = await Promise.all([
      import('./photo'),
      import('./photo-weights')
    ]);
    controller.signal.throwIfAborted();
    const photo = await decodePhoto(photograph, controller.signal);
    try {
      const weights = await loadPhotoWeights(manifest, target.limits, {
        signal: controller.signal,
        onProgress: progress => {
          status.textContent = `Loading ${progress.modelId} · ${Math.floor((100 * progress.loadedBytes) / progress.totalBytes)}%`;
        }
      });
      controller.signal.throwIfAborted();
      cancelPhoto.hidden = true;
      status.textContent = 'Running GPU inference and fitting boxes…';
      return await runScene(target, buffers =>
        addPhotoInput(buffers, photo, weights, controller.signal)
      );
    } finally {
      photo.bitmap.close();
    }
  });
});
referenceFile.addEventListener('change', () => {
  const revision = ++referenceRevision;
  const file = referenceFile.files?.[0];
  referenceResult.replaceChildren();
  if (!file) return;
  const result = document.createElement('div');
  referenceResult.append(result);
  void showMolmoReference(file, result).catch(error => {
    if (revision === referenceRevision) result.textContent = errorText(error);
  });
});
window.addEventListener('pagehide', event => {
  if (event.persisted) return;
  disposed = true;
  activePhoto?.abort();
  view?.finalize();
  current?.destroy();
  device?.destroy();
});

async function start(): Promise<void> {
  try {
    if (!navigator.gpu) throw new Error('WebGPU is required to run this example.');
    const target = await luma.createDevice({
      type: 'webgpu',
      adapters: [webgpuAdapter],
      createCanvasContext: {canvas},
      onError: error => {
        status.textContent = errorText(error);
      }
    });
    if (disposed) {
      target.destroy();
      return;
    }
    if (!(target instanceof WebGPUDevice)) {
      target.destroy();
      throw new Error('Could not create a WebGPU device.');
    }
    device = target;
    void target.lost.then(loss => {
      if (disposed || device !== target) return;
      device = undefined;
      view?.finalize();
      view = undefined;
      current?.destroy();
      current = undefined;
      activePhoto?.abort();
      summary.textContent = 'WebGPU device lost.';
      status.textContent = loss.message || 'Reload to start a new WebGPU session.';
      updateControls();
    });
    view = makeSceneView(target, canvas);
    await replaceScene(() => runScene(target, addSyntheticInput));
    await runQuery();
  } catch (error) {
    status.textContent = errorText(error);
    summary.textContent = 'WebGPU initialization failed.';
  } finally {
    updateControls();
  }
}

updateControls();
void start();
