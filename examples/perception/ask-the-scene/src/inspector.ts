// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {loadMolmoReferenceAnswer} from '../../molmo-reference/src/index';
import type {SceneRun} from './pipeline';
import type {QueryExecution} from './query';
import {PREVIEW_HEIGHT, PREVIEW_NAMES, PREVIEW_WIDTH} from './presentation-buffers';
import {getBoxEdges, type SceneHighlight} from './scene-view';

type Stage = {
  name: string;
  prefixes: readonly string[];
  capture?: string;
  overlay?: 'boxes' | 'relations' | 'detections' | 'embeddings';
  query?: boolean;
};

export function createInspector({
  list,
  summary,
  details,
  selector,
  graphText
}: {
  list: HTMLElement;
  summary: HTMLElement;
  details: HTMLDetailsElement;
  selector: HTMLSelectElement;
  graphText: HTMLElement;
}) {
  return (scene: SceneRun, highlight: SceneHighlight, execution?: QueryExecution) => {
    const selected = Number(selector.value) || 0;
    const stage = (index: number, prefixes: string[]): Stage => ({
      name: PREVIEW_NAMES[index],
      prefixes,
      capture: `preview-${index}`
    });
    const photo = scene.input.kind === 'photo';
    const stages: Stage[] = [
      stage(0, [photo ? 'photo-rgb-bands' : 'ask-the-scene-room']),
      stage(1, [photo ? 'estimate-photo-geometry' : 'ask-the-scene-room']),
      stage(2, [photo ? 'estimate-photo-geometry' : 'ask-the-scene-room']),
      ...(photo
        ? [
            {
              name: 'RF-DETR detections',
              prefixes: ['resize-rf-detr-input', 'detect-photo-objects'],
              capture: 'preview-0',
              overlay: 'detections' as const
            }
          ]
        : []),
      stage(3, photo ? ['sam-', 'photo-geometry-certificate'] : ['ask-the-scene-room']),
      ...(scene.input.hasTextSearch
        ? [
            {
              name: 'TinyCLIP regions',
              prefixes: ['tinyclip-'],
              capture: 'preview-0',
              overlay: 'embeddings' as const
            }
          ]
        : []),
      {name: 'Fitted 3D boxes', prefixes: ['fit-object-boxes'], overlay: 'boxes'},
      {name: 'Object relations', prefixes: ['compute-relations'], overlay: 'relations'},
      ...(execution ? [{name: 'Latest query', prefixes: [], query: true}] : [])
    ];
    const nodeCount = scene.record.graphs.reduce((sum, graph) => sum + graph.nodes.length, 0);
    summary.textContent = `${nodeCount} scene GPU commands · run ${scene.record.runId.slice(0, 15)}`;
    details.hidden = false;
    list.replaceChildren();
    selector.replaceChildren();
    const buttons: HTMLButtonElement[] = [];
    stages.forEach((item, index) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.setAttribute('aria-pressed', 'false');
      const label = document.createElement('span');
      label.textContent = item.name;
      const canvas = document.createElement('canvas');
      canvas.width = PREVIEW_WIDTH;
      canvas.height = PREVIEW_HEIGHT;
      canvas.setAttribute('aria-hidden', 'true');
      const context = canvas.getContext('2d');
      const snapshot = scene.captures.snapshots.find(capture => capture.id === item.capture);
      if (context && snapshot) {
        const pixels = new ImageData(PREVIEW_WIDTH, PREVIEW_HEIGHT);
        for (let index = 0; index < snapshot.values.length; index++) {
          const word = snapshot.values[index];
          pixels.data[4 * index] = word & 255;
          pixels.data[4 * index + 1] = (word >>> 8) & 255;
          pixels.data[4 * index + 2] = (word >>> 16) & 255;
          pixels.data[4 * index + 3] = (word >>> 24) & 255;
        }
        context.putImageData(pixels, 0, 0);
        if (item.overlay === 'detections' || item.overlay === 'embeddings') {
          drawDetectionThumbnail(context, scene, item.overlay === 'embeddings');
        }
      } else if (context && item.overlay) {
        drawSparseThumbnail(context, scene, item.overlay === 'relations', highlight.pair);
      }
      if (!item.query) button.append(canvas);
      button.append(label);
      button.addEventListener('click', () => {
        details.open = true;
        show(index);
      });
      buttons.push(button);
      list.append(button);
      const option = document.createElement('option');
      option.value = String(index);
      option.textContent = item.name;
      selector.append(option);
    });
    function show(index: number) {
      const item = stages[index];
      selector.value = String(index);
      buttons.forEach((button, buttonIndex) => {
        button.setAttribute('aria-pressed', String(buttonIndex === index));
      });
      const graphs = item.query && execution ? execution.record.graphs : scene.record.graphs;
      const nodes = graphs.flatMap(graph =>
        graph.nodes.filter(
          node =>
            item.query ||
            item.prefixes.some(prefix =>
              [node.id, node.label, node.namespace].some(value => value.includes(prefix))
            )
        )
      );
      const resourceIds = new Set(nodes.flatMap(node => [...node.reads, ...node.writes]));
      const resources = graphs.flatMap(
        graph => graph.resources?.filter(resource => resourceIds.has(resource.id)) ?? []
      );
      graphText.textContent = [
        item.name,
        ...(item.query && execution
          ? [
              `Execution ${execution.record.executionId}`,
              JSON.stringify(execution.call, null, 2),
              JSON.stringify(execution.answer, null, 2),
              '',
              'GPU commands'
            ]
          : []),
        ...nodes.map(node => `${node.id} · ${node.kind}${node.op ? ` · ${node.op}` : ''}`),
        ...(resources.length ? ['', 'Resources', ...resources.map(resource => resource.id)] : []),
        ...(!nodes.length ? ['This stage declared no GPU commands.'] : [])
      ].join('\n');
    }
    selector.onchange = () => show(Number(selector.value));
    show(execution ? stages.length - 1 : Math.min(selected, stages.length - 1));
  };
}

function drawDetectionThumbnail(
  context: CanvasRenderingContext2D,
  scene: SceneRun,
  embeddings: boolean
) {
  const boxes = scene.captures.snapshots.find(capture => capture.id === 'rf-detr-boxes')?.values;
  const ready = scene.captures.snapshots.find(
    capture => capture.id === 'tinyclip-ready-regions'
  )?.values;
  if (!boxes) return;
  const scaleX = PREVIEW_WIDTH / scene.input.size.width;
  const scaleY = PREVIEW_HEIGHT / scene.input.size.height;
  for (let start = 0; start < boxes.length; start += 4) {
    context.strokeStyle = embeddings && !ready?.[start / 4] ? '#ff9c79' : '#a6e5ce';
    context.strokeRect(
      boxes[start] * scaleX,
      boxes[start + 1] * scaleY,
      (boxes[start + 2] - boxes[start]) * scaleX,
      (boxes[start + 3] - boxes[start + 1]) * scaleY
    );
  }
}

function drawSparseThumbnail(
  context: CanvasRenderingContext2D,
  scene: SceneRun,
  relations: boolean,
  pair?: readonly [number, number]
) {
  const edges = scene.boxes.flatMap(box => getBoxEdges(box));
  const points = edges.flat();
  if (!points.length) return;
  const minX = Math.min(...points.map(point => point[0]));
  const minY = Math.min(...points.map(point => point[2]));
  const maxX = Math.max(...points.map(point => point[0]));
  const maxY = Math.max(...points.map(point => point[2]));
  const scale = Math.min(
    (PREVIEW_WIDTH - 12) / Math.max(0.01, maxX - minX),
    (PREVIEW_HEIGHT - 12) / Math.max(0.01, maxY - minY)
  );
  const x = (value: number) => PREVIEW_WIDTH / 2 + scale * (value - (minX + maxX) / 2);
  const y = (value: number) => PREVIEW_HEIGHT / 2 - scale * (value - (minY + maxY) / 2);

  context.beginPath();
  context.strokeStyle = '#a6e5ce';
  for (const [first, second] of edges) {
    context.moveTo(x(first[0]), y(first[2]));
    context.lineTo(x(second[0]), y(second[2]));
  }
  context.stroke();
  if (!relations) return;
  const nearest = scene.captures.snapshots.find(capture => capture.id === 'relation-nearest-rows');
  const pairs = pair
    ? [pair]
    : scene.boxes.map(
        box => [box.objectId, nearest?.values[box.objectId * (nearest.components ?? 0)]] as const
      );
  context.beginPath();
  context.strokeStyle = '#fcdb89';
  context.lineWidth = pair ? 2 : 1;
  for (const [firstId, secondId] of pairs) {
    const first = scene.boxes.find(box => box.objectId === firstId);
    const second = scene.boxes.find(box => box.objectId === secondId);
    if (!first || !second) continue;
    context.moveTo(x(first.center[0]), y(first.center[2]));
    context.lineTo(x(second.center[0]), y(second.center[2]));
  }
  context.stroke();
}

export async function showMolmoReference(file: File, output: HTMLElement): Promise<void> {
  if (file.size > 5 * 1024 ** 2) throw new Error('Choose a Molmo reference file of at most 5 MiB.');
  const answer = await loadMolmoReferenceAnswer(file);
  const prose = document.createElement('p');
  prose.textContent = answer.text || 'This reference contains structured answers.';
  const rows = document.createElement('ul');
  rows.className = 'reference-rows';
  const summaries = new Map<string, number>();
  for (const result of answer.multi_modal) {
    const count = result.type === 'segmentation' ? result.masks.length : result.coordinates.length;
    const type = result.type.replaceAll('_', ' ');
    const label = result.label ? `${result.label} · ${type}` : type;
    summaries.set(label, (summaries.get(label) ?? 0) + count);
  }
  for (const [label, count] of summaries) {
    const row = document.createElement('li');
    row.textContent = `${label} · ${count}`;
    rows.append(row);
  }
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'View structured answer';
  const json = document.createElement('pre');
  json.textContent = JSON.stringify(answer, null, 2);
  details.append(summary, json);
  output.replaceChildren(prose, rows, details);
}
