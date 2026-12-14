// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPU_BACKGROUND_LABEL} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import type {GeometryFrame, ImageSize} from './room';
import type {SceneBuffers} from './scene-buffers';

export const PREVIEW_WIDTH = 96;
export const PREVIEW_HEIGHT = 60;
export const PREVIEW_AREA = PREVIEW_WIDTH * PREVIEW_HEIGHT;
export const PREVIEW_NAMES = [
  'Source RGB',
  'Point-map depth',
  'Camera normals',
  'Instance masks'
] as const;

export function addPresentationBuffers(
  buffers: SceneBuffers,
  frame: GeometryFrame,
  size: ImageSize
) {
  const pixelCount = size.width * size.height;
  const positions = buffers.view(
    'deck-positions',
    'float32x3',
    pixelCount,
    undefined,
    Buffer.VERTEX
  );
  const colors = buffers.view('deck-colors', 'uint32', pixelCount, undefined, Buffer.VERTEX);
  const preview = buffers.view('stage-thumbnails', 'uint32', PREVIEW_AREA * PREVIEW_NAMES.length);

  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: 'deck-point-cloud',
      operation: 'ask-the-scene',
      invocationCount: pixelCount,
      bindings: [
        {name: 'pointMap', view: frame.pointMap, type: 'f32', access: 'read'},
        {name: 'validity', view: frame.validity, type: 'u32', access: 'read'},
        {name: 'rgb', view: frame.rgb, type: 'u32', access: 'read'},
        {name: 'positions', view: positions, type: 'f32', access: 'read_write'},
        {name: 'colors', view: colors, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let source = pointMapOffset + 3u * index;
  let destination = positionsOffset + 3u * index;
  let valid = validity[validityOffset + index] != 0u;
  positions[destination] = select(1e6, pointMap[source], valid);
  positions[destination + 1u] = select(1e6, pointMap[source + 2u], valid);
  positions[destination + 2u] = select(1e6, -pointMap[source + 1u], valid);
  colors[colorsOffset + index] = select(0u, rgb[rgbOffset + index], valid);`
    })
  );
  buffers.graph.add(
    createWGSLKernelNode(buffers.graph, {
      id: 'capture-thumbnails',
      operation: 'ask-the-scene',
      invocationCount: PREVIEW_AREA,
      declarations: 'override WIDTH: u32; override HEIGHT: u32; override BACKGROUND: u32;',
      constants: {WIDTH: size.width, HEIGHT: size.height, BACKGROUND: GPU_BACKGROUND_LABEL},
      bindings: [
        {name: 'rgb', view: frame.rgb, type: 'u32', access: 'read'},
        {name: 'depth', view: frame.depth, type: 'f32', access: 'read'},
        {name: 'normals', view: frame.normals, type: 'f32', access: 'read'},
        {name: 'validity', view: frame.validity, type: 'u32', access: 'read'},
        {name: 'labels', view: frame.labels, type: 'u32', access: 'read'},
        {name: 'preview', view: preview, type: 'u32', access: 'read_write'}
      ],
      body: /* wgsl */ `
  let column = ((2u * (index % ${PREVIEW_WIDTH}u) + 1u) * WIDTH) / ${2 * PREVIEW_WIDTH}u;
  let row = ((2u * (index / ${PREVIEW_WIDTH}u) + 1u) * HEIGHT) / ${2 * PREVIEW_HEIGHT}u;
  let pixel = row * WIDTH + column;
  let normalOffset = normalsOffset + pixel * 3u;
  let valid = validity[validityOffset + pixel] != 0u;
  let label = labels[labelsOffset + pixel];
  let hash = (label + 1u) * 2654435761u;
  let maskColor = vec3f(f32(hash & 255u), f32((hash >> 8u) & 255u),
    f32((hash >> 16u) & 255u)) / 510.0 + vec3f(0.42);
  let background = 0xff1b1512u;
  var depthColor = background;
  var normalColor = background;
  if (valid) {
    let shade = clamp(depth[depthOffset + pixel] / 10.0, 0.0, 1.0);
    depthColor = pack4x8unorm(vec4f(mix(vec3f(0.83, 0.96, 0.88),
      vec3f(0.13, 0.22, 0.53), shade), 1.0));
    let normal = vec3f(normals[normalOffset], normals[normalOffset + 1u], normals[normalOffset + 2u]);
    normalColor = pack4x8unorm(vec4f(0.5 * normal + vec3f(0.5), 1.0));
  }
  preview[previewOffset + index] = rgb[rgbOffset + pixel];
  preview[previewOffset + ${PREVIEW_AREA}u + index] = depthColor;
  preview[previewOffset + ${2 * PREVIEW_AREA}u + index] = normalColor;
  preview[previewOffset + ${3 * PREVIEW_AREA}u + index] =
    select(pack4x8unorm(vec4f(maskColor, 1.0)), background, label == BACKGROUND);`
    })
  );
  return {positions, colors, preview, pixelCount};
}
