// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW,
  type GPUSplatPerspectiveCamera
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel, formatFloat, getSplatViewPosition} from './display';
import type {SplatImageSize} from './graph';

type World = {width: number; height: number};
const SAMPLE_ROWS = 26;
const EXCLUDED_BITS =
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID |
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED |
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW;

/** Pick the centre nearest each screen cell's centre. The operation still sees every scene row. */
export function sampleSplatAxisCentres(
  positions: Float32Array,
  camera: GPUSplatPerspectiveCamera,
  size: SplatImageSize,
  world: World
) {
  const columns = Math.max(1, Math.round((SAMPLE_ROWS * world.width) / world.height));
  const samples = new Map<number, {row: number; centre: [number, number]; distance: number}>();
  for (let row = 0; row < positions.length / 3; row++) {
    const offset = 3 * row;
    const centre = getSplatViewPosition(camera, size, world, [
      positions[offset],
      positions[offset + 1],
      positions[offset + 2]
    ]);
    if (!centre) continue;
    const across = (centre[0] / world.width) * columns;
    const up = (centre[1] / world.height) * SAMPLE_ROWS;
    if (across < 0 || across >= columns || up < 0 || up >= SAMPLE_ROWS) continue;
    const column = Math.floor(across);
    const line = Math.floor(up);
    const cell = line * columns + column;
    const distance = Math.hypot(across - column - 0.5, up - line - 0.5);
    const previous = samples.get(cell);
    if (!previous || previous.distance > distance) samples.set(cell, {row, centre, distance});
  }
  const selected = [...samples.values()];
  return {
    rows: Uint32Array.from(selected, sample => sample.row),
    centres: Float32Array.from(selected.flatMap(sample => sample.centre)),
    pickRadius: world.height / SAMPLE_ROWS
  };
}

/** Project two endpoints along the GPU-written eigenvector for each sampled scene row. */
export function addSplatAxisSegments(
  builder: RunBuilder,
  id: string,
  input: {
    sampleRows: RunBuffer<'uint32'>;
    positions: RunBuffer<'float32x3'>;
    camera: RunBuffer<'float32'>;
    image: SplatImageSize;
    world: World;
    axes: RunBuffer<'float32x3'>;
    eigenvalues: RunBuffer<'float32x3'>;
    rowStatus: RunBuffer<'uint32'>;
    component: number;
  }
) {
  const {sampleRows, positions, camera, image, world, axes, eigenvalues, rowStatus} = input;
  const separated = builder.allocate(`${id}-separated`, 'float32x4', sampleRows.length);
  const nearTie = builder.allocate(`${id}-near-tie`, 'float32x4', sampleRows.length);
  addSplatDisplayKernel(builder, {
    id: `${id}-segments`,
    count: sampleRows.length,
    bindings: {
      sampleRows: {buffer: sampleRows, type: 'u32', access: 'read'},
      positions: {buffer: positions, type: 'f32', access: 'read'},
      camera: {buffer: camera, type: 'f32', access: 'read'},
      axes: {buffer: axes, type: 'f32', access: 'read'},
      eigenvalues: {buffer: eigenvalues, type: 'f32', access: 'read'},
      rowStatus: {buffer: rowStatus, type: 'u32', access: 'read'},
      separated: {buffer: separated, type: 'f32', access: 'read_write'},
      nearTie: {buffer: nearTie, type: 'f32', access: 'read_write'}
    },
    declarations: `fn projectPoint(point: vec3f) -> vec2f {
  let east = vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]);
  let north = vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u],
    camera[cameraOffset + 6u]);
  let up = vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u],
    camera[cameraOffset + 10u]);
  let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u],
    camera[cameraOffset + 14u]);
  let view = east * point.x + north * point.y + up * point.z + translation;
  let focalLength = vec2f(camera[cameraOffset + 16u], camera[cameraOffset + 17u]);
  let principalPoint = vec2f(camera[cameraOffset + 18u], camera[cameraOffset + 19u]);
  let pixel = focalLength * view.xy / view.z + principalPoint;
  let fraction = pixel / vec2f(${formatFloat(image.width)}, ${formatFloat(image.height)});
  return vec2f(fraction.x, 1.0 - fraction.y) *
    vec2f(${formatFloat(world.width)}, ${formatFloat(world.height)});
}`,
    body: `let row = sampleRows[sampleRowsOffset + index];
let flags = rowStatus[rowStatusOffset + row];
var segment = vec4f(-10.0);
if ((flags & ${EXCLUDED_BITS}u) == 0u) {
  let axisOffset = axesOffset + 3u * row;
  let centreOffset = positionsOffset + 3u * row;
  let axis = vec3f(axes[axisOffset], axes[axisOffset + 1u], axes[axisOffset + 2u]);
  let centre = vec3f(positions[centreOffset], positions[centreOffset + 1u],
    positions[centreOffset + 2u]);
  let variance = eigenvalues[eigenvaluesOffset + 3u * row + ${input.component}u];
  let reach = axis * (2.0 * sqrt(variance));
  segment = vec4f(projectPoint(centre - reach), projectPoint(centre + reach));
}
let isNearTie = (flags & ${GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE}u) != 0u;
for (var coordinate = 0u; coordinate < 4u; coordinate++) {
  separated[separatedOffset + 4u * index + coordinate] =
    select(segment[coordinate], -10.0, isNearTie);
  nearTie[nearTieOffset + 4u * index + coordinate] =
    select(-10.0, segment[coordinate], isNearTie);
}`
  });
  return {separated, nearTie};
}
