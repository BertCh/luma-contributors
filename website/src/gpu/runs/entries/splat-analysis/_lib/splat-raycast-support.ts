// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel, formatFloat} from './display';
import {getMetresPerWorldUnit, type SplatSceneData} from './scene';

const INCLINATION = (50 * Math.PI) / 180;

export const RAY_COUNT = 96;

/** The same downward-tilted direction at evenly spaced bearings around the origin. */
export function createRaycastDirections(): Float32Array {
  const directions = new Float32Array(RAY_COUNT * 3);
  for (let index = 0; index < RAY_COUNT; index++) {
    const bearing = (2 * Math.PI * index) / RAY_COUNT;
    const east = Math.cos(bearing) * Math.cos(INCLINATION);
    const north = Math.sin(bearing) * Math.cos(INCLINATION);
    directions.set(
      [
        Math.abs(east) < 1e-12 ? 0 : east,
        Math.abs(north) < 1e-12 ? 0 : north,
        -Math.sin(INCLINATION)
      ],
      index * 3
    );
  }
  return directions;
}

/** Project each GPU hit, or show the original ray bounds when the hit position is missing. */
export function addRaycastMapLines(
  builder: RunBuilder,
  data: SplatSceneData,
  origins: RunBuffer<'float32x3'>,
  directions: RunBuffer<'float32x3'>,
  settings: RunBuffer<'float32'>,
  hitPositions: RunBuffer<'float32x3'>
) {
  const hits = builder.allocate('raycast-hit-lines', 'float32x4', origins.length);
  const misses = builder.allocate('raycast-miss-lines', 'float32x4', origins.length);
  addSplatDisplayKernel(builder, {
    id: 'raycast-map-lines',
    count: origins.length,
    bindings: {
      origins: {buffer: origins, type: 'f32', access: 'read'},
      directions: {buffer: directions, type: 'f32', access: 'read'},
      settings: {buffer: settings, type: 'f32', access: 'read'},
      hitPositions: {buffer: hitPositions, type: 'f32', access: 'read'},
      hits: {buffer: hits, type: 'f32', access: 'read_write'},
      misses: {buffer: misses, type: 'f32', access: 'read_write'}
    },
    declarations: `fn mapPosition(point: vec2f) -> vec2f {
  let centre = vec2f(${formatFloat(data.extent.halfEast)}, ${formatFloat(data.extent.halfNorth)});
  return (point + centre) / ${formatFloat(getMetresPerWorldUnit(data))};
}`,
    body: `let triplet = index * 3u;
let originIndex = originsOffset + triplet;
let directionIndex = directionsOffset + triplet;
let hitIndex = hitPositionsOffset + triplet;
let origin = vec2f(origins[originIndex], origins[originIndex + 1u]);
let direction = normalize(vec3f(
  directions[directionIndex], directions[directionIndex + 1u], directions[directionIndex + 2u]
));
let point = vec3f(hitPositions[hitIndex], hitPositions[hitIndex + 1u], hitPositions[hitIndex + 2u]);
let tMax = settings[settingsOffset + 4u];
let missing = vec4f(-2.0);
var hitLine = missing;
var missLine = missing;
if (all(abs(point) < vec3f(1.0e20))) {
  hitLine = vec4f(mapPosition(origin), mapPosition(point.xy));
} else {
  missLine = vec4f(mapPosition(origin), mapPosition(origin + direction.xy * tMax));
}
for (var component = 0u; component < 4u; component++) {
  hits[hitsOffset + index * 4u + component] = hitLine[component];
  misses[missesOffset + index * 4u + component] = missLine[component];
}`
  });
  return {hits, misses};
}
