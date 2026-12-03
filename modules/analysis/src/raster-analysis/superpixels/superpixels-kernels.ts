// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_RASTER_COMPONENT_NO_LABEL} from '../../analysis-core/kernels/raster-component-forest';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_SUPERPIXEL_MAGNITUDE,
  MINIMUM_SUPERPIXEL_POSITIVE_COMPACTNESS,
  SUPERPIXEL_CENTER_WORDS,
  SUPERPIXEL_WORKGROUP_SIZE
} from './superpixels-parameters';

export const NO_LABEL = `${GPU_RASTER_COMPONENT_NO_LABEL}u`;
export const VALID_FLOAT_WGSL = `${IS_FINITE_VALUE_WGSL}
fn acceptsMagnitude(value: f32) -> bool {
  return isFiniteValue(value) && abs(value) <= ${MAXIMUM_SUPERPIXEL_MAGNITUDE}.0;
}`;

export const COMPACTNESS_WGSL = `${VALID_FLOAT_WGSL}
fn acceptsCompactness(value: f32) -> bool {
  // Test for signed zero by its bits so a positive subnormal cannot pass on a flushing backend.
  return (bitcast<u32>(value) & 0x7fffffffu) == 0u ||
    (acceptsMagnitude(value) && value >= ${MINIMUM_SUPERPIXEL_POSITIVE_COMPACTNESS});
}`;

export const STATE_WGSL = /* wgsl */ `
const PARAMETERS_VALID: u32 = 0u;
const CONVERGED: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const CHANGED: u32 = 3u;
`;

export function getSuperpixelGridWGSL(
  width: number,
  height: number,
  seedSpacing: number,
  featureCount: number
): string {
  return /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const SEED_SPACING: u32 = ${seedSpacing}u;
const SEED_COLUMNS: u32 = ${Math.ceil(width / seedSpacing)}u;
const SEED_ROWS: u32 = ${Math.ceil(height / seedSpacing)}u;
const CENTER_WORDS: u32 = ${SUPERPIXEL_CENTER_WORDS}u;

fn seedTile(seed: u32) -> vec2u {
  return vec2u(seed % SEED_COLUMNS, seed / SEED_COLUMNS);
}

fn firstTile(tile: vec2u) -> vec2u {
  return vec2u(max(vec2i(tile) - vec2i(1), vec2i(0)));
}

fn pastTile(tile: vec2u) -> vec2u {
  return min(tile + vec2u(2u), vec2u(SEED_COLUMNS, SEED_ROWS));
}

fn loadFeatures(cell: u32) -> vec4f {
  let base = featuresOffset + cell * ${featureCount}u;
  return vec4f(${Array.from({length: 4}, (_, feature) =>
    feature < featureCount ? `features[base + ${feature}u]` : '0.0'
  ).join(', ')});
}
`;
}

export const STORE_CENTER_WGSL = /* wgsl */ `
fn storeCenter(seed: u32, coordinates: vec2f, centerFeatures: vec4f) {
  let base = centersOffset + seed * CENTER_WORDS;
  centers[base] = coordinates.x;
  centers[base + 1u] = coordinates.y;
  centers[base + 2u] = centerFeatures.x;
  centers[base + 3u] = centerFeatures.y;
  centers[base + 4u] = centerFeatures.z;
  centers[base + 5u] = centerFeatures.w;
}
`;

export const SEED_BODY = /* wgsl */ `
  let origin = seedTile(index) * SEED_SPACING;
  let pixel = min(origin + vec2u(SEED_SPACING / 2u), vec2u(WIDTH - 1u, HEIGHT - 1u));
  let cell = pixel.y * WIDTH + pixel.x;
  var centerFeatures = vec4f(0.0);
  if (featureValidity[featureValidityOffset + cell] != 0u) {
    centerFeatures = loadFeatures(cell);
  }
  storeCenter(index, vec2f(pixel - origin), centerFeatures);
`;

export const ASSIGN_WGSL = /* wgsl */ `
var<workgroup> workgroupChanged: atomic<u32>;

fn chooseSeed(cell: u32) -> u32 {
  let pixel = vec2u(cell % WIDTH, cell / WIDTH);
  let home = pixel / SEED_SPACING;
  let first = firstTile(home);
  let past = pastTile(home);
  let pointFeatures = loadFeatures(cell);
  let spatialScale = parameters[parametersOffset] / f32(SEED_SPACING);
  let spatialWeight = spatialScale * spatialScale;
  var bestSeed = ${NO_LABEL};
  var bestDistance = bitcast<f32>(0x7f7fffffu);
  for (var tileRow = first.y; tileRow < past.y; tileRow += 1u) {
    for (var tileColumn = first.x; tileColumn < past.x; tileColumn += 1u) {
      let seed = tileRow * SEED_COLUMNS + tileColumn;
      let origin = vec2u(tileColumn, tileRow) * SEED_SPACING;
      let base = centersOffset + seed * CENTER_WORDS;
      let delta = vec2f(vec2i(pixel) - vec2i(origin)) - vec2f(centers[base], centers[base + 1u]);
      let featureDelta = pointFeatures - vec4f(
        centers[base + 2u], centers[base + 3u], centers[base + 4u], centers[base + 5u]
      );
      let distanceSquared = dot(featureDelta, featureDelta) + spatialWeight * dot(delta, delta);
      if (distanceSquared < bestDistance) {
        bestDistance = distanceSquared;
        bestSeed = seed;
      }
    }
  }
  return bestSeed;
}
`;

export const ASSIGN_BODY = /* wgsl */ `
  if (localInvocationIndex == 0u) { atomicStore(&workgroupChanged, 0u); }
  workgroupBarrier();
  if (index < INVOCATION_COUNT && featureValidity[featureValidityOffset + index] != 0u) {
    let address = assignmentsOffset + index;
    let assigned = chooseSeed(index);
    if (assignments[address] != assigned) {
      assignments[address] = assigned;
      atomicOr(&workgroupChanged, 1u);
    }
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u && atomicLoad(&workgroupChanged) != 0u) {
    atomicStore(&state[stateOffset + CHANGED], 1u);
  }
`;

export const CENTROID_WGSL = /* wgsl */ `
var<workgroup> coordinatePartials: array<vec3f, ${SUPERPIXEL_WORKGROUP_SIZE}>;
var<workgroup> featurePartials: array<vec4f, ${SUPERPIXEL_WORKGROUP_SIZE}>;
var<workgroup> referenceCell: atomic<u32>;
`;

export const CENTROID_BODY = /* wgsl */ `
  // One group per seed. Padded groups return uniformly before any barrier.
  if (workgroupIndex >= INVOCATION_COUNT / ${SUPERPIXEL_WORKGROUP_SIZE}u) { return; }
  let tile = seedTile(workgroupIndex);
  let origin = tile * SEED_SPACING;
  let first = firstTile(tile) * SEED_SPACING;
  let past = min(pastTile(tile) * SEED_SPACING, vec2u(WIDTH, HEIGHT));
  let extent = past - first;
  let lane = localInvocationIndex;
  let area = extent.x * extent.y;
  // Use the first assigned pixel, even if the original midpoint was masked.
  if (lane == 0u) { atomicStore(&referenceCell, ${NO_LABEL}); }
  workgroupBarrier();
  for (var offset = lane; offset < area; offset += ${SUPERPIXEL_WORKGROUP_SIZE}u) {
    let pixel = first + vec2u(offset % extent.x, offset / extent.x);
    let cell = pixel.y * WIDTH + pixel.x;
    if (assignments[assignmentsOffset + cell] == workgroupIndex) {
      atomicMin(&referenceCell, cell);
      break;
    }
  }
  workgroupBarrier();
  let firstMember = atomicLoad(&referenceCell);
  var featureReference = vec4f(0.0);
  if (firstMember != ${NO_LABEL}) { featureReference = loadFeatures(firstMember); }
  var coordinatesAndCount = vec3f(0.0);
  var featureDeviation = vec4f(0.0);
  // Only this clipped 3-by-3 tile block can have selected the seed.
  for (var offset = lane; offset < area; offset += ${SUPERPIXEL_WORKGROUP_SIZE}u) {
    let pixel = first + vec2u(offset % extent.x, offset / extent.x);
    let cell = pixel.y * WIDTH + pixel.x;
    if (assignments[assignmentsOffset + cell] == workgroupIndex) {
      let coordinates = vec2f(vec2i(pixel) - vec2i(origin));
      coordinatesAndCount += vec3f(coordinates, 1.0);
      featureDeviation += loadFeatures(cell) - featureReference;
    }
  }
  coordinatePartials[lane] = coordinatesAndCount;
  featurePartials[lane] = featureDeviation;
  workgroupBarrier();
  for (var stride = ${SUPERPIXEL_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      coordinatePartials[lane] += coordinatePartials[lane + stride];
      featurePartials[lane] += featurePartials[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let total = coordinatePartials[0];
    if (total.z > 0.0) {
      storeCenter(workgroupIndex, total.xy / total.z, featureReference + featurePartials[0] / total.z);
    }
  }
`;
