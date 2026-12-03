// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {SPLAT_COVARIANCE_WGSL} from '../operations/splat-covariance-wgsl';
import {ANCHOR_CAMERA_DECLARATIONS, CLASS_DECLARATIONS} from './depth-terrain-anchor-kernels';
import {ANCHOR_PARAMETER, COLOR_TILE_AXIS} from './depth-terrain-anchor-parameters';
import {GPU_DEPTH_TERRAIN_PIXEL_CLASS} from './depth-terrain-pixel-class';

const LIFT_GRID_DECLARATIONS = /* wgsl */ `
override IMAGE_WIDTH: u32;
override LIFT_WIDTH: u32;
override STRIDE: u32;

fn blockOrigin(cell: vec2u) -> vec2u { return cell * STRIDE; }
fn centerPixel(cell: vec2u) -> vec2u { return blockOrigin(cell) + vec2u(STRIDE / 2u); }
fn pixelIndex(pixel: vec2u) -> u32 { return pixel.y * IMAGE_WIDTH + pixel.x; }
`;

export const LIFT_DECLARATIONS = /* wgsl */ `
${ANCHOR_CAMERA_DECLARATIONS}
${LIFT_GRID_DECLARATIONS}
${SPLAT_COVARIANCE_WGSL}
const OBJECT = ${GPU_DEPTH_TERRAIN_PIXEL_CLASS.Object}.0;
override LIFT_HEIGHT: u32;
override HAS_NORMALS: bool;

fn cameraDepth(range: f32, ray: ScaledPinholeRay) -> f32 {
  if (!positiveNormal(range)) { return 0.0; }
  let parts = frexp(range);
  let exponent = parts.exp - ray.exponent;
  if (exponent < -126) { return 0.0; }
  return ldexp(parts.fract / length(ray.components), exponent);
}

fn objectRange(pixel: vec2u) -> f32 {
  let base = pixelsOffset + 4u * pixelIndex(pixel);
  return select(0.0, pixels[base], pixels[base + 2u] == OBJECT);
}

fn isFlyingPixel(cell: vec2u, edgeRatio: f32) -> bool {
  if (edgeRatio == 0.0) { return false; }
  var minimumDepth = bitcast<f32>(0x7f7fffffu);
  var maximumDepth = 0.0;
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      let neighbor = clamp(vec2i(cell) + vec2i(columnOffset, rowOffset),
        vec2i(0), vec2i(i32(LIFT_WIDTH) - 1, i32(LIFT_HEIGHT) - 1));
      let pixel = centerPixel(vec2u(neighbor));
      let base = pixelsOffset + 4u * pixelIndex(pixel);
      if (pixels[base + 3u] != 0.0) {
        let depth = cameraDepth(pixels[base], getCameraRay(pixel));
        if (positiveNormal(depth)) {
          minimumDepth = min(minimumDepth, depth);
          maximumDepth = max(maximumDepth, depth);
        }
      }
    }
  }
  return maximumDepth / minimumDepth > edgeRatio;
}

// Scale the full product before rounding back to a single float32. Separately rounding
// sigmaFraction * stride or depth / focal can lose an otherwise representable axis.
fn getLiftSigma(range: f32, rayExponent: i32, scaledLength: f32, focal: f32, fraction: f32) -> f32 {
  let rayLengthParts = frexp(scaledLength);
  let rangeParts = frexp(range);
  let focalParts = frexp(focal);
  let fractionParts = frexp(fraction);
  let strideParts = frexp(f32(STRIDE));
  let parts = frexp((rangeParts.fract * fractionParts.fract * strideParts.fract) /
                    (focalParts.fract * rayLengthParts.fract));
  let exponent = rangeParts.exp + fractionParts.exp + strideParts.exp -
    focalParts.exp - rayExponent - rayLengthParts.exp + parts.exp;
  if (exponent < -125 || exponent > 128) { return 0.0; }
  return ldexp(parts.fract, exponent);
}

// Rigi's camera-frame tangent basis is rotated first so the wxyz quaternion is already in ENU.
fn quaternionFromBasis(first: vec3f, second: vec3f, third: vec3f) -> vec4f {
  let trace = first.x + second.y + third.z;
  var quaternion: vec4f;
  if (trace > 0.0) {
    let factor = 2.0 * sqrt(1.0 + trace);
    quaternion = vec4f(0.25 * factor, (second.z - third.y) / factor,
      (third.x - first.z) / factor, (first.y - second.x) / factor);
  } else if (first.x > second.y && first.x > third.z) {
    let factor = 2.0 * sqrt(1.0 + first.x - second.y - third.z);
    quaternion = vec4f((second.z - third.y) / factor, 0.25 * factor,
      (second.x + first.y) / factor, (third.x + first.z) / factor);
  } else if (second.y > third.z) {
    let factor = 2.0 * sqrt(1.0 + second.y - first.x - third.z);
    quaternion = vec4f((third.x - first.z) / factor, (second.x + first.y) / factor,
      0.25 * factor, (third.y + second.z) / factor);
  } else {
    let factor = 2.0 * sqrt(1.0 + third.z - first.x - second.y);
    quaternion = vec4f((first.y - second.x) / factor, (third.x + first.z) / factor,
      (third.y + second.z) / factor, 0.25 * factor);
  }
  return normalize(quaternion);
}
`;

export const LIFT_GEOMETRY = /* wgsl */ `
let positionBase = positionsOffset + 3u * index;
let scaleBase = scalesOffset + 3u * index;
let rotationBase = rotationsOffset + 4u * index;
positions[positionBase] = 0.0;
positions[positionBase + 1u] = 0.0;
positions[positionBase + 2u] = 0.0;
scales[scaleBase] = 0.0;
scales[scaleBase + 1u] = 0.0;
scales[scaleBase + 2u] = 0.0;
rotations[rotationBase] = 1.0;
rotations[rotationBase + 1u] = 0.0;
rotations[rotationBase + 2u] = 0.0;
rotations[rotationBase + 3u] = 0.0;
opacities[opacitiesOffset + index] = 0.0;
lifted[liftedOffset + index] = 0u;

let cell = vec2u(index % LIFT_WIDTH, index / LIFT_WIDTH);
let pixel = centerPixel(cell);
let range = objectRange(pixel);
if (range <= 0.0 || isFlyingPixel(cell, parameter(${ANCHOR_PARAMETER.edgeRatio}u))) { return; }
let ray = getCameraRay(pixel);
let scaledLength = length(ray.components);
let direction = ray.components / scaledLength;
// Recover the metric forward component before it can underflow in the unit direction.
let cameraPosition = vec3f(range * direction.xy, cameraDepth(range, ray));
let position = getParameterVector(${ANCHOR_PARAMETER.eye}u) + toEnu(cameraPosition);
let focalX = parameter(${ANCHOR_PARAMETER.focalX}u);
let focalY = parameter(${ANCHOR_PARAMETER.focalY}u);
let largestFocal = max(focalX, focalY);
let focal = largestFocal - 0.5 * (largestFocal - min(focalX, focalY));
let sigma = getLiftSigma(range, ray.exponent, scaledLength, focal, parameter(${ANCHOR_PARAMETER.sigmaFraction}u));
var scale = vec3f(sigma);
var rotation = vec4f(1.0, 0.0, 0.0, 0.0);
if (HAS_NORMALS) {
  let normalBase = normalsOffset + 3u * pixelIndex(pixel);
  var normal = vec3f(normals[normalBase], normals[normalBase + 1u], normals[normalBase + 2u]);
  let largest = max(abs(normal.x), max(abs(normal.y), abs(normal.z)));
  // Below 0.25 in every component the length cannot exceed the 0.5 acceptance threshold.
  if (finiteVector(normal) && largest >= 0.25 &&
      (largest > 0.5 || length(normal / largest) * largest > 0.5)) {
    normal = getSplatUnitVector(normal);
    var cosine = dot(normal, direction);
    if (cosine > 0.0) {
      normal = -normal;
      cosine = -cosine;
    }
    var tangent = direction - cosine * normal;
    if (length(tangent) <= 1e-4) {
      tangent = cross(normal, vec3f(1.0, 0.0, 0.0));
      if (length(tangent) < 1e-3) { tangent = cross(normal, vec3f(0.0, 1.0, 0.0)); }
    }
    tangent = normalize(tangent);
    rotation = quaternionFromBasis(toEnu(tangent), toEnu(cross(normal, tangent)), toEnu(normal));
    let stretch = min(1.0 / max(abs(cosine), 1e-3), parameter(${ANCHOR_PARAMETER.maximumStretch}u));
    scale = vec3f(sigma * stretch, sigma, sigma * parameter(${ANCHOR_PARAMETER.flatFraction}u));
  }
}
if (!finiteVector(position) || !positiveNormal(scale.x) || !positiveNormal(scale.y) ||
    !positiveNormal(scale.z) || !isFiniteValue(rotation.x) || !finiteVector(rotation.yzw)) { return; }

positions[positionBase] = position.x;
positions[positionBase + 1u] = position.y;
positions[positionBase + 2u] = position.z;
scales[scaleBase] = scale.x;
scales[scaleBase + 1u] = scale.y;
scales[scaleBase + 2u] = scale.z;
rotations[rotationBase] = rotation.x;
rotations[rotationBase + 1u] = rotation.y;
rotations[rotationBase + 2u] = rotation.z;
rotations[rotationBase + 3u] = rotation.w;
opacities[opacitiesOffset + index] = parameter(${ANCHOR_PARAMETER.opacity}u);
lifted[liftedOffset + index] = 1u;
`;

export const COLOR_TILE_DECLARATIONS = /* wgsl */ `
${LIFT_GRID_DECLARATIONS}
override TILE_COUNT_AXIS: u32;
const TILE_AXIS = ${COLOR_TILE_AXIS}u;
`;

export const READ_COLOR_TILES = /* wgsl */ `
let tilesPerBlock = TILE_COUNT_AXIS * TILE_COUNT_AXIS;
let blockIndex = index / tilesPerBlock;
let tile = index % tilesPerBlock;
let tileOrigin = vec2u(tile % TILE_COUNT_AXIS, tile / TILE_COUNT_AXIS) * TILE_AXIS;
let imageOrigin = blockOrigin(vec2u(blockIndex % LIFT_WIDTH, blockIndex / LIFT_WIDTH));
var sum = vec3u(0u);
for (var row = 0u; row < TILE_AXIS; row++) {
  for (var column = 0u; column < TILE_AXIS; column++) {
    let pixel = tileOrigin + vec2u(column, row);
    if (pixel.x < STRIDE && pixel.y < STRIDE) {
      let packed = imageColors[imageColorsOffset + pixelIndex(imageOrigin + pixel)];
      sum += vec3u(packed & 255u, (packed >> 8u) & 255u, (packed >> 16u) & 255u);
    }
  }
}
let destination = colorSumsOffset + 4u * index;
colorSums[destination] = sum.x;
colorSums[destination + 1u] = sum.y;
colorSums[destination + 2u] = sum.z;
colorSums[destination + 3u] = 0u;
`;

// Three low words and a high byte per channel cover 255 times the maximum image pixel count.
export const COLOR_MERGE_DECLARATIONS = /* wgsl */ `
override SOURCE_AXIS: u32;
override DESTINATION_AXIS: u32;
`;

export const MERGE_COLOR_TILES = /* wgsl */ `
let tilesPerBlock = DESTINATION_AXIS * DESTINATION_AXIS;
let blockIndex = index / tilesPerBlock;
let tile = index % tilesPerBlock;
let sourceOrigin = 2u * vec2u(tile % DESTINATION_AXIS, tile / DESTINATION_AXIS);
var low = vec3u(0u);
var high = vec3u(0u);
for (var row = 0u; row < 2u; row++) {
  for (var column = 0u; column < 2u; column++) {
    let child = sourceOrigin + vec2u(column, row);
    if (child.x < SOURCE_AXIS && child.y < SOURCE_AXIS) {
      let source = childrenOffset + 4u * (blockIndex * SOURCE_AXIS * SOURCE_AXIS + child.y * SOURCE_AXIS + child.x);
      let digits = vec3u(children[source], children[source + 1u], children[source + 2u]);
      let next = low + digits;
      let upper = children[source + 3u];
      high += vec3u(upper & 255u, (upper >> 8u) & 255u, (upper >> 16u) & 255u) +
        select(vec3u(0u), vec3u(1u), next < low);
      low = next;
    }
  }
}
let destination = colorSumsOffset + 4u * index;
colorSums[destination] = low.x;
colorSums[destination + 1u] = low.y;
colorSums[destination + 2u] = low.z;
colorSums[destination + 3u] = high.x | (high.y << 8u) | (high.z << 16u);
`;

export const LIFT_ATTRIBUTE_DECLARATIONS = /* wgsl */ `
${CLASS_DECLARATIONS}
${UINT64_WGSL}
override HAS_COLORS: bool;
override STRIDE: u32;

fn roundMean(sum: vec2u, count: u32) -> f32 {
  let rounded = addUint64(sum, vec2u(0u, count / 2u));
  if (rounded.x == 0u) { return f32(rounded.y / count) / 255.0; }
  return f32(divideUint64ByUint32(rounded, count).quotient.y) / 255.0;
}
`;

/** Rigi RGB block means rounded to bytes, then decoded as the scene's float RGBA. */
export const LIFT_ATTRIBUTES = /* wgsl */ `
let retained = lifted[liftedOffset + index] != 0u;
mask[maskOffset + index] = u32(retained);
semanticIds[semanticIdsOffset + index] = select(MISSING, OBJECT, retained);
let colorBase = colorsOffset + 4u * index;
var color = vec3f(f32(retained));
if (retained && HAS_COLORS) {
  let source = colorSumsOffset + 4u * index;
  let high = colorSums[source + 3u];
  let count = STRIDE * STRIDE;
  color = vec3f(
    roundMean(vec2u(high & 255u, colorSums[source]), count),
    roundMean(vec2u((high >> 8u) & 255u, colorSums[source + 1u]), count),
    roundMean(vec2u((high >> 16u) & 255u, colorSums[source + 2u]), count)
  );
}
colors[colorBase] = color.x;
colors[colorBase + 1u] = color.y;
colors[colorBase + 2u] = color.z;
colors[colorBase + 3u] = f32(retained);
`;
