// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../analysis-core/contracts/earth';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  CAMERA_RANGE_IMAGE_PARAMETER_SLOT as CAMERA_SLOT,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE
} from '../camera-range-image/camera-range-image-parameters';
import {
  MINIMUM_GAIN_REGULARIZATION,
  MINIMUM_POSITIVE_VALUE
} from './photo-terrain-drape-parameters';

/** @internal */
export const DRAPE_GAIN_FINITE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finiteVector(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;

/** @internal */
export const DRAPE_SETTINGS_WGSL = /* wgsl */ `
${DRAPE_GAIN_FINITE_WGSL}
fn option(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
fn gridColumn() -> vec2f { return vec2f(option(0u), option(2u)); }
fn gridRow() -> vec2f { return vec2f(option(1u), option(3u)); }
fn validAffine() -> bool {
  let column = gridColumn();
  let row = gridRow();
  let determinant = column.x * row.y - column.y * row.x;
  return isFiniteValue(determinant) && abs(determinant) >= MINIMUM_POSITIVE;
}
fn finiteInRange(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}
const MINIMUM_POSITIVE = ${getWGSLFloatLiteral(MINIMUM_POSITIVE_VALUE)};
const MINIMUM_REGULARIZATION = ${getWGSLFloatLiteral(MINIMUM_GAIN_REGULARIZATION)};
fn validGainSettings() -> bool {
  return finiteInRange(option(8u), 0.0, 1.0) &&
    finiteInRange(option(9u), MINIMUM_POSITIVE, 1.0) &&
    finiteInRange(option(10u), option(9u), 1.0);
}
`;

/** @internal */
export const DRAPE_SURFACE_WGSL = /* wgsl */ `
${DRAPE_SETTINGS_WGSL}${GET_NAN_WGSL}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;
fn heightAt(cell: vec2u) -> f32 {
  let row = cell.y * GRID_WIDTH + cell.x;
  if (terrainValidity[terrainValidityOffset + row] == 0u) { return getNaN(); }
  return elevations[elevationsOffset + row];
}
fn heightDerivative(center: f32, before: f32, after: f32) -> f32 {
  if (isFiniteValue(before) && isFiniteValue(after)) { return (after - before) * 0.5; }
  if (isFiniteValue(after)) { return after - center; }
  if (isFiniteValue(before)) { return center - before; }
  return 0.0;
}
fn scaleTangent(tangent: vec3f) -> vec3f {
  let magnitude = max(abs(tangent.x), max(abs(tangent.y), abs(tangent.z)));
  return tangent / magnitude;
}
`;

/** @internal */
export const DRAPE_SURFACE_BODY = /* wgsl */ `
  let cell = vec2u(index % GRID_WIDTH, index / GRID_WIDTH);
  let center = heightAt(cell);
  let missing = getNaN();
  var left = missing;
  var right = missing;
  var previous = missing;
  var next = missing;
  if (cell.x > 0u) { left = heightAt(cell - vec2u(1u, 0u)); }
  if (cell.x + 1u < GRID_WIDTH) { right = heightAt(cell + vec2u(1u, 0u)); }
  if (cell.y > 0u) { previous = heightAt(cell - vec2u(0u, 1u)); }
  if (cell.y + 1u < GRID_HEIGHT) { next = heightAt(cell + vec2u(0u, 1u)); }
  let columnTangent = vec3f(gridColumn(), heightDerivative(center, left, right));
  let rowTangent = vec3f(gridRow(), heightDerivative(center, previous, next));
  let crossProduct = cross(scaleTangent(columnTangent), scaleTangent(rowTangent));
  var normal = vec3f(0.0);
  if (finiteVector(crossProduct) && abs(crossProduct.z) > 0.0) {
    let scaled = crossProduct / max(max(abs(crossProduct.x), abs(crossProduct.y)), abs(crossProduct.z));
    normal = normalize(scaled) * sign(scaled.z);
  }
  let destination = surfaceOffset + 4u * index;
  surface[destination] = normal.x;
  surface[destination + 1u] = normal.y;
  surface[destination + 2u] = normal.z;
  surface[destination + 3u] = center;
`;

/** @internal Ports the comparison-before-interpolation vote from Rigi's deck drape. */
export const DRAPE_PROJECT_WGSL = /* wgsl */ `
${DRAPE_SETTINGS_WGSL}
override GRID_WIDTH: u32;
override IMAGE_WIDTH: u32;
override IMAGE_HEIGHT: u32;
override RANGE_WIDTH: u32;
override RANGE_HEIGHT: u32;
override RANGE_STRIDE: u32;
override FILTER_VISIBILITY: u32;
const EARTH_RADIUS = ${getWGSLFloatLiteral(GPU_EARTH_MEAN_RADIUS_METERS)};
const MINIMUM_SINE_INCIDENCE = 0.012;
fn camera(slot: u32) -> f32 { return cameraParameters[cameraParametersOffset + slot]; }
fn cameraRow(slot: u32) -> vec3f {
  return vec3f(camera(slot), camera(slot + 1u), camera(slot + 2u));
}
fn eyeInteger() -> vec2f {
  return vec2f(camera(${CAMERA_SLOT.eyeColumnInteger}u), camera(${CAMERA_SLOT.eyeRowInteger}u));
}
fn eyeFraction() -> vec2f {
  return vec2f(camera(${CAMERA_SLOT.eyeColumnFraction}u), camera(${CAMERA_SLOT.eyeRowFraction}u));
}
fn validCamera() -> bool {
  let east = cameraRow(${CAMERA_SLOT.rotation}u);
  let north = cameraRow(${CAMERA_SLOT.rotation + 3}u);
  let up = cameraRow(${CAMERA_SLOT.rotation + 6}u);
  let curved = camera(${CAMERA_SLOT.curved}u);
  let curvature = camera(${CAMERA_SLOT.curvatureCoefficient}u);
  let integer = eyeInteger();
  let fraction = eyeFraction();
  return finiteVector(east) && finiteVector(north) && finiteVector(up) &&
    abs(dot(east, east) - 1.0) <= 0.0001 && abs(dot(north, north) - 1.0) <= 0.0001 &&
    length(cross(east, north) - up) <= 0.0001 && abs(dot(east, north)) <= 0.0001 &&
    isFiniteValue(integer.x) && isFiniteValue(integer.y) && all(trunc(integer) == integer) &&
    isFiniteValue(fraction.x) && isFiniteValue(fraction.y) &&
    isFiniteValue(camera(${CAMERA_SLOT.eyeUp}u)) &&
    isFiniteValue(camera(${CAMERA_SLOT.eyeUpRemainder}u)) &&
    finiteVector(cameraRow(${CAMERA_SLOT.skew}u)) &&
    finiteInRange(camera(${CAMERA_SLOT.focalX}u), MINIMUM_POSITIVE, 3.402823466e38) &&
    finiteInRange(camera(${CAMERA_SLOT.focalY}u), MINIMUM_POSITIVE, 3.402823466e38) &&
    finiteInRange(camera(${CAMERA_SLOT.maximumDistance}u), MINIMUM_POSITIVE, ${getWGSLFloatLiteral(GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE)}) &&
    (curved == 0.0 || curved == 1.0) && finiteInRange(curvature, 0.0, 0.500001 / EARTH_RADIUS) &&
    (curved != 0.0 || curvature == 0.0);
}
fn actualRange(horizontal: vec2f, height: f32, heightDifference: f32) -> f32 {
  if (camera(${CAMERA_SLOT.curved}u) == 0.0) { return length(vec3f(horizontal, heightDifference)); }
  let angle = length(horizontal) / EARTH_RADIUS;
  let halfSine = sin(0.5 * angle);
  let oneMinusCosine = 2.0 * halfSine * halfSine;
  let eyeRadius = EARTH_RADIUS + camera(${CAMERA_SLOT.eyeUp}u) + camera(${CAMERA_SLOT.eyeUpRemainder}u);
  var sineOverAngle = 1.0;
  if (angle > 0.0) { sineOverAngle = sin(angle) / angle; }
  let tangent = horizontal * ((EARTH_RADIUS + height) / EARTH_RADIUS) * sineOverAngle;
  return length(vec3f(tangent, heightDifference * (1.0 - oneMinusCosine) - eyeRadius * oneMinusCosine));
}
fn rangeVote(cell: vec2i, actual: f32, slack: f32) -> f32 {
  let coordinate = vec2u(clamp(cell, vec2i(0), vec2i(i32(RANGE_WIDTH), i32(RANGE_HEIGHT)) - vec2i(1)));
  let seen = ranges[rangesOffset + coordinate.y * RANGE_WIDTH + coordinate.x];
  return select(0.0, 1.0, isFiniteValue(seen) && seen > 0.0 &&
    actual - seen <= option(4u) + option(5u) * seen + slack);
}
fn rangeVisibility(pixel: vec2f, actual: f32, slack: f32) -> f32 {
  let blockCenter = f32(RANGE_STRIDE / 2u) + 0.5;
  let sample = (pixel - vec2f(blockCenter)) / f32(RANGE_STRIDE);
  if (FILTER_VISIBILITY == 0u) {
    return rangeVote(vec2i(floor(sample + vec2f(0.5))), actual, slack);
  }
  let base = vec2i(floor(sample));
  let fraction = fract(sample);
  let top = mix(rangeVote(base, actual, slack), rangeVote(base + vec2i(1, 0), actual, slack), fraction.x);
  let bottom = mix(rangeVote(base + vec2i(0, 1), actual, slack), rangeVote(base + vec2i(1), actual, slack), fraction.x);
  return mix(top, bottom, fraction.y);
}
fn colorAt(cell: vec2i) -> vec4f {
  let coordinate = vec2u(clamp(cell, vec2i(0), vec2i(i32(IMAGE_WIDTH), i32(IMAGE_HEIGHT)) - vec2i(1)));
  let offset = pixelsOffset + 4u * (coordinate.y * IMAGE_WIDTH + coordinate.x);
  let color = vec4f(pixels[offset], pixels[offset + 1u], pixels[offset + 2u], pixels[offset + 3u]);
  if (!(finiteVector(color.rgb) && isFiniteValue(color.a) &&
      all(color >= vec4f(0.0)) && all(color <= vec4f(1.0)))) { return vec4f(0.0); }
  return vec4f(color.rgb * color.a, color.a);
}
fn sampleColor(pixel: vec2f) -> vec4f {
  let sample = pixel - vec2f(0.5);
  let base = vec2i(floor(sample));
  let fraction = fract(sample);
  let top = mix(colorAt(base), colorAt(base + vec2i(1, 0)), fraction.x);
  let bottom = mix(colorAt(base + vec2i(0, 1)), colorAt(base + vec2i(1)), fraction.x);
  let premultiplied = mix(top, bottom, fraction.y);
  if (!(premultiplied.a > 0.0)) { return vec4f(0.0); }
  return vec4f(premultiplied.rgb / premultiplied.a, premultiplied.a);
}
`;

/** @internal */
export function getDrapeProjectBody(hasCertificate: boolean): string {
  return /* wgsl */ `
  let destination = samplesOffset + 8u * index;
  samples[destination + 3u] = 0.0;
  ${
    hasCertificate
      ? `if (rangeComplete[rangeCompleteOffset] != 1u) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 1u); }
    return;
  }`
      : ''
  }
  if (!validCamera() || !validGainSettings() || !validAffine() ||
      !isFiniteValue(option(4u)) || option(4u) < 0.0 ||
      !finiteInRange(option(5u), 0.0, 1.0) || !finiteInRange(option(6u), 0.0, 1.0) ||
      !finiteInRange(option(7u), MINIMUM_POSITIVE, 1.0)) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 1u); }
    return;
  }
  let source = surfaceOffset + 4u * index;
  let normal = vec3f(surface[source], surface[source + 1u], surface[source + 2u]);
  let height = surface[source + 3u];
  if (!isFiniteValue(height) || !(normal.z > 0.0)) { return; }
  let cell = vec2f(f32(index % GRID_WIDTH), f32(index / GRID_WIDTH));
  let delta = (cell - eyeInteger()) - eyeFraction();
  let horizontal = gridColumn() * delta.x + gridRow() * delta.y;
  let groundRange = length(horizontal);
  if (!isFiniteValue(groundRange) || groundRange > camera(${CAMERA_SLOT.maximumDistance}u)) { return; }
  let heightDifference = (height - camera(${CAMERA_SLOT.eyeUp}u)) - camera(${CAMERA_SLOT.eyeUpRemainder}u);
  let curvatureDrop = camera(${CAMERA_SLOT.curvatureCoefficient}u) * dot(horizontal, horizontal);
  let apparent = vec3f(horizontal, heightDifference - curvatureDrop);
  // Differentiate the apparent-to-terrain height transform along the ray. The same dot
  // product is its projected-area Jacobian for a unit patch on the DEM tangent plane.
  let terrainRay = vec3f(horizontal, heightDifference + curvatureDrop);
  let projectedArea = -dot(terrainRay, normal);
  let incidence = clamp(projectedArea / length(terrainRay), 0.0, 1.0);
  if (!(incidence > 0.0)) { return; }
  let east = cameraRow(${CAMERA_SLOT.rotation}u);
  let north = cameraRow(${CAMERA_SLOT.rotation + 3}u);
  let up = cameraRow(${CAMERA_SLOT.rotation + 6}u);
  let cameraPoint = apparent.x * east + apparent.y * north + apparent.z * up;
  let depth = cameraPoint.z;
  if (!(depth > 0.0)) { return; }
  let focal = vec2f(camera(${CAMERA_SLOT.focalX}u), camera(${CAMERA_SLOT.focalY}u));
  let skew = camera(${CAMERA_SLOT.skew}u);
  // Apply the intrinsic scale before perspective division. Normalizing first can round an
  // exact pixel center onto the adjacent bilinear footprint when scale and depth cancel.
  let imageNumerator = vec2f(fma(focal.x, cameraPoint.x, skew * cameraPoint.y), focal.y * cameraPoint.y);
  var imageOffset = imageNumerator / depth;
  if (!isFiniteValue(imageNumerator.x) || !isFiniteValue(imageNumerator.y)) {
    // Extreme finite focal lengths can overflow the numerator even for an in-frame point.
    let normalized = cameraPoint.xy / depth;
    imageOffset = vec2f(fma(focal.x, normalized.x, skew * normalized.y), focal.y * normalized.y);
  }
  let pixel = imageOffset + vec2f(camera(${CAMERA_SLOT.principalX}u), camera(${CAMERA_SLOT.principalY}u));
  if (!(isFiniteValue(pixel.x) && isFiniteValue(pixel.y) && all(pixel >= vec2f(0.0)) &&
      all(pixel < vec2f(f32(RANGE_WIDTH * RANGE_STRIDE), f32(RANGE_HEIGHT * RANGE_STRIDE))))) { return; }
  let range = actualRange(horizontal, height, heightDifference);
  if (!isFiniteValue(range)) { return; }
  let anglePerRangePixel = 2.0 * atan(0.5 * f32(IMAGE_HEIGHT) / focal.y) / f32(RANGE_HEIGHT);
  let slack = 1.5 * option(6u) * range * anglePerRangePixel / max(incidence, MINIMUM_SINE_INCIDENCE);
  let visibility = rangeVisibility(pixel, range, slack);
  if (!(visibility >= option(7u))) { return; }
  let color = sampleColor(pixel);
  let groundSamplingDistance = sqrt(depth / focal.x) * sqrt(depth / focal.y) *
    sqrt(depth / projectedArea);
  if (!(color.a > 0.0 && isFiniteValue(groundSamplingDistance) && groundSamplingDistance > 0.0)) { return; }
  // Compare in log space to avoid overflow or underflow in the quality ratio.
  let quality = log(visibility) + log(color.a) - log(groundSamplingDistance);
  if (!isFiniteValue(quality)) { return; }
  samples[destination] = color.r;
  samples[destination + 1u] = color.g;
  samples[destination + 2u] = color.b;
  samples[destination + 3u] = 1.0;
  samples[destination + 4u] = quality;
  samples[destination + 5u] = acos(incidence);
  samples[destination + 6u] = groundSamplingDistance;
`;
}

/** @internal */
export const DRAPE_PICK_BODY = /* wgsl */ `
  let source = samplesOffset + 8u * index;
  if (samples[source + 3u] == 0.0) { return; }
  let destination = winnerOffset + 4u * index;
  let quality = samples[source + 4u];
  if (photoIndex[photoIndexOffset + index] != 0xffffffffu && quality <= winner[destination + 3u]) { return; }
  winner[destination] = samples[source];
  winner[destination + 1u] = samples[source + 1u];
  winner[destination + 2u] = samples[source + 2u];
  winner[destination + 3u] = quality;
  photoIndex[photoIndexOffset + index] = PHOTO_INDEX;
  viewAngle[viewAngleOffset + index] = samples[source + 5u];
  groundSamplingDistance[groundSamplingDistanceOffset + index] = samples[source + 6u];
`;

/** @internal */
export const DRAPE_PUBLISH_BODY = /* wgsl */ `
  let photo = photoIndex[photoIndexOffset + index];
  let destination = colorOutputOffset + 4u * index;
  var result = vec3f(0.0);
  var valid = 0u;
  if (photo != 0xffffffffu) {
    let source = winnerOffset + 4u * index;
    let balance = whiteBalanceGainOffset + 3u * photo;
    let gain = exposureGain[exposureGainOffset + photo] * vec3f(
      whiteBalanceGain[balance], whiteBalanceGain[balance + 1u], whiteBalanceGain[balance + 2u]);
    result = gain * vec3f(winner[source], winner[source + 1u], winner[source + 2u]);
    valid = 1u;
  }
  colorOutput[destination] = result.r;
  colorOutput[destination + 1u] = result.g;
  colorOutput[destination + 2u] = result.b;
  colorOutput[destination + 3u] = f32(valid);
  validity[validityOffset + index] = valid;
`;
