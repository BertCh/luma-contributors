// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatToDSMOutput, GPUSplatToDSMSurface} from './gpu-splat-to-dsm';
import {SPLAT_CAMERA_LAYOUT} from './splat-camera-layout';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';
import {GPU_SPLAT_FRAME_RECORD_MEAN_X, GPU_SPLAT_FRAME_RECORD_MEAN_Y} from './splat-frame-port';
import type {GPUSplatScene} from './splat-scene';

const OPERATION = 'GPUSplatToDSM';
// Private marker stored as u32, so it cannot be mistaken for the bits of a finite depth.
const MISSING_DEPTH_WORD = '0x7fc00000u';

/** Exponent-scaled fallback for the nadir conditional-depth slope. @internal */
export const SPLAT_NADIR_SCALED_SLOPE_WGSL = /* wgsl */ `
${SCALED_QUOTIENT_WGSL}

// Certify horizontal axes from the original words. A rounded matrix zero can hide a tilt.
fn getNadirParticipatingScales(scales: vec3f, rotation: vec4f) -> vec3f {
  let magnitudes = bitcast<vec4u>(rotation) & vec4u(0x7fffffffu);
  let zero = magnitudes == vec4u(0u);
  // Prove x*z and w*y are both zero, y*z and w*x are both zero, or w²+z² = x²+y².
  let horizontal = vec3<bool>(
    (zero.y || zero.w) && (zero.x || zero.z),
    (zero.z || zero.w) && (zero.x || zero.y),
    (magnitudes.x == magnitudes.y && magnitudes.w == magnitudes.z) ||
      (magnitudes.x == magnitudes.z && magnitudes.w == magnitudes.y));
  let words = bitcast<vec3u>(scales);
  let belowNormal = words < vec3u(0x00800000u);
  let positiveSubnormal = select(vec3<bool>(false), belowNormal, words > vec3u(0u));
  return select(scales, vec3f(1.0), select(vec3<bool>(false), positiveSubnormal, horizontal));
}

fn getNadirVerticalFactor(vertical: f32, scale: f32) -> vec2f {
  // A horizontal axis makes no contribution regardless of its scale.
  if (vertical == 0.0) { return vec2f(0.0, -512.0); }
  let axis = frexp(vertical);
  let deviation = frexp(scale);
  return vec2f(axis.fract / deviation.fract, f32(axis.exp - deviation.exp));
}

fn getNadirScaledSlopeTerm(
    axis: vec2f, scale: f32, ray: f32, norm: f32, power: i32, pixelsPerUnit: vec2f) -> vec2f {
  let east = frexp(pixelsPerUnit.x);
  let south = frexp(pixelsPerUnit.y);
  return vec2f(
    getScaledQuotient(axis.x * ray / east.fract, scale, norm, power - east.exp),
    getScaledQuotient(-axis.y * ray / south.fract, scale, norm, power - south.exp));
}

fn getNadirScaledSlope(axes: mat3x3f, scale: vec3f, pixelsPerUnit: vec2f) -> vec2f {
  let first = getNadirVerticalFactor(axes[0].z, scale.x);
  let second = getNadirVerticalFactor(axes[1].z, scale.y);
  let third = getNadirVerticalFactor(axes[2].z, scale.z);
  // Normalize the vertical ray in Gaussian units before squaring. Assemble the
  // pixel-scale exponents in the quotient so an intermediate scene slope cannot overflow.
  let exponent = max(first.y, max(second.y, third.y));
  let ray = vec3f(ldexp(first.x, i32(first.y - exponent)),
    ldexp(second.x, i32(second.y - exponent)), ldexp(third.x, i32(third.y - exponent)));
  let norm = dot(ray, ray);
  if (!(norm >= 0x1p-126f)) { return vec2f(0.0); }
  let power = -i32(exponent);
  return getNadirScaledSlopeTerm(axes[0].xy, scale.x, ray.x, norm, power, pixelsPerUnit)
    + getNadirScaledSlopeTerm(axes[1].xy, scale.y, ray.y, norm, power, pixelsPerUnit)
    + getNadirScaledSlopeTerm(axes[2].xy, scale.z, ray.z, norm, power, pixelsPerUnit);
}
`;

/** Precomputes the change in ray-maximum depth per pixel of east/south displacement. */
export function getSplatToDSMRaySlopeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scene: GPUSplatScene,
  camera: GraphDataView<'float32'>,
  raySlopes: GraphDataView<'float32x2'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-ray-slopes`,
    operation: OPERATION,
    invocationCount: raySlopes.length,
    bindings: [
      {name: 'scales', view: scene.scales, type: 'f32', access: 'read'},
      {name: 'rotations', view: scene.rotations, type: 'f32', access: 'read'},
      {name: 'camera', view: camera, type: 'f32', access: 'read'},
      {name: 'raySlopes', view: raySlopes, type: 'f32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
${SPLAT_NADIR_SCALED_SLOPE_WGSL}

fn getRaySlope(scales: vec3f, rotation: vec4f, pixelsPerUnit: vec2f) -> vec2f {
  if (!isSplatFinite(scales.x) || !isSplatFinite(scales.y) || !isSplatFinite(scales.z) ||
      !all(pixelsPerUnit >= vec2f(0x1p-126f)) ||
      !isSplatFinite(pixelsPerUnit.x) || !isSplatFinite(pixelsPerUnit.y)) {
    return vec2f(0.0);
  }
  let axes = getSplatRotationMatrix(rotation);
  let vertical = vec3f(axes[0].z, axes[1].z, axes[2].z);
  var scale = scales;
  if (!all(scale >= vec3f(0x1p-126f))) {
    scale = getNadirParticipatingScales(scale, rotation);
    if (!all(scale >= vec3f(0x1p-126f))) { return vec2f(0.0); }
  }
  // An exactly horizontal axis contributes nothing. Divide all other inverse scales by the
  // same factor, which cancels in P_zx/P_zz and P_zy/P_zz and avoids squaring tiny scales.
  let participating = select(vec3f(max(max(scale.x, scale.y), scale.z)), scale, vertical != vec3f(0.0));
  let reference = min(min(participating.x, participating.y), participating.z);
  let relative = select(vec3f(0.0), reference / participating, vertical != vec3f(0.0));
  let localVertical = vertical * relative;
  let denominator = dot(localVertical, localVertical);
  if (denominator >= 0x1p-126f) {
    let precisionVertical = axes * (localVertical * relative);
    let slope = (precisionVertical.xy / denominator) * vec2f(1.0, -1.0) / pixelsPerUnit;
    if (isSplatFinite(slope.x) && isSplatFinite(slope.y)) { return slope; }
  }
  let slope = getNadirScaledSlope(axes, scale, pixelsPerUnit);
  if (!isSplatFinite(slope.x) || !isSplatFinite(slope.y)) { return vec2f(0.0); }
  return slope;
}
`,
    body: /* wgsl */ `
let scaleOffset = scalesOffset + index * 3u;
let rotationOffset = rotationsOffset + index * 4u;
let scale = vec3f(scales[scaleOffset], scales[scaleOffset + 1u], scales[scaleOffset + 2u]);
let rotation = vec4f(rotations[rotationOffset], rotations[rotationOffset + 1u],
  rotations[rotationOffset + 2u], rotations[rotationOffset + 3u]);
let pixelsPerUnit = vec2f(camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleX}u], camera[cameraOffset + ${SPLAT_CAMERA_LAYOUT.scaleY}u]);
let slope = getRaySlope(scale, rotation, pixelsPerUnit);
let slopeOffset = raySlopesOffset + index * 2u;
raySlopes[slopeOffset] = slope.x;
raySlopes[slopeOffset + 1u] = slope.y;`
  });
}

/** Builds the surface selection hooks for the shared compositing walk. */
export function getSplatToDSMHooks(
  surface: GPUSplatToDSMSurface,
  hasRaySlopes: boolean,
  output: GPUSplatToDSMOutput
): {initialize: string; visit: string; finish: string} {
  const expected = surface === 'expected';
  const trackRange = expected || Boolean(output.heightRange);
  const reachedOpacity = (threshold: string) =>
    `splatReachesOpacity(transparencyAfterVisit, ${threshold}, roundingMask)`;
  const selectSurface = {
    'first-surface': /* wgsl */ `
if (!selected && ${reachedOpacity('readParameters(2u)')}) {
  selectedDepth = sampleDepth;
  selected = true;
}`,
    expected: /* wgsl */ `
if (!hasRange) { originDepth = sampleDepth; }
// Halve both operands to keep the difference of opposite-signed depths finite.
let halfResidual = sampleDepth * 0.5 - originDepth * 0.5;
addSplatCompensated(&cumulativeWeight, weight);
addSplatCompensated(&halfResidualSum, weight * halfResidual);`,
    median: /* wgsl */ `
if (!selected && ${reachedOpacity('0.5')}) {
  selectedDepth = sampleDepth;
  selected = true;
}`,
    'maximum-weight': /* wgsl */ `
// The frame supplies centre-depth and then row order. Keep the first exact tie.
if (isSplatWeightGreater(visitWeight, greatestWeight)) {
  greatestWeight = visitWeight;
  selectedDepth = sampleDepth;
  selected = true;
}`,
    'last-surface': /* wgsl */ `
let minimumWeight = readParameters(3u);
if (isSplatFinite(minimumWeight)
    && !isSplatWeightGreater(vec2f(minimumWeight, 0.0), visitWeight)
    && (!selected || sampleDepth > selectedDepth)) {
  selectedDepth = sampleDepth;
  selected = true;
}`
  }[surface];
  return {
    initialize: /* wgsl */ `
var selectedDepth = 0.0;
var selected = false;
${expected ? 'var cumulativeWeight = vec2f(0.0); var originDepth = 0.0; var halfResidualSum = vec2f(0.0);' : ''}
${surface === 'maximum-weight' ? 'var greatestWeight = vec2f(0.0);' : ''}
${trackRange ? 'var nearestDepth = 0.0; var farthestDepth = 0.0; var hasRange = false;' : ''}
`,
    visit: /* wgsl */ `
if (isSplatWeightGreater(visitWeight, vec2f(0.0)) && isSplatFinite(depth)) {
  var sampleDepth = depth;
  ${
    hasRaySlopes
      ? `let sampleMean = vec2f(
    readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_X}u),
    readRecords(recordOffset + ${GPU_SPLAT_FRAME_RECORD_MEAN_Y}u));
  let corrected = depth + dot(readRaySlopes(row), position - sampleMean);
  if (isSplatFinite(corrected)) { sampleDepth = corrected; }`
      : ''
  }
  ${selectSurface}
  ${
    trackRange
      ? `nearestDepth = select(sampleDepth, min(nearestDepth, sampleDepth), hasRange);
  farthestDepth = select(sampleDepth, max(farthestDepth, sampleDepth), hasRange);
  hasRange = true;`
      : ''
  }
}`,
    finish: /* wgsl */ `
${
  expected
    ? `let weightSum = getSplatCompensated(cumulativeWeight);
let halfResidual = getSplatCompensated(halfResidualSum);
if (hasRange && weightSum >= 0x1p-126f && isSplatFinite(halfResidual)) {
  selectedDepth = originDepth;
  if (nearestDepth < farthestDepth) {
    let halfDepth = originDepth * 0.5 + halfResidual / weightSum;
    let bounded = clamp(halfDepth, nearestDepth * 0.5, farthestDepth * 0.5) * 2.0;
    selectedDepth = clamp(bounded, nearestDepth, farthestDepth);
  }
  selected = true;
}`
    : ''
}
let validDepth = selected && hasPositiveWeight && isSplatFinite(selectedDepth)
  && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
writeValidity(index, select(${MISSING_DEPTH_WORD}, bitcast<u32>(selectedDepth), validDepth));
${output.opacity ? 'writeOpacity(index, select(0.0, opacity, validDepth));' : ''}
${
  output.heightRange
    ? `let heightRange = farthestDepth - nearestDepth;
writeHeightRange(index, select(0.0, heightRange, validDepth && isSplatFinite(heightRange)));`
    : ''
}`
  };
}

/** Converts temporary packed depths to north-up elevation and publishes final validity in place. */
export function getSplatToDSMPublishNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  camera: GraphDataView<'float32'>,
  output: GPUSplatToDSMOutput
): GPUCommandNode<Parameters> {
  const {elevations, validity, opacity, heightRange} = output;
  const bindings: WGSLKernelBinding[] = [
    {name: 'camera', view: camera, type: 'f32', access: 'read'},
    {name: 'elevations', view: elevations, type: 'f32', access: 'read_write'},
    {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
  ];
  if (opacity)
    bindings.push({name: 'opacityOut', view: opacity, type: 'f32', access: 'read_write'});
  if (heightRange)
    bindings.push({name: 'heightRangeOut', view: heightRange, type: 'f32', access: 'read_write'});

  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: OPERATION,
    invocationCount: elevations.length,
    bindings,
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
fn readCamera(word: u32) -> f32 {
  return camera[cameraOffset + word];
}
fn isNadirCamera() -> bool {
  // East, south, down with square pixels. Projected means already include the principal point.
  let right = vec3f(readCamera(0u), readCamera(1u), readCamera(2u));
  let down = vec3f(readCamera(4u), readCamera(5u), readCamera(6u));
  let forward = vec3f(readCamera(8u), readCamera(9u), readCamera(10u));
  let scale = readCamera(${SPLAT_CAMERA_LAYOUT.scaleX}u);
  return all(right == vec3f(1.0, 0.0, 0.0)) && all(down == vec3f(0.0, -1.0, 0.0)) &&
    all(forward == vec3f(0.0, 0.0, -1.0)) &&
    isSplatFinite(scale) && scale > 0.0 && scale == readCamera(${SPLAT_CAMERA_LAYOUT.scaleY}u) &&
    isSplatFinite(readCamera(${SPLAT_CAMERA_LAYOUT.principalPointX}u)) && isSplatFinite(readCamera(${SPLAT_CAMERA_LAYOUT.principalPointY}u));
}`,
    body: /* wgsl */ `
let depthWord = validity[validityOffset + index];
var elevation = 0.0;
var valid = false;
if (depthWord != ${MISSING_DEPTH_WORD} && isNadirCamera()) {
  // Camera z = -scene z + view-matrix word 14 for this basis.
  elevation = readCamera(14u) - bitcast<f32>(depthWord);
  valid = isSplatFinite(elevation);
}
elevations[elevationsOffset + index] = select(0.0, elevation, valid);
validity[validityOffset + index] = select(0u, 1u, valid);
${
  opacity || heightRange
    ? `if (!valid) {
  ${opacity ? 'opacityOut[opacityOutOffset + index] = 0.0;' : ''}
  ${heightRange ? 'heightRangeOut[heightRangeOutOffset + index] = 0.0;' : ''}
}`
    : ''
}`
  });
}
