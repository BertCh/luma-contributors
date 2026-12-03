// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getRasterExtremaPyramidWGSL,
  type GPURasterExtremaPyramidLayout
} from '../../raster-analysis/raster-pyramid/gpu-raster-extrema-pyramid';
import {GPU_POINT_HORIZON_EARTH_RADIUS} from '../point-horizon/point-horizon-parameters';
import {
  CAMERA_RANGE_IMAGE_PARAMETER_SLOT as PARAMETER_SLOT,
  GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE
} from './camera-range-image-parameters';

const CAMERA_RANGE_IMAGE_PARAMETER_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

fn parameter(slot: u32) -> f32 { return settings[settingsOffset + slot]; }
fn opticalAxis() -> vec3f {
  return vec3f(parameter(${PARAMETER_SLOT.rotation + 2}u),
               parameter(${PARAMETER_SLOT.rotation + 5}u),
               parameter(${PARAMETER_SLOT.rotation + 8}u));
}
fn missingValue(bits: u32) -> f32 {
  return bitcast<f32>(bits | (u32(arrayLength(&settings)) & 0u));
}`;

/** @internal */
export function getCameraRangeImageTraceWGSL(layout: GPURasterExtremaPyramidLayout): string {
  return /* wgsl */ `
${CAMERA_RANGE_IMAGE_PARAMETER_WGSL}
${getRasterExtremaPyramidWGSL(layout)}
${UINT64_WGSL}

override IMAGE_WIDTH: u32;
override STRIDE: u32;
override MAXIMUM_ITERATIONS: u32;
const GRID_WIDTH: u32 = ${layout.width}u;
const GRID_LAST_SAMPLE = vec2u(${layout.width - 1}u, ${layout.height - 1}u);
const EARTH_RADIUS: f32 = ${getWGSLFloatLiteral(GPU_POINT_HORIZON_EARTH_RADIUS)};
const MAXIMUM_TRACE_DISTANCE: f32 = ${getWGSLFloatLiteral(GPU_TERRAIN_CAMERA_RANGE_IMAGE_MAXIMUM_DISTANCE)};
const MAXIMUM_FINITE_RANGE: f32 = 3.4028234663852886e38;
const MINIMUM_NORMAL_FLOAT: f32 = 1.1754943508222875e-38;
// Power-of-two scaling keeps even finite extreme elevations and bilinear differences in range.
const HEIGHT_SCALE: f32 = 0.0625;
const SKIP_ROUNDING_GUARD: f32 = 0.000001;
const TRACE_COMPLETE: u32 = 0u;
const TRACE_ITERATION_LIMIT: u32 = 1u;
const TRACE_INVALID: u32 = 2u;

struct TerrainRay {
  originInteger: vec2f,
  originFraction: vec2f,
  velocity: vec2f,
  groundSpeed: f32,
  upScaled: f32,
  curvatureScaled: f32,
}

struct TerrainTrace {
  distance: f32,
  iterationCount: u32,
  status: u32,
}

fn cameraDirection(index: u32) -> vec3f {
  let imageSample = vec2u(index % IMAGE_WIDTH, index / IMAGE_WIDTH) * STRIDE + vec2u(STRIDE / 2u);
  let pixel = vec2f(imageSample) + vec2f(0.5);
  let down = (pixel.y - parameter(${PARAMETER_SLOT.principalY}u)) / parameter(${PARAMETER_SLOT.focalY}u);
  let right = (pixel.x - parameter(${PARAMETER_SLOT.principalX}u) -
    parameter(${PARAMETER_SLOT.skew}u) * down) / parameter(${PARAMETER_SLOT.focalX}u);
  let scale = max(1.0, max(abs(right), abs(down)));
  let camera = vec3f(right, down, 1.0) / scale;
  let east = vec3f(parameter(${PARAMETER_SLOT.rotation}u),
    parameter(${PARAMETER_SLOT.rotation + 1}u), parameter(${PARAMETER_SLOT.rotation + 2}u));
  let north = vec3f(parameter(${PARAMETER_SLOT.rotation + 3}u),
    parameter(${PARAMETER_SLOT.rotation + 4}u), parameter(${PARAMETER_SLOT.rotation + 5}u));
  let up = vec3f(parameter(${PARAMETER_SLOT.rotation + 6}u),
    parameter(${PARAMETER_SLOT.rotation + 7}u), parameter(${PARAMETER_SLOT.rotation + 8}u));
  return normalize(vec3f(dot(east, camera), dot(north, camera), dot(up, camera)));
}

// Rigi uses a runtime bitwise identity to preserve the order of split-coordinate subtraction.
fn keepFloat32(value: f32) -> f32 {
  return bitcast<f32>(bitcast<u32>(value) ^ bitcast<u32>(parameter(${PARAMETER_SLOT.zero}u)));
}

fn eyeRelativeHeight(elevation: f32) -> f32 {
  let high = keepFloat32(elevation * HEIGHT_SCALE - parameter(${PARAMETER_SLOT.eyeUp}u) * HEIGHT_SCALE);
  return high - parameter(${PARAMETER_SLOT.eyeUpRemainder}u) * HEIGHT_SCALE;
}

fn getScaledLength(vector: vec3f) -> f32 {
  let scale = max(abs(vector.x), max(abs(vector.y), abs(vector.z)));
  if (scale == 0.0) { return 0.0; }
  return scale * length(vector / scale);
}

fn rayHeight(ray: TerrainRay, distance: f32) -> f32 {
  let groundDistance = distance * ray.groundSpeed;
  return fma(ray.curvatureScaled * groundDistance, groundDistance, distance * ray.upScaled);
}

fn minimumRayHeight(ray: TerrainRay, interval: vec2f) -> f32 {
  let slopePerGroundMeter = 2.0 * ray.curvatureScaled * ray.groundSpeed;
  if (slopePerGroundMeter > 0.0 && ray.upScaled < 0.0) {
    let derivativeAtExit = fma(slopePerGroundMeter, interval.y * ray.groundSpeed, ray.upScaled);
    if (derivativeAtExit > 0.0) {
      let vertexGround = -ray.upScaled / slopePerGroundMeter;
      let vertex = clamp(vertexGround / ray.groundSpeed, interval.x, interval.y);
      return rayHeight(ray, vertex);
    }
  }
  return min(rayHeight(ray, interval.x), rayHeight(ray, interval.y));
}

fn offsetToBoundary(boundary: u32, originInteger: f32, originFraction: f32) -> f32 {
  return keepFloat32(f32(boundary) - originInteger) - originFraction;
}

fn clipAxis(
  interval: vec2f, originInteger: f32, originFraction: f32, velocity: f32, lower: u32, upper: u32
) -> vec2f {
  let offsetLower = offsetToBoundary(lower, originInteger, originFraction);
  let offsetUpper = offsetToBoundary(upper, originInteger, originFraction);
  if (velocity == 0.0) {
    if (offsetLower <= 0.0 && offsetUpper >= 0.0) { return interval; }
    return vec2f(1.0, 0.0);
  }
  let first = offsetLower / velocity;
  let second = offsetUpper / velocity;
  return vec2f(max(interval.x, min(first, second)), min(interval.y, max(first, second)));
}

fn getBlockInterval(ray: TerrainRay, lower: vec2u, upper: vec2u, limit: f32) -> vec2f {
  if (any(lower >= GRID_LAST_SAMPLE)) { return vec2f(1.0, 0.0); }
  let columns = clipAxis(
    vec2f(0.0, limit), ray.originInteger.x, ray.originFraction.x, ray.velocity.x, lower.x, upper.x
  );
  if (columns.x > columns.y) { return columns; }
  return clipAxis(columns, ray.originInteger.y, ray.originFraction.y, ray.velocity.y, lower.y, upper.y);
}

fn squareRootAtExponent(significand: f32, exponent: i32) -> f32 {
  let halfExponent = exponent >> 1u;
  let oddExponent = exponent - 2 * halfExponent;
  return ldexp(sqrt(ldexp(significand, oddExponent)), halfExponent);
}

// The inputs to this fallback are positive magnitudes with 24-bit significands. Form the two
// exact 48-bit products and compare them at a common exponent before converting any difference
// back to float32. The integer arithmetic also preserves exact equality at a double root.
fn getUncertainDiscriminantRadical(quadratic: f32, linearMagnitude: f32, constant: f32) -> f32 {
  let linearParts = frexp(linearMagnitude);
  let quadraticParts = frexp(quadratic);
  let constantParts = frexp(constant);
  let linearSignificand = u32(ldexp(linearParts.fract, 24));
  let square = multiplyUint32Wide(linearSignificand, linearSignificand);
  let product = multiplyUint32Wide(u32(ldexp(quadraticParts.fract, 24)),
    u32(ldexp(constantParts.fract, 24)));
  let squareExponent = 2 * linearParts.exp - 48;
  let productExponent = quadraticParts.exp + constantParts.exp - 46;
  let exponentDifference = squareExponent - productExponent;

  // Each unshifted product is in [2^46, 2^48). A gap larger than two decides the sign.
  if (exponentDifference < -2) { return -1.0; }
  if (exponentDifference > 2) {
    let difference = uint64ToFloat(square) - ldexp(uint64ToFloat(product), -exponentDifference);
    return squareRootAtExponent(difference, squareExponent);
  }
  let alignedSquare = shiftLeftUint64(square, u32(max(0, exponentDifference)));
  let alignedProduct = shiftLeftUint64(product, u32(max(0, -exponentDifference)));
  if (isLessUint64(alignedSquare, alignedProduct)) { return -1.0; }
  let difference = subtractUint64(alignedSquare, alignedProduct);
  return squareRootAtExponent(uint64ToFloat(difference), min(squareExponent, productExponent));
}

fn discriminantRadical(quadratic: f32, linear: f32, constant: f32) -> f32 {
  let square = linear * linear;
  let product = (4.0 * quadratic) * constant;
  let discriminant = square - product;
  if (quadratic < 0.0) { return sqrt(discriminant); }
  // The products and subtraction round separately. Four float32 epsilons cover the relative
  // rounding, with one smallest normal added for products that can be flushed to zero.
  let error = 0.000000476837158203125 * (square + product) + MINIMUM_NORMAL_FLOAT;
  if (discriminant > error) { return sqrt(discriminant); }
  if (discriminant < -error) { return -1.0; }
  return getUncertainDiscriminantRadical(quadratic, abs(linear), constant);
}

// Starting outside the solid, solve the first zero of the quadratic on the unit interval.
// The sign-dependent formulas avoid cancellation when one root is much nearer than the other.
fn firstQuadraticContact(quadratic: f32, linear: f32, constant: f32) -> f32 {
  if (constant <= 0.0) { return 0.0; }
  if (quadratic >= 0.0 && linear >= 0.0) { return -1.0; }
  if (quadratic == 0.0) { return -constant / linear; }
  let coefficientScale = max(abs(quadratic), max(abs(linear), constant));
  let shift = clamp(-frexp(coefficientScale).exp, -126, 126);
  let scaledQuadratic = ldexp(quadratic, shift);
  let scaledLinear = ldexp(linear, shift);
  let scaledConstant = ldexp(constant, shift);
  if (scaledQuadratic == 0.0) { return -constant / linear; }
  if (scaledConstant == 0.0 && scaledLinear < 0.0) { return -constant / linear; }
  if (scaledQuadratic > 0.0 && scaledLinear == 0.0) { return -1.0; }
  let radical = discriminantRadical(scaledQuadratic, scaledLinear, scaledConstant);
  if (radical < 0.0) { return -1.0; }
  if (scaledLinear >= 0.0) {
    return (-scaledLinear - radical) / (2.0 * scaledQuadratic);
  }
  return (2.0 * scaledConstant) / (radical - scaledLinear);
}

fn cellFraction(originInteger: f32, originFraction: f32, velocity: f32, cell: u32, distance: f32) -> f32 {
  let lower = offsetToBoundary(cell, originInteger, originFraction);
  if (velocity != 0.0) {
    // At a slab endpoint, use the exact fraction. Re-evaluating distance * velocity can land
    // just inside the cell, enough to perturb a grazing root of the quadratic.
    if (distance == lower / velocity) { return 0.0; }
    if (distance == offsetToBoundary(cell + 1u, originInteger, originFraction) / velocity) { return 1.0; }
  }
  return clamp(fma(distance, velocity, -lower), 0.0, 1.0);
}

fn cellPosition(ray: TerrainRay, cell: vec2u, distance: f32) -> vec2f {
  return vec2f(
    cellFraction(ray.originInteger.x, ray.originFraction.x, ray.velocity.x, cell.x, distance),
    cellFraction(ray.originInteger.y, ray.originFraction.y, ray.velocity.y, cell.y, distance)
  );
}

fn intersectBilinearCell(ray: TerrainRay, cell: vec2u, interval: vec2f) -> f32 {
  let start = elevationValuesOffset + cell.y * GRID_WIDTH + cell.x;
  let elevations = vec4f(elevationValues[start], elevationValues[start + 1u],
    elevationValues[start + GRID_WIDTH], elevationValues[start + GRID_WIDTH + 1u]);
  if (!(isFiniteValue(elevations.x) && isFiniteValue(elevations.y) &&
        isFiniteValue(elevations.z) && isFiniteValue(elevations.w))) { return -1.0; }

  let lowerLeft = eyeRelativeHeight(elevations.x);
  let lowerRight = eyeRelativeHeight(elevations.y);
  let upperLeft = eyeRelativeHeight(elevations.z);
  let upperRight = eyeRelativeHeight(elevations.w);
  let eastSlope = lowerRight - lowerLeft;
  let rowSlope = upperLeft - lowerLeft;
  let mixedSlope = (upperRight - upperLeft) - eastSlope;

  let first = cellPosition(ray, cell, interval.x);
  let last = cellPosition(ray, cell, interval.y);
  let travel = last - first;
  let span = interval.y - interval.x;
  let heightAtEntry = mix(mix(lowerLeft, lowerRight, first.x), mix(upperLeft, upperRight, first.x), first.y);
  if (ray.groundSpeed == 0.0) {
    if (heightAtEntry >= 0.0) { return 0.0; }
    if (ray.upScaled >= 0.0) { return -1.0; }
    let contact = heightAtEntry / ray.upScaled;
    return select(-1.0, contact, contact <= interval.y);
  }
  let heightLinear = dot(vec2f(eastSlope, rowSlope) + mixedSlope * first.yx, travel);
  let heightQuadratic = mixedSlope * travel.x * travel.y;
  let constant = rayHeight(ray, interval.x) - heightAtEntry;
  let groundSpan = span * ray.groundSpeed;
  let groundEntry = interval.x * ray.groundSpeed;
  let linear = fma((2.0 * ray.curvatureScaled * groundEntry), groundSpan, span * ray.upScaled) -
    heightLinear;
  let quadratic = (ray.curvatureScaled * groundSpan) * groundSpan - heightQuadratic;
  let contact = firstQuadraticContact(quadratic, linear, constant);
  if (contact >= 0.0 && contact <= 1.0) { return fma(span, contact, interval.x); }

  // Keep inclusive distance and cell boundaries when the root expression rounds just past 1.
  let heightAtExit = mix(mix(lowerLeft, lowerRight, last.x), mix(upperLeft, upperRight, last.x), last.y);
  if (rayHeight(ray, interval.y) <= heightAtExit) { return interval.y; }
  return -1.0;
}

fn childOffset(ordinal: u32, directionMask: u32) -> vec2u {
  let bits = ordinal ^ directionMask;
  return vec2u(bits & 1u, bits >> 1u);
}

fn traceTerrain(ray: TerrainRay, distanceLimit: f32) -> TerrainTrace {
  let root = PYRAMID_LEVEL_COUNT - 1u;
  let directionMask = select(0u, 1u, ray.velocity.x < 0.0) | select(0u, 2u, ray.velocity.y < 0.0);
  var level = root;
  var blockCoordinates = vec2u(0u);
  var returningToParent = false;
  var bestDistance = distanceLimit;
  var found = false;
  // Each iteration either tests one block or resumes a parent after its last child. No stack, and
  // no data-sized level walk. Children follow the signs of the ray; shared borders remain closed
  // so valid cells can still supply hits when an adjacent cell is no-data.
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (!returningToParent) {
      let blockSize = pyramidLevelBlockSize(level);
      let lower = blockCoordinates * blockSize;
      let upper = min(lower + vec2u(blockSize), GRID_LAST_SAMPLE);
      let interval = getBlockInterval(ray, lower, upper, bestDistance);
      if (interval.x <= interval.y && (!found || interval.x < bestDistance)) {
        if (level == 0u) {
          let contact = intersectBilinearCell(ray, lower, interval);
          if (contact >= 0.0) {
            found = true;
            bestDistance = contact;
            if (contact == 0.0) { return TerrainTrace(0.0, iteration + 1u, TRACE_COMPLETE); }
          }
        } else {
          let peak = pyramid[pyramidOffset + pyramidLevelIndex(level, lower.x, lower.y)];
          let relativePeak = eyeRelativeHeight(peak);
          // Allow for float32 endpoint and bound arithmetic. An uncertain bound descends.
          let boundDistance = select(interval.y, interval.x, ray.upScaled >= 0.0);
          let boundGround = boundDistance * ray.groundSpeed;
          let guard = SKIP_ROUNDING_GUARD * (
            abs(peak * HEIGHT_SCALE) + abs(parameter(${PARAMETER_SLOT.eyeUp}u) * HEIGHT_SCALE) +
            boundDistance * abs(ray.upScaled) + (ray.curvatureScaled * boundGround) * boundGround
          );
          if (relativePeak + guard >= minimumRayHeight(ray, interval)) {
            blockCoordinates = blockCoordinates * 2u + childOffset(0u, directionMask);
            level--;
            continue;
          }
        }
      }
    }
    if (level == root) {
      return TerrainTrace(select(-1.0, bestDistance, found), iteration + 1u, TRACE_COMPLETE);
    }
    let ordinal = ((blockCoordinates.x & 1u) | ((blockCoordinates.y & 1u) << 1u)) ^ directionMask;
    let parent = blockCoordinates / 2u;
    returningToParent = ordinal == 3u;
    if (returningToParent) {
      blockCoordinates = parent;
      level++;
    } else {
      blockCoordinates = parent * 2u + childOffset(ordinal + 1u, directionMask);
    }
  }
  return TerrainTrace(select(-1.0, bestDistance, found), MAXIMUM_ITERATIONS, TRACE_ITERATION_LIMIT);
}

// Rigi's true ENU geometry from ground arc distance and apparent intersection height.
// Refraction affects the selected contact via ray.curvatureScaled, then drops out of the transform.
fn calculateHitEnu(direction: vec3f, ray: TerrainRay, distance: f32) -> vec3f {
  if (parameter(${PARAMETER_SLOT.curved}u) == 0.0) { return direction * distance; }
  let horizontal = direction.xy * distance;
  let arc = ray.groundSpeed * distance;
  let angle = arc / EARTH_RADIUS;
  let halfSine = sin(0.5 * angle);
  let oneMinusCosine = 2.0 * halfSine * halfSine;
  let height = rayHeight(ray, distance) / HEIGHT_SCALE;
  let eyeRadius = EARTH_RADIUS + parameter(${PARAMETER_SLOT.eyeUp}u) + parameter(${PARAMETER_SLOT.eyeUpRemainder}u);
  var sineOverAngle = 1.0;
  if (angle > 0.0) { sineOverAngle = sin(angle) / angle; }
  let tangent = horizontal * ((eyeRadius + height) / EARTH_RADIUS) * sineOverAngle;
  return vec3f(tangent, height * (1.0 - oneMinusCosine) - eyeRadius * oneMinusCosine);
}
`;
}

/** @internal */
export const CAMERA_RANGE_IMAGE_TRACE_BODY = /* wgsl */ `
  let direction = cameraDirection(index);
  let groundSpeed = getScaledLength(vec3f(direction.xy, 0.0));
  let ray = TerrainRay(
    vec2f(parameter(${PARAMETER_SLOT.eyeColumnInteger}u), parameter(${PARAMETER_SLOT.eyeRowInteger}u)),
    vec2f(parameter(${PARAMETER_SLOT.eyeColumnFraction}u), parameter(${PARAMETER_SLOT.eyeRowFraction}u)),
    vec2f(
      dot(vec2f(parameter(${PARAMETER_SLOT.inverseAffine}u), parameter(${PARAMETER_SLOT.inverseAffine + 1}u)), direction.xy),
      dot(vec2f(parameter(${PARAMETER_SLOT.inverseAffine + 2}u), parameter(${PARAMETER_SLOT.inverseAffine + 3}u)), direction.xy)
    ),
    groundSpeed,
    direction.z * HEIGHT_SCALE,
    parameter(${PARAMETER_SLOT.curvatureCoefficient}u) * HEIGHT_SCALE
  );
  let maximumDistance = parameter(${PARAMETER_SLOT.maximumDistance}u);
  let curved = parameter(${PARAMETER_SLOT.curved}u);
  var trace = TerrainTrace(-1.0, 0u, TRACE_INVALID);
  if (isFiniteValue(ray.originInteger.x) && isFiniteValue(ray.originInteger.y) &&
      isFiniteValue(ray.originFraction.x) && isFiniteValue(ray.originFraction.y) &&
      isFiniteValue(groundSpeed) &&
      isFiniteValue(ray.velocity.x) && isFiniteValue(ray.velocity.y) &&
      isFiniteValue(ray.upScaled) && isFiniteValue(ray.curvatureScaled) &&
      isFiniteValue(parameter(${PARAMETER_SLOT.eyeUp}u)) &&
      isFiniteValue(parameter(${PARAMETER_SLOT.eyeUpRemainder}u)) &&
      bitcast<u32>(parameter(${PARAMETER_SLOT.zero}u)) == 0u &&
      (curved == 0.0 || curved == 1.0) && ray.curvatureScaled >= 0.0 &&
      maximumDistance > 0.0 && maximumDistance <= MAXIMUM_TRACE_DISTANCE) {
    // A vertical ray always stays at zero ground distance. Keep its internal slant bound finite.
    var distanceLimit = MAXIMUM_FINITE_RANGE;
    if (groundSpeed > maximumDistance / MAXIMUM_FINITE_RANGE) {
      distanceLimit = min(maximumDistance / groundSpeed, MAXIMUM_FINITE_RANGE);
    }
    trace = traceTerrain(ray, distanceLimit);
  }
  var range = missingValue(0x7f800000u);
  var hit = vec3f(missingValue(0x7fc00000u));
  if (trace.distance >= 0.0) {
    let enu = calculateHitEnu(direction, ray, trace.distance);
    let candidateRange = getScaledLength(enu);
    if (isFiniteValue(candidateRange)) {
      range = candidateRange;
      hit = enu;
    } else if (trace.status == TRACE_COMPLETE) {
      trace.status = TRACE_INVALID;
    }
  }
  if (trace.iterationCount > atomicLoad(&summary[summaryOffset])) {
    atomicMax(&summary[summaryOffset], trace.iterationCount);
  }
  if (trace.status != TRACE_COMPLETE) { atomicAdd(&summary[summaryOffset + 1u], 1u); }
  if (trace.status == TRACE_ITERATION_LIMIT) { atomicOr(&summary[summaryOffset + 2u], 1u); }
  rangeOutput[rangeOutputOffset + index] = range;
  eastOutput[eastOutputOffset + index] = hit.x;
  northOutput[northOutputOffset + index] = hit.y;
  upOutput[upOutputOffset + index] = hit.z;`;

/** @internal */
export const CAMERA_RANGE_IMAGE_PUBLISH_WGSL = CAMERA_RANGE_IMAGE_PARAMETER_WGSL;

/** @internal */
export const CAMERA_RANGE_IMAGE_PUBLISH_BODY = /* wgsl */ `
  let hasHit = isFiniteValue(rangeOutput[rangeOutputOffset + index]);
  var depth = missingValue(0x7fc00000u);
  if (hasHit) {
    let hit = vec3f(eastOutput[eastOutputOffset + index], northOutput[northOutputOffset + index], upOutput[upOutputOffset + index]);
    depth = dot(hit, opticalAxis());
  }
  depthOutput[depthOutputOffset + index] = depth;
  skyOutput[skyOutputOffset + index] = select(1u, 0u, hasHit);`;
