// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  IMAGE_GEOMETRY_FINITE_VECTOR_WGSL,
  IMAGE_GEOMETRY_MASK_WGSL,
  IMAGE_GEOMETRY_RATIO_WGSL,
  IMAGE_GEOMETRY_UV_WGSL,
  IMAGE_GEOMETRY_WORKGROUP_SIZE
} from './image-geometry-kernels';

// One workgroup owns the nonlinear solve, with at most 64 samples per lane.
export const IMAGE_GEOMETRY_CAMERA_SAMPLE_AXIS = 64;
// The image flag occupies one 16-byte workgroup storage allocation unit.
export const IMAGE_GEOMETRY_CAMERA_WORKGROUP_BYTES = (IMAGE_GEOMETRY_WORKGROUP_SIZE + 1) * 16;
const CAMERA_COARSE_INTERVALS = 24;
const CAMERA_INTERVAL_SUBDIVISIONS = 8;
export const IMAGE_GEOMETRY_DEFAULT_ITERATIONS = 28;
export const IMAGE_GEOMETRY_MAXIMUM_ITERATIONS = 64;
// Focal, nearest raw depth, available, limit reached, boundary, rounds, nearest fitted depth.
export const IMAGE_GEOMETRY_CAMERA_WORDS = 7;
// Relative squared sine between the two scaled projection Jacobian columns.
const CAMERA_MINIMUM_RELATIVE_RANK = 1e-10;
const CAMERA_LOG_TOLERANCE = 0.0001;

export function getImageGeometryCameraKernel(
  width: number,
  height: number,
  maximumIterations: number
) {
  const span = `vec2f(${width}.0, ${height}.0) / length(vec2f(${width}.0, ${height}.0))`;
  return {
    invocationCount: IMAGE_GEOMETRY_WORKGROUP_SIZE,
    cooperative: true,
    declarations: /* wgsl */ `
${IMAGE_GEOMETRY_FINITE_VECTOR_WGSL}
${IMAGE_GEOMETRY_MASK_WGSL}
${IMAGE_GEOMETRY_RATIO_WGSL}
${IMAGE_GEOMETRY_UV_WGSL}
const LANES = ${IMAGE_GEOMETRY_WORKGROUP_SIZE}u;
const SAMPLE_AXIS = ${IMAGE_GEOMETRY_CAMERA_SAMPLE_AXIS}u;
const SAMPLE_COUNT = SAMPLE_AXIS * SAMPLE_AXIS;
const IMAGE_SIZE = vec2u(${width}u, ${height}u);
const COARSE_INTERVALS = ${CAMERA_COARSE_INTERVALS}u;
const INTERVAL_SUBDIVISIONS = ${CAMERA_INTERVAL_SUBDIVISIONS}u;
const REFINEMENT_ROUNDS = ${maximumIterations}u;
const COST_LIMIT = 3.402823e38;
var<workgroup> partial: array<vec4f, LANES>;
var<workgroup> cameraImageFlags: u32;

fn getPixel(sample: u32) -> u32 {
  let column = sample % SAMPLE_AXIS;
  let row = sample / SAMPLE_AXIS;
  let x = column * IMAGE_SIZE.x / SAMPLE_AXIS;
  let y = row * IMAGE_SIZE.y / SAMPLE_AXIS;
  return y * IMAGE_SIZE.x + x;
}

fn getPoint(pixel: u32) -> vec3f {
  let base = pointsOffset + 4u * pixel;
  return vec3f(points[base], points[base + 1u], points[base + 2u]);
}

fn keepPoint(pixel: u32, point: vec3f) -> bool {
  let maskLogit = points[pointsOffset + 4u * pixel + 3u];
  return finiteVector(point) && point.z > 0.0 && keepImageGeometryMask(maskLogit);
}

fn reduceCamera(value: vec4f, lane: u32, extrema: bool) -> vec4f {
  partial[lane] = value;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      let left = partial[lane];
      let right = partial[lane + stride];
      if (extrema) {
        partial[lane] = vec4f(min(left.x, right.x), max(left.yz, right.yz), left.w + right.w);
      } else {
        partial[lane] = left + right;
      }
    }
    workgroupBarrier();
  }
  let result = workgroupUniformLoad(&partial[0]);
  workgroupBarrier();
  return result;
}

fn evaluateCamera(lane: u32, logDistance: f32, minDepth: f32,
    depthMagnitude: f32, lateralMagnitude: f32, compareProjectionGain: bool) -> vec2f {
  let distance = exp(logDistance);
  var moments = vec2f(0.0);
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let q = (point.xy / lateralMagnitude) / ((point.z - minDepth) / depthMagnitude + distance);
      let uv = viewPlane(pixel, IMAGE_SIZE, ${span});
      moments += vec2f(dot(q, q), dot(q, uv));
    }
  }
  let totals = reduceCamera(vec4f(moments, 0.0, 0.0), lane, false);
  if (totals.x <= 0.0 || !finite(totals.x) || totals.y <= 0.0 || !finite(totals.y)) {
    return vec2f(COST_LIMIT, 0.0);
  }
  let focal = totals.y / totals.x;
  if (compareProjectionGain) {
    // The residual sum is sum(dot(uv, uv)) - focal * totals.y. Removing the
    // constant distinguishes weak feasible peaks.
    return vec2f(-focal * totals.y, focal);
  }
  // Direct residuals retain precision when a strong fit drives the cost close to zero.
  var cost = 0.0;
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let q = (point.xy / lateralMagnitude) / ((point.z - minDepth) / depthMagnitude + distance);
      let residual = focal * q - viewPlane(pixel, IMAGE_SIZE, ${span});
      cost += dot(residual, residual);
    }
  }
  let totalCost = reduceCamera(vec4f(cost, 0.0, 0.0, 0.0), lane, false).x;
  return vec2f(select(COST_LIMIT, totalCost, finite(totalCost)), focal);
}

// With q = xy / depth the two Jacobian columns are q and a scalar times q / depth.
// Scaling the inverse depth by distance bounds it by one. The weighted, centered
// second pass measures the independent direction without subtracting large moments.
fn cameraHasRank(lane: u32, distance: f32, minDepth: f32,
    depthMagnitude: f32, lateralMagnitude: f32) -> bool {
  var moments = vec3f(0.0);
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let denominator = (point.z - minDepth) / depthMagnitude + distance;
      let q = (point.xy / lateralMagnitude) / denominator;
      let weight = dot(q, q);
      let inverseDepth = distance / denominator;
      moments += vec3f(weight, weight * inverseDepth, weight * inverseDepth * inverseDepth);
    }
  }
  let totals = reduceCamera(vec4f(moments, 0.0), lane, false);
  if (totals.x <= 0.0 || totals.z <= 0.0 || !finiteVector(totals.xyz)) { return false; }
  let mean = totals.y / totals.x;
  var variance = 0.0;
  for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
    let pixel = getPixel(sample);
    let point = getPoint(pixel);
    if (keepPoint(pixel, point)) {
      let denominator = (point.z - minDepth) / depthMagnitude + distance;
      let q = (point.xy / lateralMagnitude) / denominator;
      let centered = distance / denominator - mean;
      variance += dot(q, q) * centered * centered;
    }
  }
  let independent = reduceCamera(vec4f(variance, 0.0, 0.0, 0.0), lane, false).x;
  return finite(independent) && independent > ${CAMERA_MINIMUM_RELATIVE_RANK} * totals.z;
}
`,
    body: /* wgsl */ `
let lane = localInvocationIndex;
if (lane == 0u) {
  cameraImageFlags = imageFlags[imageFlagsOffset];
}
if (workgroupUniformLoad(&cameraImageFlags) != 0u) {
  if (lane == 0u) {
    for (var component = 0u; component < ${IMAGE_GEOMETRY_CAMERA_WORDS}u; component++) {
      destination[destinationOffset + component] = 0.0;
    }
  }
  return;
}
var range = vec4f(COST_LIMIT, 0.0, 0.0, 0.0);
for (var sample = lane; sample < SAMPLE_COUNT; sample += LANES) {
  let pixel = getPixel(sample);
  let point = getPoint(pixel);
  if (keepPoint(pixel, point)) {
    range = vec4f(min(range.x, point.z), max(range.y, point.z),
      max(range.z, max(abs(point.x), abs(point.y))), range.w + 1.0);
  }
}
range = reduceCamera(range, lane, true);
var result = vec4f(0.0);
var atBoundary = false;
var iterationCount = 0u;
var nearestFittedDepth = 0.0;
if (range.w >= 2.0 && range.z > 0.0 && range.x < range.y) {
  let minDepth = range.x;
  // Search positive depth relative to the nearest sample. Log spacing covers both near and far.
  let start = log(0.000001);
  let end = log(128.0);
  let step = (end - start) / f32(COARSE_INTERVALS);
  var best = vec2f(COST_LIMIT, 0.0);
  var bestLogDistance = start;
  for (var probe = 0u; probe <= COARSE_INTERVALS; probe++) {
    let logDistance = select(start + f32(probe) * step, end, probe == COARSE_INTERVALS);
    let score = evaluateCamera(lane, logDistance, minDepth, range.y, range.z, false);
    if (score.x < best.x) {
      best = score;
      bestLogDistance = logDistance;
    }
  }
  var bracketStep = step;
  // A positive-focal interval can lie strictly between two infeasible coarse probes.
  let needsFallback = best.x == COST_LIMIT;
  if (needsFallback) {
    bracketStep = step / f32(INTERVAL_SUBDIVISIONS);
    for (var probe = 1u; probe < COARSE_INTERVALS * INTERVAL_SUBDIVISIONS; probe++) {
      if (probe % INTERVAL_SUBDIVISIONS == 0u) { continue; }
      let logDistance = start + f32(probe) * bracketStep;
      let score = evaluateCamera(lane, logDistance, minDepth, range.y, range.z, true);
      if (score.x < best.x) {
        best = score;
        bestLogDistance = logDistance;
      }
    }
  }
  var lower = max(start, bestLogDistance - bracketStep);
  var upper = min(end, bestLogDistance + bracketStep);
  for (var round = 0u; round < REFINEMENT_ROUNDS; round++) {
    if (best.x == COST_LIMIT || upper - lower <= ${CAMERA_LOG_TOLERANCE}) { break; }
    iterationCount++;
    let left = mix(lower, upper, 1.0 / 3.0);
    let right = mix(lower, upper, 2.0 / 3.0);
    let leftScore = evaluateCamera(lane, left, minDepth, range.y, range.z, needsFallback);
    let rightScore = evaluateCamera(lane, right, minDepth, range.y, range.z, needsFallback);
    if (leftScore.x < best.x) {
      best = leftScore;
      bestLogDistance = left;
    }
    if (rightScore.x < best.x) {
      best = rightScore;
      bestLogDistance = right;
    }
    if (leftScore.x == COST_LIMIT && rightScore.x == COST_LIMIT) {
      // Keep the known feasible seed even if both refinement probes miss its interval.
      lower = min(left, bestLogDistance);
      upper = max(right, bestLogDistance);
    } else if (leftScore.x <= rightScore.x) { upper = right; }
    else { lower = left; }
  }
  if (best.x < COST_LIMIT) {
    let distance = exp(bestLogDistance);
    if (cameraHasRank(lane, distance, minDepth, range.y, range.z)) {
      let focal = multiplyImageGeometryRatio(best.y, range.y, range.z);
      let fittedDepth = distance * range.y;
      if (focal > 0.0 && finite(focal) && fittedDepth > 0.0 && finite(fittedDepth)) {
        let toleranceReached = upper - lower <= ${CAMERA_LOG_TOLERANCE};
        atBoundary = toleranceReached && (bestLogDistance <= start + ${CAMERA_LOG_TOLERANCE} ||
          bestLogDistance >= end - ${CAMERA_LOG_TOLERANCE});
        let limitReached = !toleranceReached && iterationCount == REFINEMENT_ROUNDS;
        result = vec4f(focal, minDepth, 1.0, select(0.0, 1.0, limitReached));
        nearestFittedDepth = fittedDepth;
      }
    }
  }
}
if (lane == 0u) {
  for (var component = 0u; component < 4u; component++) {
    destination[destinationOffset + component] = result[component];
  }
  destination[destinationOffset + 4u] = select(0.0, 1.0, atBoundary);
  destination[destinationOffset + 5u] = f32(iterationCount);
  destination[destinationOffset + 6u] = nearestFittedDepth;
}
`
  };
}
