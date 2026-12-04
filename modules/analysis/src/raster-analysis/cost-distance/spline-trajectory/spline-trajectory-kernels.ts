// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  SPLINE_MAXIMUM_MAGNITUDE,
  SPLINE_MAXIMUM_SMOOTHNESS_WEIGHT,
  SPLINE_MAXIMUM_STEP,
  SPLINE_MINIMUM_CELL_SIZE,
  SPLINE_MINIMUM_STEP
} from './spline-trajectory-parameters';

export const SPLINE_STATE_WORDS = 4;
export const SPLINE_STATE_WGSL = /* wgsl */ `
const USABLE: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const MOVED: u32 = 2u;
const CONVERGED: u32 = 3u;
`;

export const SPLINE_SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_MAGNITUDE: f32 = ${SPLINE_MAXIMUM_MAGNITUDE}.0;
const MINIMUM_CELL_SIZE: f32 = ${SPLINE_MINIMUM_CELL_SIZE};
const MINIMUM_STEP: f32 = ${SPLINE_MINIMUM_STEP};
const MAXIMUM_STEP: f32 = ${SPLINE_MAXIMUM_STEP}.0;
const MAXIMUM_SMOOTHNESS_WEIGHT: f32 = ${SPLINE_MAXIMUM_SMOOTHNESS_WEIGHT}.0;

fn getSetting(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn getFirstCenter() -> vec2<f32> {
  return vec2<f32>(getSetting(0u), getSetting(1u));
}
fn getLastCenter() -> vec2<f32> {
  return vec2<f32>(getSetting(2u), getSetting(3u));
}
fn getGridMaximum() -> vec2<f32> {
  return vec2<f32>(f32(WIDTH - 1u), f32(HEIGHT - 1u));
}
fn getCellStep() -> vec2<f32> {
  return (getLastCenter() - getFirstCenter()) / getGridMaximum();
}
fn projectControl(point: vec2<f32>) -> vec2<f32> {
  return clamp(point, min(getFirstCenter(), getLastCenter()), max(getFirstCenter(), getLastCenter()));
}
fn boundedValue(value: f32, lower: f32, upper: f32) -> bool {
  return isFiniteValue(value) && value >= lower && value <= upper;
}
fn usableSettings() -> bool {
  let firstCenter = getFirstCenter();
  let lastCenter = getLastCenter();
  let magnitude = max(abs(firstCenter), abs(lastCenter));
  let step = abs(getCellStep());
  return boundedValue(firstCenter.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(firstCenter.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(lastCenter.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(lastCenter.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(step.x, max(MINIMUM_CELL_SIZE, magnitude.x * MINIMUM_STEP), MAXIMUM_MAGNITUDE) &&
    boundedValue(step.y, max(MINIMUM_CELL_SIZE, magnitude.y * MINIMUM_STEP), MAXIMUM_MAGNITUDE) &&
    boundedValue(getSetting(4u), MINIMUM_STEP, MAXIMUM_MAGNITUDE) &&
    boundedValue(getSetting(5u), 0.0, MAXIMUM_SMOOTHNESS_WEIGHT) &&
    boundedValue(getSetting(6u), MINIMUM_STEP, MAXIMUM_STEP) &&
    boundedValue(getSetting(7u), 0.0, MAXIMUM_MAGNITUDE);
}
`;

export const SPLINE_CONTROL_WGSL = /* wgsl */ `
fn loadControl(index: u32) -> vec2<f32> {
  let word = controlsOffset + POSITION_WORDS * index;
  return vec2<f32>(controls[word], controls[word + 1u]);
}
`;

export const SPLINE_BASIS_WGSL = /* wgsl */ `
struct SplineBasis {
  weights: vec4<f32>,
  slopes: vec4<f32>,
  curvatures: vec4<f32>,
};
struct SplinePoint {
  position: vec2<f32>,
  slope: vec2<f32>,
  curvature: vec2<f32>,
};
fn getSpanCount() -> u32 {
  return CONTROL_COUNT - 3u;
}
fn getSpan(sampleIndex: u32) -> u32 {
  return min(sampleIndex / SAMPLES_PER_SPAN, getSpanCount() - 1u);
}
fn getKnot(knotIndex: u32) -> f32 {
  return f32(clamp(i32(knotIndex) - 3, 0, i32(getSpanCount())));
}

// Cox–de Boor recurrence on the four controls supported by this span. Differentiate each
// linear factor by the product rule. Repeated end knots have zero-width terms and vanish.
fn getBasis(sampleIndex: u32, span: u32) -> SplineBasis {
  let coordinate = f32(sampleIndex) / f32(SAMPLES_PER_SPAN);
  var lower = SplineBasis(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(0.0), vec4<f32>(0.0));
  for (var degree = 1u; degree <= 3u; degree++) {
    var current = SplineBasis(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    for (var lane = 0u; lane < 4u; lane++) {
      let knotIndex = span + lane;
      let firstKnot = getKnot(knotIndex);
      let lastKnot = getKnot(knotIndex + degree);
      let width = lastKnot - firstKnot;
      if (width > 0.0) {
        let weight = (coordinate - firstKnot) / width;
        current.weights[lane] = weight * lower.weights[lane];
        current.slopes[lane] = weight * lower.slopes[lane] + lower.weights[lane] / width;
        current.curvatures[lane] = weight * lower.curvatures[lane] + 2.0 * lower.slopes[lane] / width;
      }
      if (lane < 3u) {
        let nextKnot = getKnot(knotIndex + 1u);
        let endKnot = getKnot(knotIndex + degree + 1u);
        let nextWidth = endKnot - nextKnot;
        if (nextWidth > 0.0) {
          let nextLane = lane + 1u;
          let weight = (endKnot - coordinate) / nextWidth;
          current.weights[lane] += weight * lower.weights[nextLane];
          current.slopes[lane] += weight * lower.slopes[nextLane] - lower.weights[nextLane] / nextWidth;
          current.curvatures[lane] += weight * lower.curvatures[nextLane] - 2.0 * lower.slopes[nextLane] / nextWidth;
        }
      }
    }
    lower = current;
  }
  return lower;
}

fn evaluateSpline(span: u32, basis: SplineBasis) -> SplinePoint {
  let anchor = loadControl(span);
  var result = SplinePoint(anchor, vec2<f32>(0.0), vec2<f32>(0.0));
  // Partition of unity and the zero sums of its derivatives let us use local differences.
  for (var lane = 1u; lane < 4u; lane++) {
    let delta = loadControl(span + lane) - anchor;
    result.position += basis.weights[lane] * delta;
    result.slope += basis.slopes[lane] * delta;
    result.curvature += basis.curvatures[lane] * delta;
  }
  return result;
}
fn evaluateSplineSample(sampleIndex: u32, sampleCount: u32) -> SplinePoint {
  let span = getSpan(sampleIndex);
  var point = evaluateSpline(span, getBasis(sampleIndex, span));
  if (sampleIndex == 0u) {
    point.position = loadControl(0u);
  } else if (sampleIndex + 1u == sampleCount) {
    point.position = loadControl(CONTROL_COUNT - 1u);
  }
  return point;
}
`;

export function getSplineClearanceWGSL(hasValidity: boolean): string {
  return /* wgsl */ `
struct ClearanceTile {
  corners: vec4<f32>,
  usable: bool,
};
fn toRaster(point: vec2<f32>) -> vec2<f32> {
  return ((point - getFirstCenter()) / (getLastCenter() - getFirstCenter())) * getGridMaximum();
}
fn getTileIndex(pixel: vec2<f32>) -> vec2<u32> {
  return min(vec2<u32>(floor(pixel)), vec2<u32>(WIDTH - 2u, HEIGHT - 2u));
}
fn readTile(cell: vec2<u32>) -> ClearanceTile {
  let first = cell.y * WIDTH + cell.x;
  let offsets = vec4<u32>(first, first + 1u, first + WIDTH, first + WIDTH + 1u);
  let corners = vec4<f32>(
    clearance[clearanceOffset + offsets.x], clearance[clearanceOffset + offsets.y],
    clearance[clearanceOffset + offsets.z], clearance[clearanceOffset + offsets.w]
  );
  let usable =
    boundedValue(corners.x, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.y, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.z, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE) &&
    boundedValue(corners.w, -MAXIMUM_MAGNITUDE, MAXIMUM_MAGNITUDE)
    ${
      hasValidity
        ? `&&
    clearanceValidity[clearanceValidityOffset + offsets.x] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.y] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.z] != 0u &&
    clearanceValidity[clearanceValidityOffset + offsets.w] != 0u`
        : ''
    };
  return ClearanceTile(corners, usable);
}
fn interpolateClearance(corners: vec4<f32>, fraction: vec2<f32>) -> f32 {
  return mix(mix(corners.x, corners.y, fraction.x), mix(corners.z, corners.w, fraction.x), fraction.y);
}
fn clearanceGradient(corners: vec4<f32>, fraction: vec2<f32>) -> vec2<f32> {
  let pixelGradient = vec2<f32>(
    mix(corners.y - corners.x, corners.w - corners.z, fraction.y),
    mix(corners.z - corners.x, corners.w - corners.y, fraction.x)
  );
  return pixelGradient / getCellStep();
}
`;
}

export const SPLINE_INTERVAL_WGSL = /* wgsl */ `
// Each interval stays inside one knot span. Hermite endpoint data determines its exact cubic
// Bézier hull in real arithmetic. Padding expands the box for float32 evaluation of the hull.
fn intervalIsClear(first: SplinePoint, last: SplinePoint) -> bool {
  let tangentScale = 1.0 / (3.0 * f32(SAMPLES_PER_SPAN));
  let firstPixel = toRaster(first.position);
  let lastPixel = toRaster(last.position);
  let innerFirst = firstPixel + (first.slope / getCellStep()) * tangentScale;
  let innerLast = lastPixel - (last.slope / getCellStep()) * tangentScale;
  let worldMagnitude = max(abs(getFirstCenter()), abs(getLastCenter()));
  let padding = max(vec2<f32>(1.0), worldMagnitude / abs(getCellStep())) * 0.00000095367431640625;
  // The global control polygon already bounds the curve inside the raster.
  let lower = clamp(min(min(firstPixel, lastPixel), min(innerFirst, innerLast)) - padding,
    vec2<f32>(0.0), getGridMaximum());
  let upper = clamp(max(max(firstPixel, lastPixel), max(innerFirst, innerLast)) + padding,
    vec2<f32>(0.0), getGridMaximum());
  let firstTile = getTileIndex(lower);
  let lastTile = getTileIndex(upper);
  if (any(lastTile - firstTile >= vec2<u32>(4u))) {
    return false;
  }
  let minimumClearance = getSetting(4u);
  // A bilinear polynomial on an axis-aligned subrectangle has its minimum at a corner.
  for (var row = firstTile.y; row <= lastTile.y; row++) {
    for (var column = firstTile.x; column <= lastTile.x; column++) {
      let cell = vec2<u32>(column, row);
      let tile = readTile(cell);
      if (!tile.usable) { return false; }
      if (all(tile.corners >= vec4<f32>(minimumClearance))) {
        continue;
      }
      let origin = vec2<f32>(cell);
      let low = max(lower - origin, vec2<f32>(0.0));
      let high = min(upper - origin, vec2<f32>(1.0));
      let minimum = min(
        min(interpolateClearance(tile.corners, low), interpolateClearance(tile.corners, high)),
        min(interpolateClearance(tile.corners, vec2<f32>(low.x, high.y)),
          interpolateClearance(tile.corners, vec2<f32>(high.x, low.y)))
      );
      // Three float32 linear interpolations make one bilinear value. Allow 32 * 2^-23 of
      // the largest input magnitude for their rounded differences, products and sums,
      // including rounding the lower bound itself. Near-threshold tiles remain unresolved.
      let magnitudes = abs(tile.corners);
      let scale = max(minimumClearance,
        max(max(magnitudes.x, magnitudes.y), max(magnitudes.z, magnitudes.w)));
      let lowerBound = minimum - scale * 0.000003814697265625;
      if (lowerBound < minimumClearance) { return false; }
    }
  }
  return true;
}
`;

export const SPLINE_STORE_SAMPLE_WGSL = /* wgsl */ `
${GET_NAN_WGSL}
fn storeSample(sampleIndex: u32, point: SplinePoint, residual: f32, usable: bool) {
  let scale = f32(getSpanCount());
  let word = resultsOffset + RESULT_WORDS * sampleIndex;
  results[word] = point.position.x;
  results[word + 1u] = point.position.y;
  results[word + 2u] = point.slope.x * scale;
  results[word + 3u] = point.slope.y * scale;
  results[word + 4u] = (point.curvature.x * scale) * scale;
  results[word + 5u] = (point.curvature.y * scale) * scale;
  results[word + 6u] = residual;
  results[word + 7u] = select(0.0, 1.0, usable);
}
`;
