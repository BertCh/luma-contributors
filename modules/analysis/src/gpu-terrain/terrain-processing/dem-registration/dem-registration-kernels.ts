// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getDenseCholeskyWGSL} from '../../../analysis-core/kernels/dense-solve-wgsl';

export const DEM_REGISTRATION_STATE_WORD_COUNT = 15;
/** Plane intercept for tilt, or the last pre-update residual median for iterative Nuth–Kääb. */
export const DEM_REGISTRATION_INTERCEPT_WORD = 2;
export const DEM_REGISTRATION_STATE_WGSL = /* wgsl */ `
const COLUMN_SHIFT: u32 = 0u;
const ROW_SHIFT: u32 = 1u;
const INTERCEPT: u32 = ${DEM_REGISTRATION_INTERCEPT_WORD}u;
const COLUMN_TILT: u32 = 3u;
const ROW_TILT: u32 = 4u;
const USABLE: u32 = 5u;
const ITERATIONS: u32 = 6u;
const CONVERGED: u32 = 7u;
const BEST_SCORE: u32 = 8u;
const WORST_SCORE: u32 = 9u;
const SETTING: u32 = 10u;
const MAP_00: u32 = 11u;
const MAP_01: u32 = 12u;
const MAP_10: u32 = 13u;
const MAP_11: u32 = 14u;

fn getStateFloat(word: u32) -> f32 { return bitcast<f32>(state[stateOffset + word]); }
fn mapAffine(vector: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(
    dot(vec2<f32>(getStateFloat(MAP_00), getStateFloat(MAP_01)), vector),
    dot(vec2<f32>(getStateFloat(MAP_10), getStateFloat(MAP_11)), vector)
  );
}
fn getPullShift() -> vec2<f32> {
  return vec2<f32>(getStateFloat(COLUMN_SHIFT), getStateFloat(ROW_SHIFT));
}
`;

export const DEM_REGISTRATION_CELL_COORDINATES_WGSL = /* wgsl */ `
override GRID_WIDTH: u32;
fn getCellCoordinates(cell: u32) -> vec2<u32> {
  return vec2<u32>(cell % GRID_WIDTH, cell / GRID_WIDTH);
}
`;

export const DEM_REGISTRATION_GRID_WGSL = /* wgsl */ `
${DEM_REGISTRATION_CELL_COORDINATES_WGSL}
override GRID_HEIGHT: u32;
fn getRasterCenter() -> vec2<f32> {
  return 0.5 * vec2<f32>(f32(GRID_WIDTH - 1u), f32(GRID_HEIGHT - 1u));
}
`;

export const NUTH_KAAB_CONVERGENCE_WGSL = /* wgsl */ `
fn hasNuthKaabConverged(iterationCount: u32, stepLength: f32, tolerance: f32) -> bool {
  return iterationCount >= 3u && stepLength < tolerance;
}
`;

export const DEM_REGISTRATION_RESAMPLE_WGSL = /* wgsl */ `
// Split shift from cell coordinates before converting to integers. A small subpixel
// fraction survives at the far edge of a large raster. Zero-weight taps need no data.
fn sampleMoving(cell: u32, pullShift: vec2<f32>) -> f32 {
  let wholeShift = floor(pullShift);
  let fraction = pullShift - wholeShift;
  let low = vec2<i32>(getCellCoordinates(cell)) + vec2<i32>(wholeShift);
  let high = low + vec2<i32>(i32(fraction.x > 0.0), i32(fraction.y > 0.0));
  if (any(low < vec2<i32>(0)) || any(high >= vec2<i32>(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) {
    return getNaN();
  }
  let lowIndex = u32(low.y) * GRID_WIDTH + u32(low.x);
  let highIndex = u32(high.y) * GRID_WIDTH + u32(high.x);
  let upperLeft = moving[movingOffset + lowIndex];
  let upperRight = moving[movingOffset + u32(low.y) * GRID_WIDTH + u32(high.x)];
  let lowerLeft = moving[movingOffset + u32(high.y) * GRID_WIDTH + u32(low.x)];
  let lowerRight = moving[movingOffset + highIndex];
  if (!isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return getNaN();
  }
  if (all(fraction == vec2<f32>(0.0))) { return upperLeft; }
  return mix(mix(upperLeft, upperRight, fraction.x), mix(lowerLeft, lowerRight, fraction.x), fraction.y);
}
`;

export const DEM_REGISTRATION_GRADIENT_WGSL = /* wgsl */ `
// np.gradient convention on the reference DEM: central differences in the interior and
// first-order one-sided differences at the outer edge. A missing stencil value excludes the cell.
fn getReferenceGradient(cell: u32) -> vec2<f32> {
  let position = getCellCoordinates(cell);
  let left = u32(position.x > 0u);
  let right = u32(position.x + 1u < GRID_WIDTH);
  let above = u32(position.y > 0u);
  let below = u32(position.y + 1u < GRID_HEIGHT);
  let west = reference[referenceOffset + cell - left];
  let east = reference[referenceOffset + cell + right];
  let north = reference[referenceOffset + cell - above * GRID_WIDTH];
  let south = reference[referenceOffset + cell + below * GRID_WIDTH];
  if (!isFiniteValue(west) || !isFiniteValue(east) || !isFiniteValue(north) || !isFiniteValue(south)) {
    return vec2<f32>(getNaN());
  }
  return vec2<f32>((east - west) / f32(left + right), (south - north) / f32(above + below));
}
`;

// Nine column-major planes: the six lower-triangle entries of X'X and the three
// entries of X'y. A row is [1, first, second].
export const DEM_REGISTRATION_MOMENT_COUNT = 9;
export const DEM_REGISTRATION_MOMENTS_WGSL = /* wgsl */ `
override CELL_COUNT: u32;
fn storeMoments(cell: u32, predictors: vec2<f32>, value: f32) {
  let base = momentsOffset + cell;
  let valid = all(vec2<bool>(isFiniteValue(predictors.x), isFiniteValue(predictors.y))) &&
              isFiniteValue(value);
  let first = select(0.0, predictors.x, valid);
  let second = select(0.0, predictors.y, valid);
  let response = select(0.0, value, valid);
  moments[base] = f32(valid);
  moments[base + CELL_COUNT] = first;
  moments[base + 2u * CELL_COUNT] = second;
  moments[base + 3u * CELL_COUNT] = first * first;
  moments[base + 4u * CELL_COUNT] = first * second;
  moments[base + 5u * CELL_COUNT] = second * second;
  moments[base + 6u * CELL_COUNT] = response;
  moments[base + 7u * CELL_COUNT] = first * response;
  moments[base + 8u * CELL_COUNT] = second * response;
}
`;

export const DEM_REGISTRATION_SOLVE_WGSL = /* wgsl */ `
${getDenseCholeskyWGSL(3)}
fn solveFit() -> vec3<f32> {
  let count = totals[totalsOffset];
  if (count < 3.0) { return vec3<f32>(getNaN()); }
  var matrix = array<f32, 9>(
    1.0, 0.0, 0.0,
    totals[totalsOffset + 1u] / count, totals[totalsOffset + 3u] / count, 0.0,
    totals[totalsOffset + 2u] / count, totals[totalsOffset + 4u] / count, totals[totalsOffset + 5u] / count
  );
  var response = array<f32, 3>(
    totals[totalsOffset + 6u] / count, totals[totalsOffset + 7u] / count, totals[totalsOffset + 8u] / count
  );
  var factorization = factorDenseCholesky_3(&matrix, 3u, true, 1e-6);
  if (factorization.status != 0u) { return vec3<f32>(getNaN()); }
  if (!solveDenseCholesky_3(&matrix, &factorization, &response)) { return vec3<f32>(getNaN()); }
  return vec3<f32>(response[0], response[1], response[2]);
}
`;

export const MEDIAN_MIDPOINT_WGSL = /* wgsl */ `
fn getMedianMidpoint(lower: f32, upper: f32) -> f32 {
  // Compare words so that opposite signed zeros still use the original averaging rule.
  if (bitcast<u32>(lower) == bitcast<u32>(upper)) { return lower; }
  let sameSign = (lower > 0.0 && upper > 0.0) || (lower < 0.0 && upper < 0.0);
  let largerWord = bitcast<u32>(max(abs(lower), abs(upper)));
  // Overflow can only occur if the larger finite magnitude is at least 2^127. In
  // that binade each word is 2^104 apart. Rounding reaches infinity at half a step
  // below 2^128, so measure the gap to that point without adding the endpoints.
  if (sameSign && largerWord >= 0x7f000000u && largerWord < 0x7f800000u) {
    let gap = (f32(0x7f800000u - largerWord) - 0.5) * 0x1p104;
    if (min(abs(lower), abs(upper)) >= gap) {
      // Metal reassociated half-scaled addition into the overflowing sum.
      return lower + (upper - lower) * 0.5;
    }
  }
  return (lower + upper) * 0.5;
}
`;
