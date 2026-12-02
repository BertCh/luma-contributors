// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_FLOW_CARTOGRAM_ASPECT_RATIO,
  MAXIMUM_FLOW_CARTOGRAM_CELL_SIZE,
  MAXIMUM_FLOW_CARTOGRAM_ORIGIN_CELLS,
  MINIMUM_FLOW_CARTOGRAM_CELL_SIZE,
  MINIMUM_FLOW_CARTOGRAM_RELATIVE_DENSITY
} from './flow-cartogram-parameters';

// Bounds on raw densities/weights keep normalization and the area ratio in float32 range.
export const FLOW_VALUE_RANGE_WGSL = /* wgsl */ `
const MINIMUM_POSITIVE_VALUE: f32 = 1e-12;
const MAXIMUM_VALUE: f32 = 1e12;
`;

/** Affine cell sizes for kernels that do not need the raster dimensions. */
export const FLOW_GRID_STEP_WGSL = /* wgsl */ `
fn gridStep() -> vec2f {
  return vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
}
`;

export const FLOW_GRID_WGSL = /* wgsl */ `
${FLOW_GRID_STEP_WGSL}
fn gridOrigin() -> vec2f {
  return vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}

fn toLocalPosition(position: vec2f) -> vec2f {
  let domain = vec2f(f32(WIDTH), f32(HEIGHT));
  return clamp((position - gridOrigin()) / gridStep(), vec2f(0.0), domain);
}
`;

export const FLOW_PARAMETER_VALIDATION_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${FLOW_GRID_WGSL}
fn flowParametersValid() -> bool {
  let origin = gridOrigin();
  let step = gridStep();
  let cellSize = abs(step);
  let smallestSide = min(cellSize.x, cellSize.y);
  let largestSide = max(cellSize.x, cellSize.y);
  let areaTolerance = parameters[parametersOffset + 4u];
  let densityFloor = parameters[parametersOffset + 5u];
  let smoothing = parameters[parametersOffset + 6u];
  let maximumTimeStep = parameters[parametersOffset + 7u];
  return isFiniteValue(origin.x) && isFiniteValue(origin.y) &&
    isFiniteValue(step.x) && isFiniteValue(step.y) && step.x > 0.0 &&
    smallestSide >= ${getWGSLFloatLiteral(MINIMUM_FLOW_CARTOGRAM_CELL_SIZE)} &&
    largestSide <= ${getWGSLFloatLiteral(MAXIMUM_FLOW_CARTOGRAM_CELL_SIZE)} &&
    largestSide <= ${MAXIMUM_FLOW_CARTOGRAM_ASPECT_RATIO}.0 * smallestSide &&
    all(abs(origin) <= ${MAXIMUM_FLOW_CARTOGRAM_ORIGIN_CELLS}.0 * cellSize) &&
    isFiniteValue(areaTolerance) && isFiniteValue(densityFloor) &&
    isFiniteValue(smoothing) && isFiniteValue(maximumTimeStep) &&
    areaTolerance >= 0.0 && areaTolerance <= 0.5 &&
    densityFloor >= ${MINIMUM_FLOW_CARTOGRAM_RELATIVE_DENSITY} && densityFloor <= 1.0 &&
    smoothing >= 0.0 && smoothing <= 1.0 &&
    maximumTimeStep >= 0.00390625 && maximumTimeStep <= 0.25;
}
`;

export const FLOW_GEOMETRY_INITIALIZE_WGSL = /* wgsl */ `
fn invalidOffset(start: u32, finish: u32, index: u32, count: u32, maximum: u32, minimumSpan: u32) -> bool {
  if (index == count) { return start != maximum; }
  return (index == 0u && start != 0u) || finish > maximum ||
    finish < start || finish - start < minimumSpan;
}
`;

export const FLOW_GEOMETRY_INITIALIZE_BODY_WGSL = /* wgsl */ `
var valid = false;
var position = vec2f(0.0);
if (flowParametersValid()) {
  let original = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let start = gridOrigin();
  let end = start + gridStep() * vec2f(f32(WIDTH), f32(HEIGHT));
  valid = isFiniteValue(original.x) && isFiniteValue(original.y) &&
    all(original >= min(start, end)) && all(original <= max(start, end));
  if (valid) { position = toLocalPosition(original); }
}
if (index <= FEATURE_COUNT) {
  let start = featureOffsets[featureOffsetsOffset + index];
  let finish = featureOffsets[featureOffsetsOffset + min(index + 1u, FEATURE_COUNT)];
  valid = !invalidOffset(start, finish, index, FEATURE_COUNT, POLYGON_COUNT, 1u) && valid;
}
if (index <= POLYGON_COUNT) {
  let start = polygonOffsets[polygonOffsetsOffset + index];
  let finish = polygonOffsets[polygonOffsetsOffset + min(index + 1u, POLYGON_COUNT)];
  valid = !invalidOffset(start, finish, index, POLYGON_COUNT, RING_COUNT, 1u) && valid;
}
if (index <= RING_COUNT) {
  let start = ringOffsets[ringOffsetsOffset + index];
  let finish = ringOffsets[ringOffsetsOffset + min(index + 1u, RING_COUNT)];
  valid = !invalidOffset(start, finish, index, RING_COUNT, VERTEX_COUNT, 3u) && valid;
}
points[pointsOffset + 2u * index] = position.x;
points[pointsOffset + 2u * index + 1u] = position.y;
geometryFlags[geometryFlagsOffset + index] = u32(!valid);
`;

export const FLOW_PREPARE_DENSITY_WGSL = /* wgsl */ `
fn loadDensity(column: i32, row: i32) -> f32 {
  let cell = u32(clamp(row, 0, i32(HEIGHT) - 1)) * WIDTH +
    u32(clamp(column, 0, i32(WIDTH) - 1));
  let densityFloor = parameters[parametersOffset + 5u];
  return max(density[densityOffset + cell], densityFloor);
}

fn horizontalBlur(column: i32, row: i32) -> f32 {
  return 0.25 * loadDensity(column - 1, row) + 0.5 * loadDensity(column, row) +
    0.25 * loadDensity(column + 1, row);
}
`;

export const FLOW_SPECTRUM_WGSL = /* wgsl */ `
fn signedFrequency(bin: u32, side: u32) -> f32 {
  return f32(select(i32(bin), i32(bin) - i32(side), bin > side / 2u));
}
fn differenceSymbol(bin: u32, side: u32) -> vec2f {
  let angle = 6.283185307179586 * signedFrequency(bin, side) / f32(side);
  let halfSine = sin(0.5 * angle);
  // Real and imaginary parts of exp(-i*k)-1. Suppress the rounded sine of pi at Nyquist.
  return vec2f(-2.0 * halfSine * halfSine, select(-sin(angle), 0.0, bin == side / 2u));
}
fn multiplyComplex(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(first.x * second.x - first.y * second.y, first.x * second.y + first.y * second.x);
}
`;

export const FLOW_SPECTRUM_BODY_WGSL = /* wgsl */ `
var packedFlux = vec2f(0.0);
if (index != 0u && flowParametersValid()) {
  let step = abs(gridStep());
  let relativeStep = min(step.x, step.y) / step;
  let axisWeight = relativeStep * relativeStep;
  let column = index % FFT_WIDTH;
  let row = index / FFT_WIDTH;
  let differenceX = differenceSymbol(column, FFT_WIDTH);
  let differenceY = differenceSymbol(row, FFT_HEIGHT);
  // Positive Laplacian eigenvalue. A backward gradient followed by a forward
  // divergence gives the exact finite-volume density departure on this lattice.
  let eigenvalue = -2.0 * dot(axisWeight, vec2f(differenceX.x, differenceY.x));
  let potential = vec2f(spectrum[spectrumOffset + 2u * index], spectrum[spectrumOffset + 2u * index + 1u]) / eigenvalue;
  let fluxX = axisWeight.x * multiplyComplex(differenceX, potential);
  let fluxY = axisWeight.y * multiplyComplex(differenceY, potential);
  // The real and imaginary fields become the two face fluxes after one inverse FFT.
  packedFlux = fluxX + vec2f(-fluxY.y, fluxY.x);
}
fluxSpectrum[fluxSpectrumOffset + 2u * index] = packedFlux.x;
fluxSpectrum[fluxSpectrumOffset + 2u * index + 1u] = packedFlux.y;
`;

export const FLOW_SAMPLING_WGSL = /* wgsl */ `
// The scalar density is cell centered. X flux lives at (column, row + 0.5),
// Y flux at (column + 0.5, row). Reflected ghosts supply zero normal flux at both walls.
fn getDensity(column: u32, row: u32) -> f32 {
  return rho[rhoOffset + min(row, HEIGHT - 1u) * WIDTH + min(column, WIDTH - 1u)];
}
fn getFluxX(column: u32, row: u32) -> f32 {
  if (column == 0u || column >= WIDTH) { return 0.0; }
  return flux[fluxOffset + 2u * (min(row, HEIGHT - 1u) * FFT_WIDTH + column)];
}
fn getFluxY(column: u32, row: u32) -> f32 {
  if (row == 0u || row >= HEIGHT) { return 0.0; }
  return flux[fluxOffset + 2u * (row * FFT_WIDTH + min(column, WIDTH - 1u)) + 1u];
}
`;

export const FLOW_VELOCITY_WGSL = /* wgsl */ `
fn interpolate(first: f32, second: f32, third: f32, fourth: f32, fractions: vec2f) -> f32 {
  return mix(mix(first, second, fractions.x), mix(third, fourth, fractions.x), fractions.y);
}
fn sampleFlow(position: vec2f, time: f32) -> vec2f {
  let cellPosition = clamp(position - vec2f(0.5), vec2f(0.0), vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u)));
  let cell = vec2u(cellPosition);
  let face = vec2u(position);
  let cellFraction = cellPosition - vec2f(cell);
  let faceFraction = position - vec2f(face);
  let density = interpolate(
    getDensity(cell.x, cell.y), getDensity(cell.x + 1u, cell.y),
    getDensity(cell.x, cell.y + 1u), getDensity(cell.x + 1u, cell.y + 1u), cellFraction);
  let fluxX = interpolate(
    getFluxX(face.x, cell.y), getFluxX(face.x + 1u, cell.y),
    getFluxX(face.x, cell.y + 1u), getFluxX(face.x + 1u, cell.y + 1u),
    vec2f(faceFraction.x, cellFraction.y));
  let fluxY = interpolate(
    getFluxY(cell.x, face.y), getFluxY(cell.x + 1u, face.y),
    getFluxY(cell.x, face.y + 1u), getFluxY(cell.x + 1u, face.y + 1u),
    vec2f(cellFraction.x, faceFraction.y));
  let mean = state[stateOffset + 4u];
  return vec2f(fluxX, fluxY) / mix(density, mean, time);
}
`;

// Step doubling estimates local spatial integration error in units of cells. All trajectories
// share a step. An accepted step may move at most half a cell along either axis.
export const FLOW_STEP_PROPOSAL_WGSL = /* wgsl */ `
const POSITION_TOLERANCE: f32 = 0.002;
const DISPLACEMENT_BOUND: f32 = 0.5;
const BOUNDARY_TOLERANCE: f32 = 0.00001;

fn getInfinityNorm(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}

fn takeMidpoint(position: vec2f, time: f32, step: f32, domain: vec2f) -> vec2f {
  let midpoint = clamp(position + (0.5 * step) * sampleFlow(position, time), vec2f(0.0), domain);
  return position + step * sampleFlow(midpoint, time + 0.5 * step);
}
`;

export const FLOW_STEP_PROPOSAL_BODY_WGSL = /* wgsl */ `
let coordinates = 2u * index;
let position = vec2f(points[pointsOffset + coordinates], points[pointsOffset + coordinates + 1u]);
let domain = vec2f(f32(WIDTH), f32(HEIGHT));
let time = state[stateOffset];
let step = state[stateOffset + 1u] - time;
let halfStep = 0.5 * step;
let coarse = takeMidpoint(position, time, step, domain);
let firstHalf = takeMidpoint(position, time, halfStep, domain);
let refined = takeMidpoint(clamp(firstHalf, vec2f(0.0), domain), time + halfStep, halfStep, domain);
let bounded = clamp(refined, vec2f(0.0), domain);
let boundaryError = max(
  getInfinityNorm(firstHalf - clamp(firstHalf, vec2f(0.0), domain)),
  getInfinityNorm(refined - bounded)
);
let error = max(
  max(getInfinityNorm(refined - coarse) / POSITION_TOLERANCE,
      getInfinityNorm(refined - position) / DISPLACEMENT_BOUND),
  boundaryError / BOUNDARY_TOLERANCE
);
stepErrors[stepErrorsOffset + index] = error;
proposal[proposalOffset + coordinates] = bounded.x;
proposal[proposalOffset + coordinates + 1u] = bounded.y;
`;
