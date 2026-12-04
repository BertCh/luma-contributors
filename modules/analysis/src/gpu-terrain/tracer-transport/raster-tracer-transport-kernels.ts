// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {DIFFUSION_SCALE_WGSL} from '../../raster-analysis/raster-diffusion/raster-diffusion-arithmetic-wgsl';
import {
  RUNOFF_DEPTH_ARITHMETIC_WGSL,
  RUNOFF_VOLUME_ARITHMETIC_WGSL
} from '../surface-runoff/terrain-surface-runoff-kernels';
import {
  GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT,
  TRACER_MAXIMUM_FLOAT32,
  TRACER_MINIMUM_NORMAL_FLOAT32,
  TRACER_PARAMETER_SLOT as SLOT
} from './raster-tracer-transport-parameters';

export const TRACER_CELL_WORD_COUNT = 4;
export const TRACER_FACE_WORD_COUNT = 2;
export const TRACER_STATE_WORD_COUNT = 7;
export const TRACER_CONTROL_WORD_COUNT = 5;
export const TRACER_METRIC_COUNT = 8;

export const TRACER_NUMERICS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
const UNLIMITED_DURATION: f32 = ${getWGSLFloatLiteral(TRACER_MAXIMUM_FLOAT32)};
const MINIMUM_DURATION: f32 = ${getWGSLFloatLiteral(TRACER_MINIMUM_NORMAL_FLOAT32)};

fn isNonnegative(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0;
}
`;

export const TRACER_CELL_INFO_WGSL = /* wgsl */ `
fn getCellInfo(cell: u32) -> vec4f {
  let base = cellsOffset + ${TRACER_CELL_WORD_COUNT}u * cell;
  // Depth (-1 for a wall), ground area, original mass per area, invalid-input flag.
  return vec4f(cells[base], cells[base + 1u], cells[base + 2u], cells[base + 3u]);
}

fn getInitialDepth(cell: u32) -> f32 {
  if (cell == NO_CELL) { return -1.0; }
  return cells[cellsOffset + ${TRACER_CELL_WORD_COUNT}u * cell];
}
`;

export const TRACER_CONTROL_WGSL = /* wgsl */ `
const DURATION: u32 = 0u;
const ITERATION_COUNT: u32 = 1u;
const LIMIT_REACHED: u32 = 2u;
const SIMULATED_TIME: u32 = 3u;
const VALID_PLAN: u32 = 4u;
`;

export function getTracerInitializeBody(depth: GPURasterBufferBand<'float32'>): string {
  const noData = depth.noDataValue;
  const signaledMissing =
    noData === undefined || Number.isNaN(noData)
      ? ''
      : ` || rawDepth == ${getWGSLFloatLiteral(noData)}`;
  const masked = depth.validity ? 'depthValidity[depthValidityOffset + index] == 0u || ' : '';
  return /* wgsl */ `
  let rawDepth = depthValues[depthValuesOffset + index];
  let missing = ${masked}isNanValue(rawDepth)${signaledMissing};
  var depth = -1.0;
  var invalidDepth = false;
  if (!missing) {
    let calibrated = rawDepth * ${getWGSLFloatLiteral(depth.scale ?? 1)} +
      ${getWGSLFloatLiteral(depth.offset ?? 0)};
    invalidDepth = !isFiniteValue(rawDepth) || !isNonnegative(calibrated);
    if (!invalidDepth) { depth = calibrated; }
  }
  let area = getCellArea(index);
  let validArea = isFiniteValue(area) && area > 0.0;
  let rawMass = initialMass[initialMassOffset + index];
  let finiteMass = isFiniteValue(rawMass);
  let mass = select(0.0, rawMass, finiteMass);
  let cellAddress = cellsOffset + ${TRACER_CELL_WORD_COUNT}u * index;
  cells[cellAddress] = depth;
  cells[cellAddress + 1u] = select(0.0, area, validArea);
  cells[cellAddress + 2u] = mass;
  cells[cellAddress + 3u] = select(0.0, 1.0, invalidDepth || !validArea || !finiteMass);
  let stateAddress = stateOffset + ${TRACER_STATE_WORD_COUNT}u * index;
  state[stateAddress] = mass;
  state[stateAddress + 1u] = 0.0;
  state[stateAddress + 2u] = depth;
  state[stateAddress + 3u] = 0.0;
  state[stateAddress + 4u] = 0.0;
  state[stateAddress + 5u] = 0.0;
  state[stateAddress + 6u] = 0.0;
`;
}

export const TRACER_DEPTH_INPUT_WGSL = IS_NAN_VALUE_WGSL;

/** Periodic cells on either side of a seam use the same face address and orientation. */
export function getPeriodicTracerGridWGSL(width: number, height: number): string {
  return /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CELL_COUNT: u32 = ${width * height}u;
const COLUMN_FACE_COUNT: u32 = ${(width + 1) * height}u;
const NO_CELL: u32 = 0xffffffffu;

fn getCellFaces(cell: u32) -> vec4u {
  let row = cell / WIDTH;
  let column = cell % WIDTH;
  let columnFaceStart = row * (WIDTH + 1u);
  return vec4u(
    columnFaceStart + column,
    columnFaceStart + (column + 1u) % WIDTH,
    COLUMN_FACE_COUNT + row * WIDTH + column,
    COLUMN_FACE_COUNT + (row + 1u) % HEIGHT * WIDTH + column
  );
}

fn getFaceCells(face: u32) -> vec2u {
  if (face < COLUMN_FACE_COUNT) {
    let column = face % (WIDTH + 1u);
    let rowStart = face / (WIDTH + 1u) * WIDTH;
    return vec2u(rowStart + (column + WIDTH - 1u) % WIDTH, rowStart + column);
  }
  let rowFace = face - COLUMN_FACE_COUNT;
  let row = rowFace / WIDTH;
  let column = rowFace % WIDTH;
  return vec2u((row + HEIGHT - 1u) % HEIGHT * WIDTH + column, row * WIDTH + column);
}

fn isDuplicateSeamFace(face: u32) -> bool {
  if (face < COLUMN_FACE_COUNT) { return face % (WIDTH + 1u) == WIDTH; }
  return (face - COLUMN_FACE_COUNT) / WIDTH == HEIGHT;
}
`;
}

export function getTracerFaceBody(open: boolean, continuity: boolean, periodic: boolean): string {
  return /* wgsl */ `
  let address = faceInfoOffset + ${TRACER_FACE_WORD_COUNT}u * index;
  faceInfo[address] = 0.0;
  faceInfo[address + 1u] = 0.0;
  ${periodic ? 'if (isDuplicateSeamFace(index)) { return; }' : ''}
  let neighbors = getFaceCells(index);
  let atBoundary = ${periodic ? 'false' : 'any(neighbors == vec2u(NO_CELL))'};
  ${open || periodic ? '' : 'if (atBoundary) { return; }'}
  let first = getInitialDepth(neighbors.x);
  let second = getInitialDepth(neighbors.y);
  if ((neighbors.x != NO_CELL && first < 0.0) ||
      (neighbors.y != NO_CELL && second < 0.0)) { return; }

  var discharge = 0.0;
  if (index < COLUMN_FACE_COUNT) {
    discharge = dischargeX[dischargeXOffset + index];
  } else {
    discharge = dischargeY[dischargeYOffset + index - COLUMN_FACE_COUNT];
  }
  if (!isFiniteValue(discharge)) {
    faceInfo[address] = getNaN();
    return;
  }
  ${
    continuity
      ? 'faceInfo[address] = discharge;'
      : /* wgsl */ `
  let dryDepth = settings[settingsOffset + ${SLOT.dryDepth}u];
  let donor = select(neighbors.y, neighbors.x, discharge > 0.0);
  if (donor == NO_CELL || getInitialDepth(donor) > dryDepth) { faceInfo[address] = discharge; }`
  }

  let diffusivity = settings[settingsOffset + ${SLOT.diffusivity}u];
  if (!atBoundary && diffusivity > 0.0 ${continuity ? '' : '&& first > dryDepth && second > dryDepth'}) {
    // Keep the geometric coefficient separate from water depth, which can change at each stage.
    let geometry = getFaceGeometry(index, neighbors);
    let conductance = getTracerScaledRatio(diffusivity, geometry.x, geometry.y);
    faceInfo[address + 1u] = select(getNaN(), conductance, isNonnegative(conductance));
  }
`;
}

export const TRACER_FACE_INFO_WGSL = /* wgsl */ `
fn getFaceInfo(face: u32) -> vec2f {
  let address = faceInfoOffset + ${TRACER_FACE_WORD_COUNT}u * face;
  // Signed volumetric discharge (m³/s) and the geometric diffusion coefficient (m²/s).
  return vec2f(faceInfo[address], faceInfo[address + 1u]);
}
`;

export const TRACER_SCALED_ARITHMETIC_WGSL =
  DIFFUSION_SCALE_WGSL +
  /* wgsl */ `
fn normalizeTracerParts(fraction: f32, exponent: i32) -> DiffusionFloatParts {
  let parts = splitDiffusionFloat(fraction);
  return DiffusionFloatParts(parts.fraction, parts.exponent + exponent);
}

fn getTracerRatioParts(first: f32, second: f32, divisor: f32) -> DiffusionFloatParts {
  let firstParts = splitDiffusionFloat(first);
  let secondParts = splitDiffusionFloat(second);
  let divisorParts = splitDiffusionFloat(divisor);
  return normalizeTracerParts(
    (firstParts.fraction * secondParts.fraction) / divisorParts.fraction,
    firstParts.exponent + secondParts.exponent - divisorParts.exponent);
}

fn packTracerParts(parts: DiffusionFloatParts) -> f32 {
  let change = scaleDiffusionFloat(parts.fraction, parts.exponent);
  return select(getNaN(), change.value, change.valid != 0u);
}

fn getTracerScaledRatio(first: f32, second: f32, divisor: f32) -> f32 {
  return packTracerParts(getTracerRatioParts(first, second, divisor));
}

fn getTracerPartsAtExponent(parts: DiffusionFloatParts, exponent: i32) -> f32 {
  return scaleDiffusionFloat(parts.fraction, parts.exponent - exponent).value;
}

fn addTracerRates(first: DiffusionFloatParts, second: DiffusionFloatParts) -> DiffusionFloatParts {
  if (first.fraction == 0.0) { return second; }
  if (second.fraction == 0.0) { return first; }
  let exponent = max(first.exponent, second.exponent);
  return normalizeTracerParts(
    getTracerPartsAtExponent(first, exponent) + getTracerPartsAtExponent(second, exponent),
    exponent);
}

fn getTracerStableDuration(area: f32, rate: DiffusionFloatParts) -> f32 {
  let areaParts = splitDiffusionFloat(area);
  let duration = scaleDiffusionFloat(
    (${GPU_RASTER_TRACER_TRANSPORT_COURANT_LIMIT} * areaParts.fraction) / rate.fraction,
    areaParts.exponent - rate.exponent);
  return select(UNLIMITED_DURATION, duration.value, duration.valid != 0u);
}
`;

export const TRACER_WATER_FACES_WGSL = /* wgsl */ `
fn getWaterDischarges(faces: vec4u) -> vec4f {
  return vec4f(getFaceInfo(faces.x).x, getFaceInfo(faces.y).x,
    getFaceInfo(faces.z).x, getFaceInfo(faces.w).x);
}

fn getNetWaterDischarge(discharges: vec4f) -> f32 {
  return (discharges.x - discharges.y) + (discharges.z - discharges.w);
}
`;

export function getTracerStabilityBody(muscl: boolean, continuity: boolean): string {
  return /* wgsl */ `
  let cell = getCellInfo(index);
  terms[termsOffset + index] = 0.0;
  if (cell.w != 0.0) { return; }
  let faces = getCellFaces(index);
  let discharges = getWaterDischarges(faces);
  let conductances = vec4f(getFaceInfo(faces.x).y, getFaceInfo(faces.y).y,
    getFaceInfo(faces.z).y, getFaceInfo(faces.w).y);
  if (!isFiniteValue(discharges.x) || !isFiniteValue(discharges.y) ||
      !isFiniteValue(discharges.z) || !isFiniteValue(discharges.w) ||
      !isFiniteValue(conductances.x) || !isFiniteValue(conductances.y) ||
      !isFiniteValue(conductances.z) || !isFiniteValue(conductances.w)) { return; }
  let dryDepth = settings[settingsOffset + ${SLOT.dryDepth}u];
  var stableDuration = UNLIMITED_DURATION;
  var minimumDepth = cell.x;
  var maximumDepth = cell.x;
  ${
    continuity
      ? /* wgsl */ `
  if (cell.x >= 0.0) {
    let requested = settings[settingsOffset + ${SLOT.timeStep}u];
    if (!isNonnegative(requested)) { return; }
    let depthChange = getTracerScaledRatio(requested, getNetWaterDischarge(discharges), cell.y);
    let endDepth = cell.x + depthChange;
    let depthRoundoff = 9.5367431640625e-7 * max(cell.x, abs(depthChange));
    if (!isFiniteValue(endDepth) || endDepth < -depthRoundoff) { return; }
    maximumDepth = max(cell.x, endDepth);
    minimumDepth = max(min(cell.x, endDepth), max(dryDepth, MINIMUM_DURATION));
  }`
      : ''
  }
  if (maximumDepth > dryDepth) {
    let outward = max(discharges * vec4f(-1.0, 1.0, -1.0, 1.0), vec4f(0.0));
    ${
      continuity
        ? /* wgsl */ `
    // min(h_first,h_second)/h_cell is at most one at every eligible stage.
    let diffusionDepths = vec4f(minimumDepth);`
        : /* wgsl */ `
    let neighbors = vec4f(
      getInitialDepth(getFaceCells(faces.x).x), getInitialDepth(getFaceCells(faces.y).y),
      getInitialDepth(getFaceCells(faces.z).x), getInitialDepth(getFaceCells(faces.w).y));
    let diffusionDepths = max(vec4f(0.0), min(vec4f(minimumDepth), neighbors));`
    }
    // Divide out donor depth before calculating the duration. Keep exponents through the
    // sum so shallow layers and tiny or large discharges do not distort the Courant limit.
    var lossRate = DiffusionFloatParts(0.0, 0);
    for (var face = 0u; face < 4u; face += 1u) {
      // A minmod-reconstructed outgoing concentration is at most 1.5 times its donor average.
      let advection = getTracerRatioParts(outward[face], ${muscl ? '1.5' : '1.0'}, minimumDepth);
      let diffusion = getTracerRatioParts(conductances[face], diffusionDepths[face], minimumDepth);
      lossRate = addTracerRates(addTracerRates(lossRate, advection), diffusion);
    }
    if (lossRate.fraction > 0.0) {
      stableDuration = getTracerStableDuration(cell.y, lossRate);
    }
  }
  terms[termsOffset + index] = stableDuration;
`;
}

export function getTracerPlanBody(maximumIterations: number, geographic: boolean): string {
  return /* wgsl */ `
  control[controlOffset + DURATION] = 0.0;
  control[controlOffset + ITERATION_COUNT] = 0.0;
  control[controlOffset + LIMIT_REACHED] = 0.0;
  control[controlOffset + SIMULATED_TIME] = 0.0;
  control[controlOffset + VALID_PLAN] = 0.0;
  let requested = settings[settingsOffset + ${SLOT.timeStep}u];
  let inflow = settings[settingsOffset + ${SLOT.inflowConcentration}u];
  let stableDuration = minimumDuration[minimumDurationOffset];
  let validGeometry = settings[settingsOffset] > 0.0 && settings[settingsOffset + 1u] > 0.0 &&
    isFiniteValue(settings[settingsOffset]) && isFiniteValue(settings[settingsOffset + 1u]) &&
    isFiniteValue(settings[settingsOffset + 2u]) && isFiniteValue(settings[settingsOffset + 3u])
    ${geographic ? '&& abs(settings[settingsOffset + 2u]) <= 90.0 && abs(settings[settingsOffset + 3u]) <= 90.0' : ''};
  if (!validGeometry || !isFiniteValue(requested) || requested < MINIMUM_DURATION ||
      !isNonnegative(settings[settingsOffset + ${SLOT.diffusivity}u]) ||
      !isNonnegative(settings[settingsOffset + ${SLOT.decayRate}u]) ||
      !isNonnegative(settings[settingsOffset + ${SLOT.settlingVelocity}u]) ||
      !isNonnegative(settings[settingsOffset + ${SLOT.dryDepth}u]) ||
      !isNonnegative(settings[settingsOffset + ${SLOT.maximumConcentration}u]) ||
      !isNonnegative(settings[settingsOffset + ${SLOT.boundTolerance}u]) ||
      !(inflow == -1.0 || isNonnegative(inflow)) ||
      stableDuration < MINIMUM_DURATION) { return; }

  // Compare against the duration covered by the budget without forming a potentially overflowing
  // Courant number or multiplying a large stable duration by the budget.
  let limited = ${maximumIterations === 0 ? 'true' : `requested / ${maximumIterations}.0 > stableDuration`};
  var iterations = ${maximumIterations}.0;
  var duration = stableDuration;
  if (!limited) {
    iterations = min(${maximumIterations}.0, max(1.0, ceil(requested / stableDuration)));
    duration = requested / iterations;
  }
  if (duration < MINIMUM_DURATION) { return; }
  control[controlOffset + DURATION] = duration;
  control[controlOffset + ITERATION_COUNT] = iterations;
  control[controlOffset + LIMIT_REACHED] = select(0.0, 1.0, limited);
  var elapsed = requested;
  if (limited) { elapsed = iterations * duration; }
  control[controlOffset + SIMULATED_TIME] = elapsed;
  control[controlOffset + VALID_PLAN] = 1.0;
`;
}

const TRACER_STATE_WGSL = /* wgsl */ `
struct TracerState {
  mass: vec2f,
  depth: vec2f,
  ledger: vec3f
}
`;

function getStateLoadWGSL(binding: 'state' | 'trial', functionName = 'getState'): string {
  return /* wgsl */ `
fn ${functionName}(cell: u32) -> TracerState {
  let address = ${binding}Offset + ${TRACER_STATE_WORD_COUNT}u * cell;
  // Mass and depth retain low words. Ledger lanes are gross inflow, outflow and reaction loss.
  return TracerState(vec2f(${binding}[address], ${binding}[address + 1u]),
    vec2f(${binding}[address + 2u], ${binding}[address + 3u]),
    vec3f(${binding}[address + 4u], ${binding}[address + 5u], ${binding}[address + 6u]));
}
`;
}

function getStateWriteWGSL(binding: 'state' | 'trial'): string {
  return /* wgsl */ `
fn setState(cell: u32, value: TracerState) {
  let address = ${binding}Offset + ${TRACER_STATE_WORD_COUNT}u * cell;
  ${binding}[address] = value.mass.x;
  ${binding}[address + 1u] = value.mass.y;
  ${binding}[address + 2u] = value.depth.x;
  ${binding}[address + 3u] = value.depth.y;
  ${binding}[address + 4u] = value.ledger.x;
  ${binding}[address + 5u] = value.ledger.y;
  ${binding}[address + 6u] = value.ledger.z;
}
`;
}

const TRACER_STEP_ARITHMETIC_WGSL = /* wgsl */ `
struct TracerSum { high: DiffusionFloatParts, low: DiffusionFloatParts }

fn getTracerPartsSum(first: DiffusionFloatParts, second: DiffusionFloatParts) -> TracerSum {
  let zero = DiffusionFloatParts(0.0, 0);
  if (first.fraction == 0.0) { return TracerSum(second, zero); }
  if (second.fraction == 0.0) { return TracerSum(first, zero); }
  // When the smaller term is entirely below the high word's precision, retain it in its
  // own scale. Otherwise both aligned fractions and their sum are near one.
  if (first.exponent - second.exponent > 26) { return TracerSum(first, second); }
  if (second.exponent - first.exponent > 26) { return TracerSum(second, first); }
  let exponent = max(first.exponent, second.exponent);
  let firstFraction = getTracerPartsAtExponent(first, exponent);
  let secondFraction = getTracerPartsAtExponent(second, exponent);
  let sum = firstFraction + secondFraction;
  let error = getAdditionRoundingError(firstFraction, secondFraction, sum);
  return TracerSum(normalizeTracerParts(sum, exponent), normalizeTracerParts(error, exponent));
}

fn accumulateTracerParts(total: TracerSum, change: DiffusionFloatParts) -> TracerSum {
  let next = getTracerPartsSum(total.high, change);
  let correction = getTracerPartsSum(total.low, next.low).high;
  return getTracerPartsSum(next.high, correction);
}

fn getTracerTransfer(
  duration: f32, carrier: f32, tracerDepth: f32, concentration: f32
) -> DiffusionFloatParts {
  // Advective transfer uses tracerDepth = 1. Diffusive transfer uses the shallower wet depth.
  let timeParts = splitDiffusionFloat(duration);
  let carrierParts = splitDiffusionFloat(carrier);
  let depthParts = splitDiffusionFloat(tracerDepth);
  let concentrationParts = splitDiffusionFloat(concentration);
  return normalizeTracerParts(
    timeParts.fraction * carrierParts.fraction * depthParts.fraction * concentrationParts.fraction,
    timeParts.exponent + carrierParts.exponent + depthParts.exponent + concentrationParts.exponent);
}

fn getTracerAreaChange(transfer: DiffusionFloatParts, area: DiffusionFloatParts) -> DiffusionFloatParts {
  return normalizeTracerParts(transfer.fraction / area.fraction, transfer.exponent - area.exponent);
}

fn getTracerDepth(cell: u32) -> f32 {
  if (cell == NO_CELL) { return -1.0; }
  let depth = getState(cell).depth;
  return depth.x + depth.y;
}
`;

const TRACER_REACTION_WGSL = /* wgsl */ `
// Beyond this exponent even maximum float32 mass rounds below half a minimum subnormal.
const REACTION_EXTINCTION_EXPONENT: f32 = 194.0;

fn attenuateTracerWord(value: f32, exponent: f32) -> f32 {
  if (value == 0.0 || exponent >= REACTION_EXTINCTION_EXPONENT) { return 0.0; }
  // Keep the exponential mantissa near one and apply its binary scale to the mass itself.
  let amount = splitDiffusionFloat(value);
  let power = floor(exponent * 1.4426950408889634);
  let remainder = (exponent - power * 0.693145751953125) - power * 0.000001428606765330187;
  return scaleDiffusionFloat(amount.fraction * exp(-remainder), amount.exponent - i32(power)).value;
}

fn reactTracer(current: TracerState, info: vec4f, duration: f32) -> TracerState {
  if (info.x < 0.0 || !isFiniteValue(current.mass.x) || !isFiniteValue(current.mass.y)) {
    return current;
  }
  let depth = current.depth.x + current.depth.y;
  let velocity = settings[settingsOffset + ${SLOT.settlingVelocity}u];
  var exponent = settings[settingsOffset + ${SLOT.decayRate}u] * duration;
  if (velocity > 0.0 && depth > settings[settingsOffset + ${SLOT.dryDepth}u]) {
    let settling = getTracerScaledRatio(duration, velocity, depth);
    // With finite positive operands an overflowing rate extinguishes any float32 mass.
    exponent += select(REACTION_EXTINCTION_EXPONENT, settling, isFiniteValue(settling));
  }
  if (exponent <= 0.0) { return current; }
  var updated = current;
  if (exponent <= 0.01) {
    // Evaluate 1-exp(-x) as a small-argument series so sub-ulp losses reach the low word.
    let loss = exponent * (1.0 - exponent * (0.5 - exponent * (0.1666666667 - exponent / 24.0)));
    updated.mass = addRunoffChange(current.mass, -(current.mass.x + current.mass.y) * loss);
  } else {
    updated.mass = addRunoffChange(vec2f(attenuateTracerWord(current.mass.x, exponent), 0.0),
      attenuateTracerWord(current.mass.y, exponent));
  }
  let loss = (current.mass.x - updated.mass.x) + (current.mass.y - updated.mass.y);
  updated.ledger.z += loss * info.y;
  return updated;
}
`;

function getTracerAdvectionWGSL(muscl: boolean, open: boolean, continuity: boolean): string {
  const reconstruct = muscl
    ? /* wgsl */ `
fn getReconstructedConcentration(face: u32, donor: u32, positive: bool) -> f32 {
  let center = getFluxConcentration(donor);
  let donorFaces = getCellFaces(donor);
  let horizontal = face < COLUMN_FACE_COUNT;
  let before = getFaceCells(select(donorFaces.z, donorFaces.x, horizontal)).x;
  let after = getFaceCells(select(donorFaces.w, donorFaces.y, horizontal)).y;
  let dryDepth = settings[settingsOffset + ${SLOT.dryDepth}u];
  if (getTracerDepth(before) <= dryDepth || getTracerDepth(after) <= dryDepth) { return center; }
  let backward = center - getFluxConcentration(before);
  let forward = getFluxConcentration(after) - center;
  var slope = 0.0;
  // Test the signs without multiplying two slopes, which can overflow or underflow.
  if ((backward > 0.0 && forward > 0.0) || (backward < 0.0 && forward < 0.0)) {
    slope = select(-1.0, 1.0, backward > 0.0) * min(abs(backward), abs(forward));
  }
  let maximum = settings[settingsOffset + ${SLOT.maximumConcentration}u];
  return clamp(center + select(-0.5, 0.5, positive) * slope, 0.0, maximum);
}
`
    : '';
  const externalDonor = open
    ? /* wgsl */ `
  if (donor == NO_CELL) {
    let inflow = settings[settingsOffset + ${SLOT.inflowConcentration}u];
    let interior = select(neighbors.x, neighbors.y, positive);
    if (inflow < 0.0) { return getFluxConcentration(interior); }
    return min(inflow, settings[settingsOffset + ${SLOT.maximumConcentration}u]);
  }
`
    : '';
  return /* wgsl */ `
fn getFluxConcentration(cell: u32) -> f32 {
  if (cell == NO_CELL) { return 0.0; }
  let stateValue = getState(cell);
  let depth = stateValue.depth.x + stateValue.depth.y;
  if (depth <= settings[settingsOffset + ${SLOT.dryDepth}u]) { return 0.0; }
  return clamp((stateValue.mass.x + stateValue.mass.y) / depth, 0.0,
    settings[settingsOffset + ${SLOT.maximumConcentration}u]);
}
${reconstruct}
fn getAdvectedConcentration(face: u32, neighbors: vec2u, positive: bool) -> f32 {
  let donor = select(neighbors.y, neighbors.x, positive);
  ${externalDonor}
  return ${muscl ? 'getReconstructedConcentration(face, donor, positive)' : 'getFluxConcentration(donor)'};
}

fn getFaceTransfer(face: u32, duration: f32) -> DiffusionFloatParts {
  let carrier = getFaceInfo(face);
  let neighbors = getFaceCells(face);
  var transfer = DiffusionFloatParts(0.0, 0);
  if (carrier.x != 0.0) {
    transfer = getTracerTransfer(duration, carrier.x, 1.0,
      getAdvectedConcentration(face, neighbors, carrier.x > 0.0));
  }
  if (carrier.y != 0.0) {
    let depth = min(getTracerDepth(neighbors.x), getTracerDepth(neighbors.y));
    if (depth > settings[settingsOffset + ${SLOT.dryDepth}u]) {
      let diffusion = getTracerTransfer(duration, carrier.y, depth,
        getFluxConcentration(neighbors.x) - getFluxConcentration(neighbors.y));
      transfer = getTracerPartsSum(transfer, diffusion).high;
    }
  }
  return transfer;
}

fn advanceTracer(cell: u32) -> TracerState {
  var current = getState(cell);
  let info = getCellInfo(cell);
  if (info.x < 0.0 || !isFiniteValue(current.mass.x) || !isFiniteValue(current.mass.y)) {
    return current;
  }
  let duration = control[controlOffset + DURATION];
  let faces = getCellFaces(cell);
  let west = getFaceTransfer(faces.x, duration);
  let east = getFaceTransfer(faces.y, duration);
  let north = getFaceTransfer(faces.z, duration);
  let south = getFaceTransfer(faces.w, duration);
  ${
    open
      ? /* wgsl */ `
  let column = cell % WIDTH;
  let row = cell / WIDTH;
  let boundary = vec4<bool>(column == 0u, column + 1u == WIDTH, row == 0u, row + 1u == HEIGHT);
  let outward = select(vec4f(0.0), vec4f(
    -packTracerParts(west), packTracerParts(east),
    -packTracerParts(north), packTracerParts(south)), boundary);
  let incoming = dot(max(-outward, vec4f(0.0)), vec4f(1.0));
  let outgoing = dot(max(outward, vec4f(0.0)), vec4f(1.0));
  `
      : 'let incoming = 0.0; let outgoing = 0.0;'
  }
  // Keep the face transfers scaled through area division and cancellation. Form the net
  // change before applying it to storage so a balanced inflow cannot overflow a large cell.
  let area = splitDiffusionFloat(info.y);
  let westChange = getTracerAreaChange(west, area);
  let eastChange = getTracerAreaChange(DiffusionFloatParts(-east.fraction, east.exponent), area);
  let northChange = getTracerAreaChange(north, area);
  let southChange = getTracerAreaChange(DiffusionFloatParts(-south.fraction, south.exponent), area);
  var net = accumulateTracerParts(
    getTracerPartsSum(westChange, eastChange), northChange);
  net = accumulateTracerParts(net, southChange);
  let stored = TracerSum(splitDiffusionFloat(current.mass.x), splitDiffusionFloat(current.mass.y));
  let updated = accumulateTracerParts(accumulateTracerParts(stored, net.high), net.low);
  current.mass = vec2f(packTracerParts(updated.high), packTracerParts(updated.low));
  current.ledger += vec3f(incoming, outgoing, 0.0);
  ${
    continuity
      ? /* wgsl */ `
  let waterDischarges = getWaterDischarges(faces);
  current.depth = addRunoffFaceChanges(current.depth, vec4f(
    getTracerScaledRatio(duration, waterDischarges.x, info.y),
    getTracerScaledRatio(duration, -waterDischarges.y, info.y),
    getTracerScaledRatio(duration, waterDischarges.z, info.y),
    getTracerScaledRatio(duration, -waterDischarges.w, info.y)));`
      : ''
  }
  return current;
}
`;
}

export function getTracerStepWGSL(
  muscl: boolean,
  open: boolean,
  continuity: boolean,
  commit: boolean
): {declarations: string; body: string} {
  const advection = !commit || muscl;
  const declarations =
    TRACER_NUMERICS_WGSL +
    TRACER_SCALED_ARITHMETIC_WGSL +
    RUNOFF_DEPTH_ARITHMETIC_WGSL +
    TRACER_CELL_INFO_WGSL +
    TRACER_CONTROL_WGSL +
    TRACER_STATE_WGSL +
    getStateLoadWGSL(commit ? 'trial' : 'state') +
    getStateWriteWGSL(commit ? 'state' : 'trial') +
    (advection
      ? TRACER_FACE_INFO_WGSL +
        (continuity ? TRACER_WATER_FACES_WGSL + RUNOFF_VOLUME_ARITHMETIC_WGSL : '') +
        TRACER_STEP_ARITHMETIC_WGSL +
        getTracerAdvectionWGSL(muscl, open, continuity)
      : '') +
    (commit ? TRACER_REACTION_WGSL : '') +
    (commit && muscl ? getStateLoadWGSL('state', 'getOriginalState') : '');
  const reaction = /* wgsl */ `
  let duration = control[controlOffset + DURATION];
  setState(index, reactTracer(transported, getCellInfo(index), duration));`;
  const body = !commit
    ? 'setState(index, advanceTracer(index));'
    : muscl
      ? /* wgsl */ `
  let original = getOriginalState(index);
  let advanced = advanceTracer(index);
  var transported = original;
  // Advance the high and low words together without losing small conservative changes.
  transported.mass = addRunoffChange(addRunoffChange(original.mass,
    0.5 * (advanced.mass.x - original.mass.x)), 0.5 * (advanced.mass.y - original.mass.y));
  ${
    continuity
      ? /* wgsl */ `
  transported.depth = addRunoffChange(addRunoffChange(original.depth,
    0.5 * (advanced.depth.x - original.depth.x)), 0.5 * (advanced.depth.y - original.depth.y));`
      : ''
  }
  transported.ledger = 0.5 * original.ledger + 0.5 * advanced.ledger;
  ${reaction}`
      : /* wgsl */ `
  let transported = getState(index);
  ${reaction}`;
  return {declarations, body};
}

export const TRACER_PUBLISH_CELLS_WGSL =
  TRACER_NUMERICS_WGSL +
  TRACER_CELL_INFO_WGSL +
  TRACER_CONTROL_WGSL +
  TRACER_STATE_WGSL +
  getStateLoadWGSL('state');

export const TRACER_PUBLISH_CELLS_BODY = /* wgsl */ `
  let cell = getCellInfo(index);
  let transported = getState(index);
  let depth = transported.depth.x + transported.depth.y;
  let wet = depth > settings[settingsOffset + ${SLOT.dryDepth}u];
  let validPlan = control[controlOffset + VALID_PLAN] != 0.0;
  let mass = transported.mass.x + transported.mass.y;
  var concentration = getNaN();
  var usableConcentration = false;
  if (validPlan && wet && isFiniteValue(mass)) {
    concentration = mass / depth;
    usableConcentration = isFiniteValue(concentration);
  }
  outputMass[outputMassOffset + index] = mass;
  outputConcentration[outputConcentrationOffset + index] = select(getNaN(), concentration, usableConcentration);
  outputValidity[outputValidityOffset + index] = select(0u, 1u, usableConcentration);

  var boundViolation = false;
  if (usableConcentration) {
    let tolerance = settings[settingsOffset + ${SLOT.boundTolerance}u];
    let maximum = settings[settingsOffset + ${SLOT.maximumConcentration}u];
    boundViolation = concentration < -tolerance || concentration - maximum > tolerance;
  }

  let initialMass = cell.z * cell.y;
  let totalMass = mass * cell.y;
  let reactionLoss = transported.ledger.z;
  // Use the published per-area mass, subtracting before forming the integrated difference.
  let storageChange = (mass - cell.z) * cell.y;
  let residual = (storageChange + reactionLoss) + (transported.ledger.y - transported.ledger.x);
  let valid = isFiniteValue(initialMass) && isFiniteValue(totalMass) && isFiniteValue(transported.ledger.x) &&
    isFiniteValue(transported.ledger.y) && isFiniteValue(reactionLoss) && isFiniteValue(residual) &&
    isFiniteValue(depth) && (!wet || usableConcentration);
  let metricAddress = metricsOffset + index;
  metrics[metricAddress] = initialMass;
  metrics[metricAddress + CELL_COUNT] = totalMass;
  metrics[metricAddress + 2u * CELL_COUNT] = transported.ledger.x;
  metrics[metricAddress + 3u * CELL_COUNT] = transported.ledger.y;
  metrics[metricAddress + 4u * CELL_COUNT] = reactionLoss;
  metrics[metricAddress + 5u * CELL_COUNT] = residual;
  metrics[metricAddress + 6u * CELL_COUNT] = select(0.0, 1.0, boundViolation);
  metrics[metricAddress + 7u * CELL_COUNT] = select(1.0, 0.0, valid);
`;
