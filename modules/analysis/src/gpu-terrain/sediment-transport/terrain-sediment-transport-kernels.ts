// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  SEDIMENT_CONTROLS,
  SEDIMENT_MAXIMUM_DEPTH,
  SEDIMENT_MAXIMUM_DISCHARGE,
  SEDIMENT_MAXIMUM_ELEVATION,
  SEDIMENT_MAXIMUM_SPACING,
  SEDIMENT_MAXIMUM_VELOCITY,
  SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME,
  SEDIMENT_MINIMUM_SPACING
} from './terrain-sediment-transport-parameters';

export const SEDIMENT_STATE_WORDS = 3; // Bed, suspended thickness, and validity.
// Water depth, two velocity components (or sourced suspension and depth correction), and code.
export const SEDIMENT_FLOW_WORDS = 4;
export const SEDIMENT_FACE_WORDS = 3; // Signed donor fraction, volume, and unit discharge.
export const SEDIMENT_TRIAL_WORDS = 2; // Bed and suspended thickness.
export const SEDIMENT_CONTROL_WORDS = 4; // Run failure, step count, mass tolerance flag, CFL flag.

const literal = getWGSLFloatLiteral;
const controls = Object.entries(SEDIMENT_CONTROLS).map(([name, [slot, , minimum, maximum]]) => ({
  getter: `get${name[0].toUpperCase()}${name.slice(1)}`,
  slot,
  minimum,
  maximum
}));

export const SEDIMENT_SETTINGS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${controls.map(({getter, slot}) => `fn ${getter}() -> f32 { return settings[settingsOffset + ${slot}u]; }`).join('\n')}
fn inRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn hasUsableSettings() -> bool {
  return ${controls
    .map(
      ({getter, minimum, maximum}) =>
        `inRange(${getter}(), ${literal(minimum)}, ${literal(maximum)})`
    )
    .join(' &&\n    ')};
}
fn hasUsableDuration(duration: f32) -> bool {
  return inRange(duration, ${literal(SEDIMENT_CONTROLS.timeStep[2])}, ${literal(SEDIMENT_CONTROLS.timeStep[3])});
}
`;

export const SEDIMENT_SPACING_WGSL = /* wgsl */ `
fn hasUsableSpacing(cell: u32) -> bool {
  let spacing = getGroundCellSize(cell / WIDTH);
  return inRange(spacing.x, ${literal(SEDIMENT_MINIMUM_SPACING)}, ${literal(SEDIMENT_MAXIMUM_SPACING)}) &&
    inRange(spacing.y, ${literal(SEDIMENT_MINIMUM_SPACING)}, ${literal(SEDIMENT_MAXIMUM_SPACING)});
}
`;

export function getSedimentDurationWGSL(overridden: boolean): string {
  return /* wgsl */ `
fn getStepDuration() -> f32 {
  return ${overridden ? 'durationValues[durationValuesOffset]' : 'getTimeStep()'};
}
`;
}

function getMissingBandValue(band: GPURasterBufferBand<'float32'>, value: string): string {
  const sentinel = band.noDataValue;
  return sentinel === undefined || Number.isNaN(sentinel)
    ? `isNanValue(${value})`
    : `isNanValue(${value}) || ${value} == ${literal(sentinel)}`;
}

export function getSedimentInitializeBody(
  band: GPURasterBufferBand<'float32'>,
  bedExchangeLedger?: number
): string {
  return /* wgsl */ `
  let bed = inputBed[inputBedOffset + index];
  let suspended = inputSediment[inputSedimentOffset + index];
  let address = stateOffset + ${SEDIMENT_STATE_WORDS}u * index;
  let hasGeometry = hasUsableSpacing(index);
  let hasBed = !(${band.validity ? 'mask[maskOffset + index] == 0u || ' : ''}${getMissingBandValue(band, 'bed')});
  let usable = hasGeometry &&
    inRange(bed, -${literal(SEDIMENT_MAXIMUM_ELEVATION)}, ${literal(SEDIMENT_MAXIMUM_ELEVATION)}) &&
    inRange(suspended, 0.0, ${literal(SEDIMENT_MAXIMUM_DEPTH)});
  state[address] = bed;
  state[address + 1u] = suspended;
  state[address + 2u] = select(0.0, 1.0, hasBed && usable);
  flags[flagsOffset + index] = u32(!hasGeometry || (hasBed && !usable));
  if (hasBed && usable) {
    let area = getCellArea(index);
    accumulateMaterialProduct(INITIAL_MATERIAL, bed, area);
    accumulateMaterialProduct(INITIAL_MATERIAL, suspended, area);${
      bedExchangeLedger === undefined
        ? ''
        : `\n    accumulateMaterialProduct(${bedExchangeLedger}u, bed, area);`
    }
  }
`;
}

export const SEDIMENT_STATE_WGSL = /* wgsl */ `
fn loadCellState(cell: u32) -> vec3f {
  let address = stateOffset + ${SEDIMENT_STATE_WORDS}u * cell;
  return vec3f(state[address], state[address + 1u], state[address + 2u]);
}
`;

export const SEDIMENT_NODATA_WGSL = IS_NAN_VALUE_WGSL + GET_NAN_WGSL;

export function getSedimentPrepareFlowBody(
  depthBand: GPURasterBufferBand<'float32'>,
  velocityInput: boolean,
  sourced = false,
  readsDepthRemainder = false
): string {
  return /* wgsl */ `
  let address = flowOffset + ${SEDIMENT_FLOW_WORDS}u * index;
  flow[address] = 0.0;
  flow[address + 1u] = 0.0;
  flow[address + 2u] = 0.0;
  flow[address + 3u] = 0.0;
  if (loadCellState(index).z == 0.0) { return; }
  let waterDepth = depthValues[depthValuesOffset + index];
  if (${depthBand.validity ? 'depthMask[depthMaskOffset + index] == 0u || ' : ''}${getMissingBandValue(depthBand, 'waterDepth')}) {
    return;
  }
  if (!inRange(waterDepth, 0.0, ${literal(SEDIMENT_MAXIMUM_DEPTH)})) {
    flow[address + 3u] = 2.0;
    return;
  }
  flow[address] = waterDepth;
  flow[address + 3u] = 1.0;${sourced ? '\n  flow[address + 1u] = loadCellState(index).y;' : ''}${
    readsDepthRemainder
      ? /* wgsl */ `
  let correction = depthRemainder[depthRemainderOffset + index];
  if (!inRange(waterDepth + correction, 0.0, ${literal(SEDIMENT_MAXIMUM_DEPTH)})) {
    flow[address + 3u] = 2.0;
    return;
  }
  flow[address + 2u] = correction;`
      : ''
  }
  ${
    velocityInput
      ? /* wgsl */ `
  if (waterDepth > getDryDepth()) {
    let velocityAddress = velocityValuesOffset + 2u * index;
    let columnSpeed = velocityValues[velocityAddress];
    let rowSpeed = velocityValues[velocityAddress + 1u];
    let limit = ${literal(SEDIMENT_MAXIMUM_VELOCITY)};
    if (!inRange(columnSpeed, -limit, limit) || !inRange(rowSpeed, -limit, limit)) {
      flow[address + 3u] = 2.0;
      return;
    }
    flow[address + 1u] = columnSpeed;
    flow[address + 2u] = rowSpeed;
  }`
      : ''
  }
`;
}

export const SEDIMENT_FLOW_WGSL = /* wgsl */ `
fn loadFlow(cell: u32) -> vec4f {
  let address = flowOffset + ${SEDIMENT_FLOW_WORDS}u * cell;
  return vec4f(flow[address], flow[address + 1u], flow[address + 2u], flow[address + 3u]);
}
`;

export function getSedimentFaceBody(velocityInput: boolean): string {
  return /* wgsl */ `
  let address = facesOffset + ${SEDIMENT_FACE_WORDS}u * index;
  faces[address] = 0.0;
  faces[address + 1u] = 0.0;
  faces[address + 2u] = 0.0;
  let duration = getStepDuration();
  let cells = getFaceCells(index);
  if (cells.x == NO_CELL || cells.y == NO_CELL || !hasUsableDuration(duration)) { return; }
  let first = loadFlow(cells.x);
  let second = loadFlow(cells.y);
  if (first.w != 1.0 || second.w != 1.0) { return; }
  let width = getFaceGeometry(index, cells).x;
  if (!inRange(width, ${literal(SEDIMENT_MINIMUM_SPACING)}, ${literal(SEDIMENT_MAXIMUM_SPACING)})) {
    faces[address] = 3.0;
    return;
  }
  ${
    velocityInput
      ? /* wgsl */ `
  let columnNormal = index < COLUMN_FACE_COUNT;
  let direction = 0.5 * select(first.z, first.y, columnNormal) +
    0.5 * select(second.z, second.y, columnNormal);
  `
      : /* wgsl */ `
  let direction = waterDischarge[waterDischargeOffset + index];
  let limit = ${literal(SEDIMENT_MAXIMUM_DISCHARGE)};
  if (!inRange(direction, -limit, limit)) {
    faces[address] = 3.0; // Invalid forcing, distinct from a Courant violation.
    return;
  }`
  }
  let directionBits = bitcast<u32>(direction);
  if ((directionBits & 0x7fffffffu) == 0u) { return; }
  let positive = (directionBits & 0x80000000u) == 0u;
  let donor = select(cells.y, cells.x, positive);
  let donorDepth = select(second.x, first.x, positive);
  let dryDonor = donorDepth <= getDryDepth();
  let area = getCellArea(donor);
  let orientation = select(-1.0, 1.0, positive);
  ${
    velocityInput
      ? /* wgsl */ `
  if (dryDonor) { return; }
  let fraction = abs(direction) * duration * (width / area);
  let unitDischarge = direction * donorDepth;
  `
      : /* wgsl */ `
  let movedDepth = abs(direction) * duration / area;
  if (donorDepth == 0.0 || movedDepth > donorDepth) {
    faces[address] = 2.0 * orientation;
    return;
  }
  let fraction = movedDepth / donorDepth;
  let unitDischarge = direction / width;
  `
  }
  // Use a finite sentinel for a face whose upstream Courant number is already too large.
  if (fraction > 1.0) {
    faces[address] = 2.0 * orientation;
    return;
  }
  faces[address] = fraction * orientation;
  // Prescribed outflow still spends water below the sediment dry threshold.
  if (dryDonor) { return; }
  let donorSediment = loadCellState(donor).y;
  let transfer = fraction * (donorSediment * area);
  let hasSediment = (bitcast<u32>(donorSediment) & 0x7fffffffu) != 0u;
  if (hasSediment && transfer < ${literal(SEDIMENT_MINIMUM_FACE_TRANSFER_VOLUME)}) {
    faces[address] = 3.0;
    return;
  }
  faces[address + 1u] = transfer * orientation;
  faces[address + 2u] = unitDischarge;
`;
}

export function getSedimentTrialWGSL(arithmeticWGSL = ADDITION_ROUNDING_ERROR_WGSL): string {
  return (
    arithmeticWGSL +
    /* wgsl */ `
fn loadFace(face: u32) -> vec3f {
  let address = facesOffset + ${SEDIMENT_FACE_WORDS}u * face;
  return vec3f(faces[address], faces[address + 1u], faces[address + 2u]);
}

// Centre-to-centre differences across valid bed neighbours give a central or one-sided slope.
fn getBedSlope(cell: u32, centerBed: f32, lowerFace: u32, upperFace: u32) -> f32 {
  let lower = getFaceCells(lowerFace);
  let upper = getFaceCells(upperFace);
  var lowerBed = centerBed;
  var upperBed = centerBed;
  var distance = 0.0;
  if (lower.x != NO_CELL) {
    let neighbour = loadCellState(lower.x);
    if (neighbour.z != 0.0) {
      lowerBed = neighbour.x;
      distance += getFaceGeometry(lowerFace, vec2u(lower.x, cell)).y;
    }
  }
  if (upper.y != NO_CELL) {
    let neighbour = loadCellState(upper.y);
    if (neighbour.z != 0.0) {
      upperBed = neighbour.x;
      distance += getFaceGeometry(upperFace, vec2u(cell, upper.y)).y;
    }
  }
  if (distance == 0.0) { return 0.0; }
  return (upperBed - lowerBed) / distance;
}

fn getDischargeMagnitude(unitDischarge: vec2f) -> f32 {
  let scale = max(abs(unitDischarge.x), abs(unitDischarge.y));
  if (scale == 0.0) { return 0.0; }
  return scale * length(unitDischarge / scale);
}

fn exceedsDonorBudget(outward: vec4f) -> bool {
  let columnTotal = outward.x + outward.y;
  let rowTotal = outward.z + outward.w;
  let total = columnTotal + rowTotal;
  // Farther than four ulps below one, the rounding of these three additions cannot change the
  // comparison. The same margin above one also covers the larger spacing immediately above it.
  if (abs(total - 1.0) > 0x1p-22) { return total > 1.0; }
  let columnError = getAdditionRoundingError(outward.x, outward.y, columnTotal);
  let rowError = getAdditionRoundingError(outward.z, outward.w, rowTotal);
  let totalError = getAdditionRoundingError(columnTotal, rowTotal, total);
  let difference = total - 1.0;
  let excess = difference + totalError;
  let axisError = columnError + rowError;
  // Compare the rounded terms first. If they tie, compare their remainders as well.
  if (excess != -axisError) { return excess > -axisError; }
  return getAdditionRoundingError(difference, totalError, excess) >
    -getAdditionRoundingError(columnError, rowError, axisError);
}
`
  );
}

const SEDIMENT_INITIAL_TRIAL_CELL_BODY = /* wgsl */ `
  let address = trialOffset + ${SEDIMENT_TRIAL_WORDS}u * index;
  let current = loadCellState(index);
  let bed = current.x;
  let suspended = current.y;
  trial[address] = bed;
  trial[address + 1u] = suspended;`;

const SEDIMENT_LOAD_TRIAL_FACES_BODY = /* wgsl */ `
  let faceIndices = getCellFaces(index);
  let west = loadFace(faceIndices.x);
  let east = loadFace(faceIndices.y);
  let lowerRow = loadFace(faceIndices.z);
  let upperRow = loadFace(faceIndices.w);`;

export function getSedimentTrialBody(
  velocityInput: boolean,
  sourced = false,
  sourcesAfterAdvection = false
): string {
  return /* wgsl */ `${sourcesAfterAdvection ? '' : SEDIMENT_INITIAL_TRIAL_CELL_BODY}
  flags[flagsOffset + index] = 0u;
  let localFlow = loadFlow(index);${
    sourcesAfterAdvection
      ? /* wgsl */ `
  let flowAddress = flowOffset + ${SEDIMENT_FLOW_WORDS}u * index;
  flow[flowAddress + 3u] = 0.0;`
      : ''
  }${sourced ? '' : '\n  if (localFlow.w == 0.0) { return; }'}
  if (localFlow.w == 2.0) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }${SEDIMENT_LOAD_TRIAL_FACES_BODY}
  // Reverse lower-face signs to express signed outward amounts for this cell.
  let fractions = vec4f(-west.x, east.x, -lowerRow.x, upperRow.x);
  if (any(abs(fractions) > vec4f(2.0))) {
    flags[flagsOffset + index] = 1u;
    return;
  }${sourced ? '\n  if (localFlow.w == 0.0) { return; }' : ''}
  if (${sourced ? 'any(abs(fractions) == vec4f(2.0))' : 'exceedsDonorBudget(max(fractions, vec4f(0.0)))'}) {
    flags[flagsOffset + index] = 2u;
    return;
  }
  let outwardVolumes = vec4f(-west.y, east.y, -lowerRow.y, upperRow.y);
  let area = getCellArea(index);
  let sent = dot(max(outwardVolumes, vec4f(0.0)), vec4f(1.0)) / area;
  let received = dot(max(-outwardVolumes, vec4f(0.0)), vec4f(1.0)) / area;
  // An accepted Courant number precludes a negative remainder in exact arithmetic.
  ${
    sourced
      ? /* wgsl */ `var retained = max(0.0, localFlow.y - sent);
  if (sent > 0.0 && sent >= 0.5 * localFlow.y) {
    let outgoingDepths = getSedimentOutgoingDepths(index, area, duration);
    let remainingWater = addRunoffFaceChanges(localFlow.xz, -outgoingDepths);
    let retainedDepth = max(0.0, remainingWater.x + remainingWater.y);
    let retainedFraction = retainedDepth / localFlow.x;
    if (retainedDepth > 0.0 && retainedFraction < MINIMUM_SOURCED_WATER_FRACTION) {
      flags[flagsOffset + index] = 1u;
      return;
    }
    // Near drawdown, apply the concentration to the residual water before rounding suspension.
    retained = localFlow.y * retainedFraction;
  }
  let advected = retained + received;`
      : 'let advected = max(0.0, suspended - sent) + received;'
  }${
    sourcesAfterAdvection
      ? SEDIMENT_WRITE_TRANSPORTED_FLOW_BODY
      : getSedimentBedProposalBody(velocityInput)
  }`;
}

const SEDIMENT_WRITE_TRANSPORTED_FLOW_BODY = /* wgsl */ `
  // Tier B projects the signed face changes before clamping roundoff at zero.
  let movedDepths = duration * getSedimentOutwardDischarge(index) / area;
  let projected = addRunoffFaceChanges(localFlow.xz, -movedDepths);
  let transported = select(vec2f(0.0), projected, projected.x + projected.y >= 0.0);
  flow[flowAddress] = transported.x;
  flow[flowAddress + 1u] = advected;
  flow[flowAddress + 2u] = transported.y;
  flow[flowAddress + 3u] = 1.0;
`;

export function getSedimentPostSourceProposalBody(): string {
  return /* wgsl */ `${SEDIMENT_INITIAL_TRIAL_CELL_BODY}
  let localFlow = loadFlow(index);
  if (localFlow.w == 0.0) { return; }
  if (localFlow.w == 2.0) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  let duration = getStepDuration();
  if (!hasUsableDuration(duration)) { return; }${SEDIMENT_LOAD_TRIAL_FACES_BODY}
  let advected = localFlow.y;${getSedimentBedProposalBody(false)}`;
}

function getSedimentBedProposalBody(velocityInput: boolean): string {
  return /* wgsl */ `
  var capacity = 0.0;
  if (localFlow.x > getDryDepth()) {
    let gradient = vec2f(
      getBedSlope(index, bed, faceIndices.x, faceIndices.y),
      getBedSlope(index, bed, faceIndices.z, faceIndices.w)
    );
    let squaredSlope = dot(gradient, gradient);
    let sine = sqrt(squaredSlope / (1.0 + squaredSlope));
    let unitDischarge = ${
      velocityInput
        ? 'localFlow.x * localFlow.yz'
        : '0.5 * vec2f(west.z, lowerRow.z) + 0.5 * vec2f(east.z, upperRow.z)'
    };
    capacity = getSedimentCapacity() * sine * getDischargeMagnitude(unitDischarge);
  }
  // Mei et al. (2007), eqs. 10–12, adapted to depth times capacity and bounded relaxation.
  // Positive exchange is erosion. The next pass uses the stored, rounded bed proposal.
  let gap = capacity - advected;
  let rate = select(getDepositionRate(), getErosionRate(), gap > 0.0);
  let bedLimit = getMaximumBedChange();
  let exchange = clamp(gap * min(1.0, rate * duration), -min(advected, bedLimit), bedLimit);
  trial[address] = bed - exchange;
  trial[address + 1u] = advected;
`;
}

export const SEDIMENT_APPLY_EXCHANGE_WGSL =
  ADDITION_ROUNDING_ERROR_WGSL +
  /* wgsl */ `
// Called only for a rounded bed update that overshoots the available material or the cap.
fn moveBedOneFloatTowardPrevious(value: f32, previous: f32) -> f32 {
  if (value == 0.0) {
    return bitcast<f32>((bitcast<u32>(previous) & 0x80000000u) | 1u);
  }
  let bits = bitcast<u32>(value);
  let incrementBits = (previous > value) == (value > 0.0);
  return bitcast<f32>(select(bits - 1u, bits + 1u, incrementBits));
}

fn getRepresentedExchange(previousBed: f32, proposedBed: f32) -> vec2f {
  let rounded = previousBed - proposedBed;
  return vec2f(rounded, getAdditionRoundingError(previousBed, -proposedBed, rounded));
}

fn exceedsExchangeLimit(exchange: vec2f, bedLimit: f32, suspended: f32) -> bool {
  let deposition = exchange.x < 0.0;
  let magnitude = abs(exchange.x);
  let error = select(exchange.y, -exchange.y, deposition);
  let limit = select(bedLimit, min(bedLimit, suspended), deposition);
  return magnitude > limit || (magnitude == limit && error > 0.0);
}
`;

export const SEDIMENT_APPLY_EXCHANGE_BODY = /* wgsl */ `
  let current = loadCellState(index);
  if (current.z == 0.0 || flags[flagsOffset + index] != 0u) { return; }
  let address = trialOffset + ${SEDIMENT_TRIAL_WORDS}u * index;
  let bed = current.x;
  let advected = trial[address + 1u];
  let bedLimit = getMaximumBedChange();
  var nextBed = trial[address];
  // This subtraction uses two stored float32 values. Keeping the proposal in a separate pass
  // prevents shader reassociation from substituting the unrounded exchange.
  var representedExchange = getRepresentedExchange(bed, nextBed);
  if (exceedsExchangeLimit(representedExchange, bedLimit, advected)) {
    nextBed = moveBedOneFloatTowardPrevious(nextBed, bed);
    representedExchange = getRepresentedExchange(bed, nextBed);
  }
  if (exceedsExchangeLimit(representedExchange, bedLimit, advected)) {
    nextBed = bed;
    representedExchange = vec2f(0.0);
  }
  let roundedSuspended = advected + representedExchange.x;
  let suspensionError = getAdditionRoundingError(advected, representedExchange.x, roundedSuspended);
  let nextSuspended = roundedSuspended + (suspensionError + representedExchange.y);
  if (!inRange(nextBed, -${literal(SEDIMENT_MAXIMUM_ELEVATION)}, ${literal(SEDIMENT_MAXIMUM_ELEVATION)}) ||
      !inRange(nextSuspended, 0.0, ${literal(SEDIMENT_MAXIMUM_DEPTH)})) {
    flags[flagsOffset + index] = 1u;
    return;
  }
  trial[address] = nextBed;
  trial[address + 1u] = nextSuspended;
`;

export const SEDIMENT_COMMIT_BODY = /* wgsl */ `
  let destination = stateOffset + ${SEDIMENT_STATE_WORDS}u * index;
  let source = trialOffset + ${SEDIMENT_TRIAL_WORDS}u * index;
  state[destination] = trial[source];
  state[destination + 1u] = trial[source + 1u];
`;

export function getSedimentPublishCellsBody(bedExchangeLedger?: number): string {
  return /* wgsl */ `
  let current = loadCellState(index);
  let usable = current.z == 1.0;
  validityOut[validityOutOffset + index] = u32(usable);
  bedOut[bedOutOffset + index] = select(getNaN(), current.x, usable);
  sedimentOut[sedimentOutOffset + index] = select(getNaN(), current.y, usable);
  if (usable) {
    let area = getCellArea(index);
    accumulateMaterialProduct(STORED_MATERIAL, current.x, area);
    accumulateMaterialProduct(STORED_MATERIAL, current.y, area);${
      bedExchangeLedger === undefined
        ? ''
        : `\n    accumulateMaterialProduct(${bedExchangeLedger}u, -current.x, area);`
    }
  }
`;
}
