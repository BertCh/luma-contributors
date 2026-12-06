// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2023 plynett

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MADSEN_SORENSEN_DISPERSION,
  MAIN_INERTIA,
  MAXIMUM_DISPERSIVE_BED_SLOPE,
  MAXIMUM_FILM_FROUDE,
  PHASE_INERTIA,
  SMOOTH_FACE_BLEND,
  SMOOTH_FACE_STEEPNESS,
  VELOCITY_DEPTH_IN_CELLS,
  WAVE_BREAKING_MINIMUM_TRANSPORT_FROUDE,
  WAVE_BREAKING_RELAXATION
} from './ms-wave-step';

export const WAVE_FACE_WORDS = 12;
export const WAVE_RATE_WORDS = 6;
export const WAVE_LINE_WORDS = 8;

export const WAVE_DISCRETE_GEOMETRY_WGSL = /* wgsl */ `
const VELOCITY_DEPTH: f32 = max(MINIMUM_WET, ${getWGSLFloatLiteral(VELOCITY_DEPTH_IN_CELLS)} * CELL_SIZE);
const INVERSE_CELL: f32 = 1.0 / CELL_SIZE;
fn adjacent(cell: u32, axis: u32, ahead: bool) -> u32 {
  if (axis == 0u) { return select(west(cell), east(cell), ahead); }
  return select(north(cell), south(cell), ahead);
}
fn speed(depth: f32, discharge: f32) -> f32 {
  if (depth <= MINIMUM_WET || !isFiniteValue(depth)) { return 0.0; }
  if (depth >= VELOCITY_DEPTH) { return discharge / depth; }
  let numeratorScale = 1.4142135623730951 * depth;
  // Guard before multiplying: WGSL leaves runtime overflow indeterminate.
  // Half the float32 range leaves rounding room. Compare the magnitude bits
  // so the guard cannot be reassociated into the product it is protecting.
  let safeDischarge = ${getWGSLFloatLiteral(2 ** 127)} / max(1.0, numeratorScale);
  if ((bitcast<u32>(discharge) & 0x7fffffffu) <= bitcast<u32>(safeDischarge)) {
    let squared = depth * depth;
    let epsilonSquared = VELOCITY_DEPTH * VELOCITY_DEPTH;
    return numeratorScale * discharge * inverseSqrt(squared * squared + epsilonSquared * epsilonSquared);
  }
  let normalizedDepth = depth / VELOCITY_DEPTH;
  let normalizedSquared = normalizedDepth * normalizedDepth;
  // sqrt(2) * r / sqrt(1 + r^4) <= 1. Clamp roundoff before applying discharge.
  let filmResponse = min(1.0, 1.4142135623730951 * normalizedDepth *
    inverseSqrt(1.0 + normalizedSquared * normalizedSquared));
  if (VELOCITY_DEPTH >= 1.0) {
    // Both operations can only reduce the magnitude, in either order.
    return (discharge * filmResponse) / VELOCITY_DEPTH;
  }
  return discharge / (VELOCITY_DEPTH / filmResponse);
}
`;

export const WAVE_PREPARE_WGSL = /* wgsl */ `
fn tideSurface(cell: u32, bed: f32) -> f32 {
  let old = readState(cell).x;
  let oldBed = bedAt(cell, bitcast<f32>(control[controlOffset + control_level]));
  let drySurface = select(bed, 0.0, oldBed >= 0.0 && bed < 0.0);
  return max(bed, select(drySurface, old, old > oldBed));
}
fn frozenDispersionDepth(depth: f32, bed: f32) -> f32 {
  let fixedDepth = clamp(-bed, 0.0, MAXIMUM_DEPTH);
  return select(0.0, fixedDepth, min(depth, fixedDepth) > VELOCITY_DEPTH);
}
// Return the reflected slope sample and the geometric and dispersive support bits.
fn dispersionNeighbour(cell: u32, centreDepth: f32, level: f32) -> vec2<f32> {
  if (cell == OUTSIDE) { return vec2<f32>(centreDepth, 0.0); }
  let bed = bedAt(cell, level);
  if (!isFiniteValue(bed)) { return vec2<f32>(centreDepth, 0.0); }
  let depth = frozenDispersionDepth(tideSurface(cell, bed) - bed, bed);
  return vec2<f32>(depth, select(16.0, 17.0, depth > MINIMUM_WET));
}
`;

export const WAVE_PREPARE_BODY = /* wgsl */ `
  let level = settings[settingsOffset];
  let relativeBed = rawRelativeBedAt(index, level);
  if (relativeBedOverflowed(relativeBed)) { atomicStore(&fault[faultOffset], 1u); }
  let localBed = select(getNaN(), relativeBed, isFiniteValue(relativeBed));
  let baseOffsetWord = baseOffset + 5u * index;
  let geometryWord = mediumOffset + MEDIUM_WORDS * index;
  medium[geometryWord] = localBed;
  if (!isFiniteValue(localBed)) {
    for (var field = 1u; field < MEDIUM_WORDS; field++) { medium[geometryWord + field] = 0.0; }
    base[baseOffsetWord] = getNaN();
    base[baseOffsetWord + 1u] = 0.0;
    base[baseOffsetWord + 2u] = 0.0;
    base[baseOffsetWord + 3u] = 0.0;
    base[baseOffsetWord + 4u] = 0.0;
    return;
  }
  let surface = tideSurface(index, localBed);
  let previous = readState(index);
  let oldBed = bedAt(index, bitcast<f32>(control[controlOffset + control_level]));
  let depth = surface - localBed;
  let oldDepth = previous.x - oldBed;
  var fraction = 0.0;
  if (oldDepth > 0.0 && depth > MINIMUM_WET) { fraction = depth / oldDepth; }
  let current = previous.yz * fraction;
  let velocity = max(abs(speed(depth, current.x)), abs(speed(depth, current.y)));
  let courant = (sqrt(GRAVITY * depth) + velocity) * settings[settingsOffset + 1u] * INVERSE_CELL;
  if (!isFiniteValue(surface) || !isFiniteValue(courant) ||
    depth > MAXIMUM_DEPTH || courant > MAXIMUM_COURANT + 0.0000001) {
    atomicStore(&fault[faultOffset], 1u);
    return;
  }
  let waveDepth = frozenDispersionDepth(depth, localBed);
  let westSample = dispersionNeighbour(west(index), waveDepth, level);
  let eastSample = dispersionNeighbour(east(index), waveDepth, level);
  let northSample = dispersionNeighbour(north(index), waveDepth, level);
  let southSample = dispersionNeighbour(south(index), waveDepth, level);
  let connectivity = u32(westSample.y) | (u32(eastSample.y) << 1u) |
    (u32(northSample.y) << 2u) | (u32(southSample.y) << 3u);
  // Low four bits are dispersive support. High four bits are valid geometry.
  medium[geometryWord + 5u] = f32(connectivity);
  medium[geometryWord + 1u] = waveDepth;
  medium[geometryWord + 2u] = clamp(0.5 * (eastSample.x - westSample.x) * INVERSE_CELL, -${getWGSLFloatLiteral(MAXIMUM_DISPERSIVE_BED_SLOPE)}, ${getWGSLFloatLiteral(MAXIMUM_DISPERSIVE_BED_SLOPE)});
  medium[geometryWord + 3u] = clamp(0.5 * (southSample.x - northSample.x) * INVERSE_CELL, -${getWGSLFloatLiteral(MAXIMUM_DISPERSIVE_BED_SLOPE)}, ${getWGSLFloatLiteral(MAXIMUM_DISPERSIVE_BED_SLOPE)});
  base[baseOffsetWord] = surface;
  base[baseOffsetWord + 1u] = current.x;
  base[baseOffsetWord + 2u] = current.y;
  medium[geometryWord + 4u] = state[stateOffset + 5u * index + 3u];
  base[baseOffsetWord + 3u] = medium[geometryWord + 4u];
  base[baseOffsetWord + 4u] = previous.w;
`;

export const WAVE_NEIGHBOURS_WGSL = /* wgsl */ `
fn ground(cell: u32) -> f32 { return medium[mediumOffset + MEDIUM_WORDS * cell]; }
fn closedNeighbour(cell: u32, axis: u32, ahead: bool) -> u32 {
  let other = adjacent(cell, axis, ahead);
  if (other == OUTSIDE || !isFiniteValue(ground(other))) { return cell; }
  return other;
}
`;

const WAVE_STATE_STENCIL_WGSL = /* wgsl */ `
fn hasDispersiveWater(cell: u32) -> bool {
  return medium[mediumOffset + MEDIUM_WORDS * cell + 1u] > MINIMUM_WET &&
    readState(cell).x - ground(cell) > VELOCITY_DEPTH;
}
fn dispersiveEta(centreCell: u32, other: u32) -> f32 {
  return select(readState(centreCell).x, readState(other).x, hasDispersiveWater(other));
}
fn etaDeparture(value: f32, reference: f32) -> f32 {
  if (value == reference) { return 0.0; }
  return value - reference;
}
fn stencilValue(cell: u32, axis: u32, ahead: bool, field: u32) -> f32 {
  let other = closedNeighbour(cell, axis, ahead);
  let value = readState(other)[field];
  if (field == 0u && value - ground(other) <= MINIMUM_WET) { return readState(cell).x; }
  return select(value, -value, other == cell && field == axis + 1u);
}
`;

const WAVE_BLEND_STATE_WGSL = /* wgsl */ `
fn blendState(current: vec3<f32>, reference: vec3<f32>, weight: f32) -> vec3<f32> {
  if (weight == 0.0 || all(current == reference)) { return current; }
  return select(current + weight * (reference - current), current, current == reference);
}
`;

export const WAVE_FACE_WGSL =
  WAVE_STATE_STENCIL_WGSL +
  WAVE_BLEND_STATE_WGSL +
  /* wgsl */ `
fn reconstruct(cell: u32, axis: u32, ahead: bool) -> vec3<f32> {
  let middle = readState(cell).xyz;
  let depth = middle.x - ground(cell);
  if (depth <= VELOCITY_DEPTH) { return middle; }
  let left = middle - vec3<f32>(stencilValue(cell, axis, false, 0u),
    stencilValue(cell, axis, false, 1u), stencilValue(cell, axis, false, 2u));
  let right = vec3<f32>(stencilValue(cell, axis, true, 0u),
    stencilValue(cell, axis, true, 1u), stencilValue(cell, axis, true, 2u)) - middle;
  let average = 0.5 * (left + right);
  let scale = vec3<f32>(depth, depth * sqrt(GRAVITY * depth), depth * sqrt(GRAVITY * depth));
  let limited = select(vec3<f32>(0.0), sign(average) *
    min(abs(average), min(2.0 * abs(left), 2.0 * abs(right))), left * right > vec3<f32>(0.0));
  let slope = select(limited, average, abs(right - left) < 0.025 * scale);
  return middle + select(-0.5, 0.5, ahead) * slope;
}
fn pressureDeparture(bed: f32, centre: f32, reconstructed: f32, faceDepth: f32) -> f32 {
  let limitedCentre = max(centre, bed);
  let limitedFace = max(reconstructed, bed);
  // Return exact zero before pressure products can be contracted or reassociated.
  if (limitedFace == limitedCentre) { return 0.0; }
  return 0.5 * GRAVITY * (faceDepth + (limitedCentre - bed)) * (limitedFace - limitedCentre);
}
fn writeFace(cell: u32, axis: u32) {
  let right = closedNeighbour(cell, axis, true);
  let offset = facesOffset + 12u * cell + 6u * axis;
  if (right == cell || !isFiniteValue(ground(cell))) {
    for (var field = 0u; field < 6u; field++) { faces[offset + field] = 0.0; }
    return;
  }
  let leftBack = closedNeighbour(cell, axis, false);
  let rightAhead = closedNeighbour(right, axis, true);
  let innerLeft = readState(cell).xyz;
  let innerRight = readState(right).xyz;
  let outerLeft = readState(leftBack).xyz;
  let outerRight = readState(rightAhead).xyz;
  let leftBed = ground(cell);
  let rightBed = ground(right);
  let backBed = ground(leftBack);
  let aheadBed = ground(rightAhead);
  let sill = max(leftBed, rightBed);
  let leftDepth = innerLeft.x - leftBed;
  let rightDepth = innerRight.x - rightBed;
  let backDepth = outerLeft.x - backBed;
  let aheadDepth = outerRight.x - aheadBed;
  let leftLevel = max(innerLeft.x, sill);
  let rightLevel = max(innerRight.x, sill);
  if (leftLevel == rightLevel && all(innerLeft.yz == vec2<f32>(0.0)) &&
      all(innerRight.yz == vec2<f32>(0.0))) {
    // A constant wet trace extends across a dry sample at its own level.
    let backStill = all(outerLeft.yz == vec2<f32>(0.0)) &&
      (backDepth <= MINIMUM_WET || outerLeft.x == innerLeft.x);
    let aheadStill = all(outerRight.yz == vec2<f32>(0.0)) &&
      (aheadDepth <= MINIMUM_WET || outerRight.x == innerRight.x);
    let acrossStill = leftDepth <= MINIMUM_WET || rightDepth <= MINIMUM_WET ||
      innerLeft.x == innerRight.x;
    if ((leftDepth <= VELOCITY_DEPTH || (backStill && acrossStill)) &&
        (rightDepth <= VELOCITY_DEPTH || (aheadStill && acrossStill))) {
      for (var field = 0u; field < 5u; field++) { faces[offset + field] = 0.0; }
      faces[offset + 5u] = 1.0 + sqrt(GRAVITY * (leftLevel - sill));
      return;
    }
  }
  let minDepth = min(min(leftDepth, rightDepth), min(backDepth, aheadDepth));
  let sharedTrace = innerLeft + 0.5 * (innerRight - innerLeft) +
    ((innerLeft - outerLeft) + (innerRight - outerRight)) / 12.0;
  let useSmoothTrace = leftBack != cell && rightAhead != right && minDepth > VELOCITY_DEPTH &&
    abs(innerRight.x - innerLeft.x) < ${getWGSLFloatLiteral(SMOOTH_FACE_STEEPNESS)} * minDepth;
  var left = reconstruct(cell, axis, true);
  var rightTrace = reconstruct(right, axis, false);
  if (useSmoothTrace) {
    left = blendState(left, sharedTrace, ${getWGSLFloatLiteral(SMOOTH_FACE_BLEND)});
    rightTrace = blendState(rightTrace, sharedTrace, ${getWGSLFloatLiteral(SMOOTH_FACE_BLEND)});
  }
  let ownLeft = max(0.0, left.x - ground(cell));
  let ownRight = max(0.0, rightTrace.x - ground(right));
  let depthLeft = max(0.0, left.x - sill);
  let depthRight = max(0.0, rightTrace.x - sill);
  let field = axis + 1u;
  let normalLeft = speed(ownLeft, left[field]);
  let normalRight = speed(ownRight, rightTrace[field]);
  let tangentLeft = speed(ownLeft, left[3u - field]);
  let tangentRight = speed(ownRight, rightTrace[3u - field]);
  let signal = max(abs(normalLeft) + sqrt(GRAVITY * depthLeft), abs(normalRight) + sqrt(GRAVITY * depthRight));
  let dischargeLeft = depthLeft * normalLeft;
  let dischargeRight = depthRight * normalRight;
  let normal = 0.5 * (dischargeLeft * normalLeft + dischargeRight * normalRight -
    signal * (dischargeRight - dischargeLeft));
  let tangent = 0.5 * (dischargeLeft * tangentLeft + dischargeRight * tangentRight -
    signal * (depthRight * tangentRight - depthLeft * tangentLeft));
  let jumpPressure = 0.25 * GRAVITY * (depthRight - depthLeft) * (depthRight + depthLeft);
  faces[offset] = 0.5 * (dischargeLeft + dischargeRight - signal * (depthRight - depthLeft));
  faces[offset + 1u] = select(tangent, normal, axis == 0u);
  faces[offset + 2u] = select(normal, tangent, axis == 0u);
  faces[offset + 3u] = pressureDeparture(ground(cell), innerLeft.x, left.x, ownLeft) + jumpPressure;
  faces[offset + 4u] = pressureDeparture(ground(right), innerRight.x, rightTrace.x, ownRight) - jumpPressure;
  faces[offset + 5u] = 1.0 + signal;
}
`;

export const WAVE_FACE_BODY = /* wgsl */ `
  writeFace(index, 0u);
  writeFace(index, 1u);
  var curvature = 0.0;
  if (hasDispersiveWater(index)) {
    let local = readState(index).x;
    curvature = etaDeparture(dispersiveEta(index, closedNeighbour(index, 0u, true)), local) +
      etaDeparture(dispersiveEta(index, closedNeighbour(index, 0u, false)), local) +
      etaDeparture(dispersiveEta(index, closedNeighbour(index, 1u, true)), local) +
      etaDeparture(dispersiveEta(index, closedNeighbour(index, 1u, false)), local);
  }
  laplacian[laplacianOffset + index] = INVERSE_CELL * INVERSE_CELL * curvature;
`;

export const WAVE_FACE_READ_WGSL = /* wgsl */ `
fn readFace(cell: u32, axis: u32, field: u32) -> f32 {
  if (cell == OUTSIDE) { return 0.0; }
  return faces[facesOffset + 12u * cell + 6u * axis + field];
}
fn faceOwner(cell: u32, axis: u32) -> u32 {
  let other = closedNeighbour(cell, axis, false);
  return select(other, OUTSIDE, other == cell);
}
`;

export const WAVE_DRAIN_BODY = /* wgsl */ `
  let outgoing = max(0.0, readFace(index, 0u, 0u)) + max(0.0, readFace(index, 1u, 0u)) -
    min(0.0, readFace(faceOwner(index, 0u), 0u, 0u)) - min(0.0, readFace(faceOwner(index, 1u), 1u, 0u));
  let depth = readState(index).x - ground(index);
  var fraction = 1.0;
  if (outgoing > 0.0 && depth >= 0.0) {
    fraction = min(1.0, depth / (settings[settingsOffset + 1u] * INVERSE_CELL * outgoing));
  }
  drain[drainOffset + index] = fraction;
`;

export const WAVE_DIVERGENCE_WGSL = /* wgsl */ `
fn fraction(cell: u32) -> f32 {
  if (cell == OUTSIDE) { return 1.0; }
  return drain[drainOffset + cell];
}
fn divergence(cell: u32, field: u32) -> f32 {
  var total = 0.0;
  for (var axis = 0u; axis < 2u; axis++) {
    let previous = faceOwner(cell, axis);
    let next = closedNeighbour(cell, axis, true);
    let outgoing = fraction(select(next, cell, readFace(cell, axis, 0u) >= 0.0));
    let incoming = fraction(select(cell, previous, readFace(previous, axis, 0u) >= 0.0));
    total += outgoing * readFace(cell, axis, field) - incoming * readFace(previous, axis, field);
    if (field == axis + 1u) {
      total += readFace(cell, axis, 3u) - readFace(previous, axis, 4u);
    }
  }
  return total * INVERSE_CELL;
}
`;

export function getWaveRatesWGSL(hasMaker: boolean): string {
  return /* wgsl */ `
${hasMaker ? 'override STAGE_FRACTION: f32;' : ''}
fn breakerAge(cell: u32, discharge: vec2<f32>, depth: f32) -> f32 {
  let age = medium[mediumOffset + MEDIUM_WORDS * cell + 4u];
  let transport = ${getWGSLFloatLiteral(WAVE_BREAKING_MINIMUM_TRANSPORT_FROUDE)} * depth;
  if (depth <= MINIMUM_WET || dot(discharge, discharge) <= GRAVITY * depth * transport * transport) {
    return age;
  }
  let upstreamColumn = closedNeighbour(cell, 0u, discharge.x < 0.0);
  let upstreamRow = closedNeighbour(cell, 1u, discharge.y < 0.0);
  let weights = abs(discharge);
  let donors = vec2<f32>(medium[mediumOffset + MEDIUM_WORDS * upstreamColumn + 4u],
    medium[mediumOffset + MEDIUM_WORDS * upstreamRow + 4u]);
  return max(age, dot(weights, donors) / (weights.x + weights.y));
}
fn spongeRate(cell: u32, depth: f32, bed: f32, discharge: vec2<f32>) -> vec3<f32> {
  if (SPONGE_WIDTH == 0.0) { return vec3<f32>(0.0); }
  let position = centre(cell);
  let distances = vec4<f32>(position.x, f32(WIDTH) - position.x, position.y, f32(HEIGHT) - position.y);
  let fraction = select(max(vec4<f32>(0.0), vec4<f32>(1.0) - distances / SPONGE_WIDTH), vec4<f32>(0.0), SOLID);
  let makerDepth = settings[settingsOffset + 2u];
  let scale = 12.0 * sqrt(GRAVITY * makerDepth) * INVERSE_CELL / SPONGE_WIDTH;
  let weights = fraction * fraction * scale;
  let total = dot(weights, vec4<f32>(1.0));
  if (total == 0.0) { return vec3<f32>(0.0); }
  let dt = settings[settingsOffset + 1u];
  let damp = min(total, 0.8 / dt);
  var force = 0.0;
  var incident = vec3<f32>(0.0);
  ${
    hasMaker
      ? /* wgsl */ `
  var forcing = weights[WAVE_MAKER];
  if (LATERAL_MAKER >= 0) {
    // The lateral strip runs to the shore: it forces only where the water is near the maker depth.
    let gate = clamp((max(0.0, -bed) / makerDepth - 0.6) / 0.3, 0.0, 1.0);
    forcing += weights[max(LATERAL_MAKER, 0)] * gate;
  }
  if (forcing > 0.0) {
    let clock = bitcast<f32>(control[controlOffset + control_time]);
    let elapsed = bitcast<f32>(control[controlOffset + control_clockError]) + STAGE_FRACTION * dt;
    let duration = settings[settingsOffset + 4u];
    var ramp = 1.0;
    if (duration > 0.0) { ramp = min(1.0, (clock + elapsed) / duration); }
    force = forcing * damp * ramp / total;
    let location = (position + vec2<f32>(SAMPLE_OFFSET - 0.5)) * CELL_SIZE;
    let count = min(COMPONENT_LIMIT, u32(settings[settingsOffset + 3u]));
    for (var component = 0u; component < COMPONENT_LIMIT; component++) {
      if (component >= count) { break; }
      let offset = preparedOffset + 7u * component;
      let frequency = prepared[offset + 1u];
      let phase = (frequency * clock) % TAU + frequency * elapsed -
        prepared[offset + 2u] * location.x - prepared[offset + 3u] * location.y + prepared[offset + 4u];
      incident += prepared[offset] * cos(phase) * vec3<f32>(1.0, prepared[offset + 5u], prepared[offset + 6u]);
    }
  }
  `
      : ''
  }
  let restDepth = max(0.0, -bed);
  let targetDepth = max(0.0, incident.x - bed);
  return vec3<f32>(damp * (restDepth - depth) + force * (targetDepth - restDepth),
    force * targetDepth * incident.yz - damp * discharge);
}
`;
}

export const WAVE_RATES_BODY = /* wgsl */ `
  let offset = ratesOffset + 6u * index;
  let bed = ground(index);
  var rate = vec3<f32>(0.0);
  var viscosity = 0.0;
  var intensity = 0.0;
  var acceptedAge = 0.0;
  if (isFiniteValue(bed)) {
    let local = readState(index);
    let depth = local.x - bed;
    let front = -divergence(index, 0u);
    let age = breakerAge(index, local.yz, depth);
    let lifetime = ${WAVE_BREAKING_RELAXATION}.0 * sqrt(max(0.0, depth) / GRAVITY);
    let maturity = min(1.0, age / max(lifetime, MINIMUM_WET));
    let threshold = settings[settingsOffset + 5u] * sqrt(GRAVITY * max(depth, MINIMUM_WET)) *
      (1.0 - BREAKING_MATURITY_DROP * maturity);
    let dt = settings[settingsOffset + 1u];
    if (depth > MINIMUM_WET && front > threshold) {
      intensity = min(1.0, front / threshold - 1.0);
      acceptedAge = min(age + dt, lifetime);
      if (depth > VELOCITY_DEPTH) {
        viscosity = min(BREAKING_DIFFUSION_LIMIT * CELL_SIZE * CELL_SIZE / dt,
          BREAKING_VISCOSITY * depth * front * intensity);
      }
    }
    rate = vec3<f32>(front, 0.0, 0.0) + spongeRate(index, depth, bed, local.yz);
  }
  rates[offset] = rate.x;
  rates[offset + 1u] = rate.y;
  rates[offset + 2u] = rate.z;
  rates[offset + 3u] = viscosity;
  rates[offset + 4u] = acceptedAge;
  rates[offset + 5u] = intensity;
`;

export const WAVE_SOURCE_WGSL =
  WAVE_STATE_STENCIL_WGSL +
  /* wgsl */ `
fn etaCorner(cell: u32, toEast: bool, toSouth: bool) -> f32 {
  let side = adjacent(cell, 0u, toEast);
  let across = adjacent(cell, 1u, toSouth);
  if ((side != OUTSIDE && !hasDispersiveWater(side)) ||
      (across != OUTSIDE && !hasDispersiveWater(across))) {
    return readState(cell).x;
  }
  let reflectedSide = select(side, cell, side == OUTSIDE);
  let diagonal = adjacent(reflectedSide, 1u, toSouth);
  return dispersiveEta(cell, select(diagonal, reflectedSide, diagonal == OUTSIDE));
}
`;

export const WAVE_SOURCE_BODY = /* wgsl */ `
  let offset = sourceOffset + 2u * index;
  source[offset] = 0.0;
  source[offset + 1u] = 0.0;
  if (!isFiniteValue(ground(index))) { return; }
  let local = readState(index);
  let localLap = laplacian[laplacianOffset + index];
  let rateOffset = ratesOffset + 6u * index;
  let viscosity = rates[rateOffset + 3u];
  let geometryWord = mediumOffset + MEDIUM_WORDS * index;
  let aboveFilm = local.x - ground(index) > VELOCITY_DEPTH;
  let stillDepth = select(0.0, medium[geometryWord + 1u], aboveFilm);
  var crossEta = 0.0;
  if (stillDepth > MINIMUM_WET &&
      (medium[geometryWord + 2u] != 0.0 || medium[geometryWord + 3u] != 0.0)) {
    crossEta = 0.25 * INVERSE_CELL * INVERSE_CELL *
      (etaDeparture(etaCorner(index, true, true), etaCorner(index, false, true)) -
       etaDeparture(etaCorner(index, true, false), etaCorner(index, false, false)));
  }
  for (var axis = 0u; axis < 2u; axis++) {
    let field = axis + 1u;
    var dispersion = 0.0;
    if (stillDepth > MINIMUM_WET) {
      let left = closedNeighbour(index, axis, false);
      let right = closedNeighbour(index, axis, true);
      let second = (etaDeparture(dispersiveEta(index, left), local.x) +
        etaDeparture(dispersiveEta(index, right), local.x)) * INVERSE_CELL * INVERSE_CELL;
      let slope = medium[geometryWord + 2u + axis];
      let crossSlope = medium[geometryWord + 3u - axis];
      let lapDerivative = (laplacian[laplacianOffset + right] - laplacian[laplacianOffset + left]) * 0.5 * INVERSE_CELL;
      dispersion = ${getWGSLFloatLiteral(MADSEN_SORENSEN_DISPERSION)} * GRAVITY * stillDepth * stillDepth *
        (stillDepth * lapDerivative + slope * (second + localLap) + crossSlope * crossEta);
    }
    var diffusion = 0.0;
    if (aboveFilm) {
      for (var side = 0u; side < 4u; side++) {
        let other = closedNeighbour(index, side / 2u, side % 2u != 0u);
        let sample = readState(other);
        if (sample.x - ground(other) > VELOCITY_DEPTH) {
          diffusion += 0.5 * (viscosity + rates[ratesOffset + 6u * other + 3u]) *
            (sample[field] - local[field]);
        }
      }
    }
    source[offset + axis] = -divergence(index, field) + dispersion +
      diffusion * INVERSE_CELL * INVERSE_CELL + rates[rateOffset + field];
  }
`;

export const WAVE_LINE_WGSL = /* wgsl */ `
override COUPLED: u32;
override PHASE_FILTER: u32;
fn lineConnectivity(cell: u32) -> u32 {
  return u32(medium[mediumOffset + MEDIUM_WORDS * cell + 5u]);
}
fn lineNeighbour(cell: u32, stride: u32, connectivity: u32, side: u32, ahead: bool) -> u32 {
  if ((connectivity & (1u << side)) == 0u) { return cell; }
  return select(cell - stride, cell + stride, ahead);
}
fn crossDerivative(cell: u32, axis: u32, stride: u32, allowed: u32) -> f32 {
  let connectivity = lineConnectivity(cell) & allowed;
  let ahead = lineNeighbour(cell, stride, connectivity, 2u * axis + 1u, true);
  let back = lineNeighbour(cell, stride, connectivity, 2u * axis, false);
  let next = estimate[estimateOffset + 2u * ahead + axis] * select(1.0, -1.0, ahead == cell);
  let previous = estimate[estimateOffset + 2u * back + axis] * select(1.0, -1.0, back == cell);
  return next - previous;
}
`;

export const WAVE_LINE_BODY = /* wgsl */ `
  let geometryWord = mediumOffset + MEDIUM_WORDS * index;
  let depth = medium[geometryWord + 1u];
  let connectivity = lineConnectivity(index);
  for (var axis = 0u; axis < 2u; axis++) {
    var lower = 0.0;
    var upper = 0.0;
    var diagonal = 1.0;
    var force = source[sourceOffset + 2u * index + axis];
    if (depth > MINIMUM_WET) {
      let cross = 1u - axis;
      let slope = select(medium[geometryWord + 2u + axis], 0.0, PHASE_FILTER != 0u);
      let crossSlope = select(medium[geometryWord + 2u + cross], 0.0, PHASE_FILTER != 0u);
      let inertia = select(${getWGSLFloatLiteral(MAIN_INERTIA)}, ${getWGSLFloatLiteral(PHASE_INERTIA)}, PHASE_FILTER != 0u);
      let normal = inertia * depth * depth * INVERSE_CELL * INVERSE_CELL;
      let skew = depth * slope * INVERSE_CELL / 6.0;
      lower = -normal + skew;
      upper = -normal - skew;
      diagonal = 1.0 - lower - upper;
      if ((connectivity & (16u << (2u * axis))) == 0u) { diagonal -= lower; lower = 0.0; }
      if ((connectivity & (32u << (2u * axis))) == 0u) { diagonal -= upper; upper = 0.0; }
      if (COUPLED != 0u) {
        let alongStride = select(1u, WIDTH, axis == 1u);
        let crossStride = select(1u, WIDTH, cross == 1u);
        let alongBack = lineNeighbour(index, alongStride, connectivity, 2u * axis, false);
        let alongAhead = lineNeighbour(index, alongStride, connectivity, 2u * axis + 1u, true);
        let crossBack = lineNeighbour(index, crossStride, connectivity, 2u * cross, false);
        let crossAhead = lineNeighbour(index, crossStride, connectivity, 2u * cross + 1u, true);
        let mixed = crossDerivative(alongAhead, cross, crossStride, connectivity) -
          crossDerivative(alongBack, cross, crossStride, connectivity);
        let alongSlope = estimate[estimateOffset + 2u * alongAhead + cross] - estimate[estimateOffset + 2u * alongBack + cross];
        let acrossSlope = estimate[estimateOffset + 2u * crossAhead + cross] - estimate[estimateOffset + 2u * crossBack + cross];
        force += 0.25 * normal * mixed + depth * INVERSE_CELL / 12.0 * (crossSlope * alongSlope + slope * acrossSlope);
      }
    }
    let word = lineOffset + 8u * index + 4u * axis;
    line[word] = lower;
    line[word + 1u] = diagonal;
    line[word + 2u] = upper;
    line[word + 3u] = force;
  }
`;

export const WAVE_REDUCE_LINE_WGSL = /* wgsl */ `
override LINE_DISTANCE: u32;
fn lineAt(cell: u32, axis: u32) -> vec4<f32> {
  let offset = incomingLineOffset + 8u * cell + 4u * axis;
  return vec4<f32>(incomingLine[offset], incomingLine[offset + 1u], incomingLine[offset + 2u], incomingLine[offset + 3u]);
}
`;

export const WAVE_REDUCE_LINE_BODY = /* wgsl */ `
  for (var axis = 0u; axis < 2u; axis++) {
    let stride = select(1u, WIDTH, axis == 1u);
    let location = select(index % WIDTH, index / WIDTH, axis == 1u);
    let axisLength = select(WIDTH, HEIGHT, axis == 1u);
    let local = lineAt(index, axis);
    var diagonal = local.y;
    var force = local.w;
    var lower = 0.0;
    var upper = 0.0;
    if (location >= LINE_DISTANCE && local.x != 0.0) {
      let before = lineAt(index - LINE_DISTANCE * stride, axis);
      let weight = local.x / before.y;
      lower = -weight * before.x;
      diagonal -= weight * before.z;
      force -= weight * before.w;
    }
    if (location + LINE_DISTANCE < axisLength && local.z != 0.0) {
      let after = lineAt(index + LINE_DISTANCE * stride, axis);
      let weight = local.z / after.y;
      upper = -weight * after.z;
      diagonal -= weight * after.x;
      force -= weight * after.w;
    }
    let offset = outgoingLineOffset + 8u * index + 4u * axis;
    outgoingLine[offset] = lower;
    outgoingLine[offset + 1u] = diagonal;
    outgoingLine[offset + 2u] = upper;
    outgoingLine[offset + 3u] = force;
  }
`;

export const WAVE_LINE_SOLUTION_BODY = /* wgsl */ `
  let sourceWord = lineOffset + 8u * index;
  derivative[derivativeOffset + 2u * index] = line[sourceWord + 3u] / line[sourceWord + 1u];
  derivative[derivativeOffset + 2u * index + 1u] = line[sourceWord + 7u] / line[sourceWord + 5u];
`;

export const WAVE_BLEND_DECLARATIONS =
  WAVE_BLEND_STATE_WGSL +
  /* wgsl */ `
override STAGE_MIX: f32;
fn protectFilm(depth: f32, discharge: vec2<f32>, manning: f32, dt: f32) -> vec2<f32> {
  if (depth <= MINIMUM_WET) { return vec2<f32>(0.0); }
  if (all(discharge == vec2<f32>(0.0))) { return discharge; }
  let magnitude = length(discharge);
  var bound = 1.0;
  if (MAXIMUM_FROUDE > 0.0) { bound = min(1.0, MAXIMUM_FROUDE * depth * sqrt(GRAVITY * depth) / magnitude); }
  if (depth >= 2.0 * VELOCITY_DEPTH && !MANNING_AT_ALL_DEPTHS) { return discharge * bound; }
  let drag = dt * GRAVITY * manning * manning * speed(depth, magnitude) / pow(depth, 4.0 / 3.0);
  if (depth >= 2.0 * VELOCITY_DEPTH) { return discharge * min(bound, 1.0 / (1.0 + drag)); }
  let taper = min(1.0, (2.0 * VELOCITY_DEPTH - depth) / VELOCITY_DEPTH);
  let damped = 1.0 / (1.0 + select(taper, 1.0, MANNING_AT_ALL_DEPTHS) * drag);
  let limit = ${getWGSLFloatLiteral(MAXIMUM_FILM_FROUDE)} * depth * sqrt(GRAVITY * depth);
  return discharge * min(bound, min(damped, limit / (taper * magnitude)));
}
`;

export const WAVE_BLEND_BODY = /* wgsl */ `
  let word = 5u * index;
  let bed = ground(index);
  let local = readState(index);
  let dt = settings[settingsOffset + 1u];
  let evolved = local.xyz + dt * vec3<f32>(rates[ratesOffset + 6u * index],
    derivative[derivativeOffset + 2u * index], derivative[derivativeOffset + 2u * index + 1u]);
  let initial = vec3<f32>(base[baseOffset + word], base[baseOffset + word + 1u], base[baseOffset + word + 2u]);
  let blended = blendState(evolved, initial, STAGE_MIX);
  let elevation = max(bed, blended.x);
  var discharge = vec2<f32>(0.0);
  if (isFiniteValue(bed)) {
    discharge = protectFilm(elevation - bed, blended.yz, manningRoughness(), (1.0 - STAGE_MIX) * dt);
  }
  nextStage[nextStageOffset + word] = select(getNaN(), elevation, isFiniteValue(bed));
  nextStage[nextStageOffset + word + 1u] = discharge.x;
  nextStage[nextStageOffset + word + 2u] = discharge.y;
  nextStage[nextStageOffset + word + 3u] = 0.0;
  nextStage[nextStageOffset + word + 4u] = 0.0;
  if (isFiniteValue(bed) && (!isFiniteValue(blended.x) || !isFiniteValue(blended.y) || !isFiniteValue(blended.z))) {
    atomicStore(&fault[faultOffset], 1u);
  }
`;

export const WAVE_ACCEPT_BODY = /* wgsl */ `
  let word = 5u * index;
  let bed = ground(index);
  let local = readState(index);
  let depth = local.x - bed;
  let waterVelocity = vec2<f32>(speed(depth, local.y), speed(depth, local.z));
  var signal = sqrt(GRAVITY * depth) + max(abs(waterVelocity.x), abs(waterVelocity.y));
  for (var axis = 0u; axis < 2u; axis++) {
    signal = max(signal, max(readFace(index, axis, 5u), readFace(faceOwner(index, axis), axis, 5u)) - 1.0);
  }
  let courant = signal * INVERSE_CELL * settings[settingsOffset + 1u];
  if (isFiniteValue(bed) && (!isFiniteValue(courant) || depth > MAXIMUM_DEPTH ||
    courant > MAXIMUM_COURANT + 0.0000001)) {
    atomicStore(&fault[faultOffset], 1u);
  }
  trial[trialOffset + word] = local.x;
  trial[trialOffset + word + 1u] = local.y;
  trial[trialOffset + word + 2u] = local.z;
  trial[trialOffset + word + 3u] = rates[ratesOffset + 6u * index + 4u];
  trial[trialOffset + word + 4u] = rates[ratesOffset + 6u * index + 5u];
`;
