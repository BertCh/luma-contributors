// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {getFieldSamplingWGSL} from '../vector-field-common/vector-field-sampling';
import {
  GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS,
  VORTEX_SPAN_BASE,
  VORTEX_SPAN_WORDS,
  VORTEX_THRESHOLD_SLOT
} from './lagrangian-vortex-parameters';

const NUMERIC_WGSL = GET_NAN_WGSL + IS_FINITE_VALUE_WGSL;

export function getVortexGridWGSL(width: number, height: number): string {
  return /* wgsl */ `
const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const CELL_COUNT: u32 = ${width * height}u;

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn readInverseAxes() -> vec4<f32> {
  return vec4<f32>(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
}

fn isFiniteVelocity(velocity: vec2<f32>) -> bool {
  return isFiniteValue(velocity.x) && isFiniteValue(velocity.y);
}
`;
}

export const PREPARE_VORTEX_SLICE_WGSL = /* wgsl */ `
${NUMERIC_WGSL}
override SLICE_INDEX: u32;

fn readVelocity(column: u32, row: u32) -> vec2<f32> {
  let cell = row * WIDTH + column;
  let velocity = vec2<f32>(velocityU[velocityUOffset + cell], velocityV[velocityVOffset + cell]);
  if (validityU[validityUOffset + cell] == 0u || validityV[validityVOffset + cell] == 0u ||
      !isFiniteVelocity(velocity)) {
    return vec2<f32>(getNaN());
  }
  return velocity;
}

fn getVelocityDerivative(next: f32, previous: f32, spacing: u32) -> f32 {
  if (spacing == 1u) { return next - previous; }
  let nextBits = bitcast<u32>(next);
  let previousBits = bitcast<u32>(previous);
  let nextMagnitude = nextBits & 0x7fffffffu;
  let previousMagnitude = previousBits & 0x7fffffffu;
  // Preserve small differences by halving after subtraction unless opposite signs can overflow.
  if (((nextBits ^ previousBits) >> 31u) != 0u &&
      max(nextMagnitude, previousMagnitude) >= 0x7f000000u) {
    // Halve the larger normal operand in its encoding so the backend cannot factor out 0.5
    // and reintroduce an overflowing subtraction.
    let nextIsLarger = nextMagnitude >= previousMagnitude;
    let largerBits = select(previousBits, nextBits, nextIsLarger);
    let halfLarger = bitcast<f32>(largerBits - 0x00800000u);
    let halfSmaller = select(next, previous, nextIsLarger) * 0.5;
    let halfDifference = halfLarger - halfSmaller;
    return select(-halfDifference, halfDifference, nextIsLarger);
  }
  return (next - previous) * 0.5;
}

fn getVorticity(column: u32, row: u32, velocity: vec2<f32>) -> f32 {
  let left = max(column, 1u) - 1u;
  let right = min(column + 1u, WIDTH - 1u);
  let previous = max(row, 1u) - 1u;
  let next = min(row + 1u, HEIGHT - 1u);
  let velocityLeft = readVelocity(left, row);
  let velocityRight = readVelocity(right, row);
  let velocityPrevious = readVelocity(column, previous);
  let velocityNext = readVelocity(column, next);
  if (!isFiniteVelocity(velocity) || !isFiniteVelocity(velocityLeft) ||
      !isFiniteVelocity(velocityRight) || !isFiniteVelocity(velocityPrevious) ||
      !isFiniteVelocity(velocityNext)) {
    return getNaN();
  }
  let columnDerivative = vec2<f32>(
    getVelocityDerivative(velocityRight.x, velocityLeft.x, right - left),
    getVelocityDerivative(velocityRight.y, velocityLeft.y, right - left)
  );
  let rowDerivative = vec2<f32>(
    getVelocityDerivative(velocityNext.x, velocityPrevious.x, next - previous),
    getVelocityDerivative(velocityNext.y, velocityPrevious.y, next - previous)
  );
  let inverse = readInverseAxes();
  let derivativeVByX = columnDerivative.y * inverse.x + rowDerivative.y * inverse.z;
  let derivativeUByY = columnDerivative.x * inverse.y + rowDerivative.x * inverse.w;
  return derivativeVByX - derivativeUByY;
}
`;

export const PREPARE_VORTEX_SLICE_BODY = /* wgsl */ `
  let column = index % WIDTH;
  let row = index / WIDTH;
  let velocity = readVelocity(column, row);
  var vorticity = getNaN();
  if (planValidity[planValidityOffset] != 0u) {
    vorticity = getVorticity(column, row, velocity);
  }
  let velocityBase = fieldOffset + 2u * (2u * SLICE_INDEX * CELL_COUNT + index);
  let vorticityBase = velocityBase + 2u * CELL_COUNT;
  field[velocityBase] = velocity.x;
  field[velocityBase + 1u] = velocity.y;
  field[vorticityBase] = select(getNaN(), vorticity, isFiniteValue(vorticity));
  field[vorticityBase + 1u] = 0.0;
`;

export function getVortexScheduleWGSL(sliceCount: number, maximumIterations: number): string {
  return /* wgsl */ `
const LAST_SNAPSHOT: u32 = ${sliceCount - 1}u;
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
const OVER_BUDGET: f32 = ${GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS + 1}.0;
const FIRST_SPAN_WORD: u32 = ${VORTEX_SPAN_BASE}u;
const SPAN_WORDS: u32 = ${VORTEX_SPAN_WORDS}u;

struct IntegrationPlan {
  firstSnapshot: u32,
  lastSpan: u32,
  intervalCount: u32,
  usable: bool,
}

fn readPlan() -> IntegrationPlan {
  let first = readParameter(4u);
  let last = readParameter(5u);
  let length = readParameter(6u);
  let fraction = readParameter(FIRST_SPAN_WORD);
  let usable = isFiniteValue(first) && isFiniteValue(last) && isFiniteValue(length) &&
    isFiniteValue(fraction) && first >= 0.0 && first <= last && last <= f32(LAST_SNAPSHOT) &&
    length >= 0.0 && length <= OVER_BUDGET && fraction >= 0.0 && fraction <= 1.0 &&
    trunc(first) == first && trunc(last) == last && trunc(length) == length &&
    ((length == 0.0 && first == last) || (length > 0.0 && last < f32(LAST_SNAPSHOT)));
  if (!usable) { return IntegrationPlan(0u, 0u, 0u, false); }
  return IntegrationPlan(u32(first), u32(last), u32(length), true);
}
`;
}

export const VORTEX_PLAN_VALIDATION_WGSL = /* wgsl */ `
${UINT64_WGSL}

fn getAffineProduct(left: u32, right: u32) -> vec4<u32> {
  if ((left & 0x7fffffffu) == 0u || (right & 0x7fffffffu) == 0u) {
    return vec4<u32>(0u);
  }
  let leftExponent = (left >> 23u) & 255u;
  let rightExponent = (right >> 23u) & 255u;
  let product = multiplyUint32Wide(
    (left & 0x7fffffu) | select(0u, 0x800000u, leftExponent != 0u),
    (right & 0x7fffffu) | select(0u, 0x800000u, rightExponent != 0u)
  );
  // Canonicalize the exact product so equal values compare equal across exponent boundaries.
  let shift = select(firstTrailingBit(product.x) + 32u, firstTrailingBit(product.y), product.y != 0u);
  let exponent = max(leftExponent, 1u) + max(rightExponent, 1u) - 2u + shift;
  return vec4<u32>(shiftRightUint64(product, shift), exponent, (left ^ right) >> 31u);
}

fn hasInvertibleAxes() -> bool {
  let axes = bitcast<vec4<u32>>(readInverseAxes());
  if (any((axes & vec4<u32>(0x7fffffffu)) >= vec4<u32>(0x7f800000u))) { return false; }
  // A float32 determinant can round to zero or overflow for packed axes that are invertible.
  return any(getAffineProduct(axes.x, axes.w) != getAffineProduct(axes.y, axes.z));
}

fn getValidSpanCount(record: u32, startsAtKnot: bool, endsAtKnot: bool) -> u32 {
  let lower = readParameter(record);
  let upper = readParameter(record + 1u);
  let fractionStep = readParameter(record + 2u);
  let duration = readParameter(record + 3u);
  let count = readParameter(record + 4u);
  if (!(isFiniteValue(lower) && isFiniteValue(upper) && isFiniteValue(fractionStep) &&
      isFiniteValue(duration) && isFiniteValue(count) &&
      lower >= 0.0 && lower < upper && upper <= 1.0 &&
      (!startsAtKnot || lower == 0.0) && (!endsAtKnot || upper == 1.0) &&
      fractionStep > 0.0 && fractionStep <= 1.0 && duration > 0.0 &&
      count >= 1.0 && count <= OVER_BUDGET && trunc(count) == count)) { return 0u; }
  return u32(count);
}

fn isUsableVortexPlan(plan: IntegrationPlan) -> bool {
  if (!plan.usable || !hasInvertibleAxes()) { return false; }
  if (plan.intervalCount == 0u) {
    return plan.firstSnapshot < LAST_SNAPSHOT || readParameter(FIRST_SPAN_WORD) == 0.0;
  }
  let laterSpans = plan.lastSpan - plan.firstSnapshot;
  let firstCount = getValidSpanCount(FIRST_SPAN_WORD, false, laterSpans > 0u);
  if (firstCount == 0u) { return false; }
  var totalCount = firstCount;
  if (laterSpans > 0u) {
    let lastCount = getValidSpanCount(FIRST_SPAN_WORD + 2u * SPAN_WORDS, true, false);
    if (lastCount == 0u) { return false; }
    totalCount += lastCount;
    if (laterSpans > 1u) {
      let interiorCount = getValidSpanCount(FIRST_SPAN_WORD + SPAN_WORDS, true, true);
      if (interiorCount == 0u) { return false; }
      totalCount += (laterSpans - 1u) * interiorCount;
    }
  }
  return min(totalCount, u32(OVER_BUDGET)) == plan.intervalCount;
}
`;

export const VORTEX_PLAN_VALIDATION_BODY = /* wgsl */ `
  planValidity[planValidityOffset] = u32(isUsableVortexPlan(readPlan()));
`;

export const VORTEX_STATUS_BODY = /* wgsl */ `
  let plan = readPlan();
  let usable = planValidity[planValidityOffset] != 0u;
  let evidence = seedEvidenceMaximum[seedEvidenceMaximumOffset];
  let completed = evidence / 2u;
  let usableSeed = (evidence & 1u) == 1u;
  iterationCount[iterationCountOffset] = completed;
  converged[convergedOffset] = u32(usable && usableSeed && completed == plan.intervalCount);
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(usable && usableSeed && completed < plan.intervalCount);
  approximation[approximationOffset] = u32(usable);
`;

export function getVortexIntegrationWGSL(
  width: number,
  height: number,
  sliceCount: number,
  maximumIterations: number
): string {
  // Reuse the flow-map sampler on a moving 2x2 tile. The tile offset is kept in integer
  // raster coordinates so adding its magnitude cannot round away subcell motion.
  const sampling = getFieldSamplingWGSL('field', 2, 2)
    .replace('fieldOffset', '(fieldOffset + sampleOffset)')
    .replace(
      'row * FIELD_WIDTH + column',
      'min(tileOrigin.y + row, HEIGHT - 1u) * WIDTH + min(tileOrigin.x + column, WIDTH - 1u)'
    );
  return /* wgsl */ `
${NUMERIC_WGSL}
${getVortexGridWGSL(width, height)}
${getVortexScheduleWGSL(sliceCount, maximumIterations)}
var<private> sampleOffset: u32;
var<private> tileOrigin: vec2<u32>;
${sampling}
const PIXEL_EXTENT: vec4<f32> = vec4<f32>(0.0, 0.0, 1.0, 1.0);

struct GridPosition {
  centre: vec2<i32>,
  fraction: vec2<f32>,
}

struct Span {
  lower: f32,
  upper: f32,
  fractionStep: f32,
  stepDuration: f32,
  intervalCount: u32,
}

fn readSpan(plan: IntegrationPlan, snapshot: u32) -> Span {
  var record = FIRST_SPAN_WORD;
  if (snapshot != plan.firstSnapshot) {
    record += select(SPAN_WORDS, 2u * SPAN_WORDS, snapshot == plan.lastSpan);
  }
  return Span(
    readParameter(record), readParameter(record + 1u), readParameter(record + 2u),
    readParameter(record + 3u), u32(readParameter(record + 4u))
  );
}

fn advancePosition(position: GridPosition, displacement: vec2<f32>) -> GridPosition {
  if (!isFiniteVelocity(displacement) ||
      any(abs(displacement) >= vec2<f32>(f32(WIDTH + 1u), f32(HEIGHT + 1u)))) {
    return GridPosition(vec2<i32>(-1), vec2<f32>(0.0));
  }
  let whole = trunc(displacement);
  let local = position.fraction + (displacement - whole);
  let localWhole = trunc(local);
  let remainder = local - localWhole;
  let carry = select(vec2<i32>(0), vec2<i32>(1), remainder >= vec2<f32>(0.5)) -
    select(vec2<i32>(0), vec2<i32>(1), remainder < vec2<f32>(-0.5));
  return GridPosition(
    position.centre + vec2<i32>(whole + localWhole) + carry,
    remainder - vec2<f32>(carry)
  );
}

fn sampleSnapshot(position: GridPosition, snapshot: u32, plane: u32) -> vec3<f32> {
  if (any(position.centre < vec2<i32>(0)) ||
      any(position.centre >= vec2<i32>(i32(WIDTH), i32(HEIGHT)))) {
    return vec3<f32>(0.0);
  }
  let limit = vec2<i32>(i32(WIDTH - 1u), i32(HEIGHT - 1u));
  let lower = select(vec2<f32>(0.0), vec2<f32>(-0.5), position.centre > vec2<i32>(0));
  let upper = select(vec2<f32>(0.0), vec2<f32>(0.5), position.centre < limit);
  let fraction = clamp(position.fraction, lower, upper);
  let previous = select(vec2<i32>(0), vec2<i32>(1), fraction < vec2<f32>(0.0));
  tileOrigin = vec2<u32>(position.centre - previous);
  let weight = fraction + vec2<f32>(previous);
  sampleOffset = 2u * (2u * snapshot + plane) * CELL_COUNT;
  return sampleField(vec2<f32>(0.5) + weight, PIXEL_EXTENT);
}

fn sampleInterval(position: GridPosition, snapshot: u32, weight: f32, plane: u32) -> vec2<f32> {
  let first = sampleSnapshot(position, snapshot, plane);
  let second = sampleSnapshot(position, snapshot + 1u, plane);
  if (first.z == 0.0 || second.z == 0.0) { return vec2<f32>(getNaN()); }
  return mix(first.xy, second.xy, weight);
}

fn sampleVelocity(position: GridPosition, snapshot: u32, weight: f32) -> vec2<f32> {
  if (weight > 0.0 && weight < 1.0) {
    return sampleInterval(position, snapshot, weight, 0u);
  }
  let selected = min(snapshot + u32(weight >= 1.0), LAST_SNAPSHOT);
  let value = sampleSnapshot(position, selected, 0u);
  return select(vec2<f32>(getNaN()), value.xy, value.z != 0.0);
}

fn interpolateVorticity(first: f32, second: f32, weight: f32) -> f32 {
  if (!isFiniteValue(first) || !isFiniteValue(second)) { return getNaN(); }
  return mix(first, second, weight);
}

fn readMean(snapshot: u32) -> f32 {
  return meanVorticity[meanVorticityOffset + snapshot];
}

fn readSeedCurl(cell: u32, snapshot: u32) -> f32 {
  return field[fieldOffset + 2u * ((2u * snapshot + 1u) * CELL_COUNT + cell)];
}

fn getVorticityDeviation(vorticity: f32, mean: f32) -> f32 {
  if (!isFiniteValue(vorticity) || !isFiniteValue(mean)) { return getNaN(); }
  return abs(vorticity - mean);
}

fn getSeedDeviation(cell: u32, snapshot: u32, weight: f32) -> f32 {
  if (weight <= 0.0 || weight >= 1.0) {
    let selected = min(snapshot + u32(weight >= 1.0), LAST_SNAPSHOT);
    return getVorticityDeviation(readSeedCurl(cell, selected), readMean(selected));
  }
  let vorticity = interpolateVorticity(readSeedCurl(cell, snapshot), readSeedCurl(cell, snapshot + 1u), weight);
  let mean = interpolateVorticity(readMean(snapshot), readMean(snapshot + 1u), weight);
  return getVorticityDeviation(vorticity, mean);
}

fn toGridVelocity(velocity: vec2<f32>, inverse: vec4<f32>) -> vec2<f32> {
  return vec2<f32>(dot(inverse.xy, velocity), dot(inverse.zw, velocity));
}
`;
}

export const INTEGRATE_VORTEX_BODY = /* wgsl */ `
  let plan = readPlan();
  var snapshot = plan.firstSnapshot;
  var span = readSpan(plan, snapshot);
  var instantaneous = getNaN();
  if (plan.usable) {
    instantaneous = getSeedDeviation(index, snapshot, span.lower);
  }
  let ivdIsValid = isFiniteValue(instantaneous);
  ivd[ivdOffset + index] = select(getNaN(), instantaneous, ivdIsValid);
  ivdValidity[ivdValidityOffset + index] = u32(ivdIsValid);

  var trajectoryIsValid = ivdIsValid;
  var integral = 0.0;
  var position = GridPosition(vec2<i32>(i32(index % WIDTH), i32(index / WIDTH)), vec2<f32>(0.0));
  let inverse = readInverseAxes();
  var spanIteration = 0u;
  var completed = 0u;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    if (!trajectoryIsValid || iteration >= plan.intervalCount) { break; }
    if (snapshot > plan.lastSpan || spanIteration >= span.intervalCount || !(span.stepDuration > 0.0)) {
      trajectoryIsValid = false;
      break;
    }
    let weight = min(span.upper, span.lower + f32(spanIteration) * span.fractionStep);
    let middleWeight = min(span.upper, span.lower + (f32(spanIteration) + 0.5) * span.fractionStep);
    let lastInSpan = spanIteration + 1u == span.intervalCount;
    let endWeight = select(
      min(span.upper, span.lower + f32(spanIteration + 1u) * span.fractionStep),
      span.upper,
      lastInSpan
    );
    // Both sides of the snapshot span must be defined, even if the midpoint weight rounds
    // onto a knot. Adjacent spans never get skipped by a large requested step.
    let mean = interpolateVorticity(readMean(snapshot), readMean(snapshot + 1u), middleWeight);
    let firstVelocity = sampleVelocity(position, snapshot, weight);
    if (!isFiniteVelocity(firstVelocity) || !isFiniteValue(mean)) {
      trajectoryIsValid = false;
      break;
    }
    let midpoint = advancePosition(position, (0.5 * span.stepDuration) * toGridVelocity(firstVelocity, inverse));
    let middleVelocity = sampleInterval(midpoint, snapshot, middleWeight, 0u);
    let vorticity = sampleInterval(midpoint, snapshot, middleWeight, 1u).x;
    let deviation = getVorticityDeviation(vorticity, mean);
    if (!isFiniteVelocity(middleVelocity) || !isFiniteValue(deviation)) {
      trajectoryIsValid = false;
      break;
    }
    position = advancePosition(position, span.stepDuration * toGridVelocity(middleVelocity, inverse));
    if (!isFiniteVelocity(sampleVelocity(position, snapshot, endWeight))) {
      trajectoryIsValid = false;
      break;
    }
    integral += span.stepDuration * deviation;
    if (!isFiniteValue(integral)) {
      trajectoryIsValid = false;
      break;
    }
    completed++;
    spanIteration++;
    if (lastInSpan && snapshot < plan.lastSpan) {
      snapshot++;
      span = readSpan(plan, snapshot);
      spanIteration = 0u;
    }
  }
  lavd[lavdOffset + index] = select(getNaN(), integral, trajectoryIsValid);
  validity[validityOffset + index] = u32(trajectoryIsValid);
  // A usable seed completed every available interval. On a tie, its low bit wins the maximum.
  seedEvidence[seedEvidenceOffset + index] = 2u * completed + u32(trajectoryIsValid);
`;

export const VORTEX_CENTRE_FLAGS_BODY = /* wgsl */ `
  flags[flagsOffset + index] = 0u;
  let column = index % WIDTH;
  let row = index / WIDTH;
  if (converged[convergedOffset] == 0u || column == 0u || column + 1u == WIDTH ||
      row == 0u || row + 1u == HEIGHT || validity[validityOffset + index] == 0u) { return; }
  let threshold = readParameter(${VORTEX_THRESHOLD_SLOT}u);
  let value = lavd[lavdOffset + index];
  if (!isFiniteValue(threshold) || threshold < 0.0 || value <= threshold) { return; }
  for (var neighbourRow = 0u; neighbourRow < 3u; neighbourRow++) {
    for (var neighbourColumn = 0u; neighbourColumn < 3u; neighbourColumn++) {
      let neighbour = (row - 1u + neighbourRow) * WIDTH + column - 1u + neighbourColumn;
      if (neighbour == index) { continue; }
      if (validity[validityOffset + neighbour] == 0u ||
          lavd[lavdOffset + neighbour] >= value) { return; }
    }
  }
  flags[flagsOffset + index] = 1u;
`;
