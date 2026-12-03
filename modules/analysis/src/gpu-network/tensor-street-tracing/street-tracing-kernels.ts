// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {SMALLEST_SYMMETRIC_EIGEN_2_WGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUTensorFieldStreetTracingProps} from './gpu-tensor-field-street-tracing';
import {
  GPU_TENSOR_STREET_BASIS_STRIDE,
  STREET_TRACING_COORDINATE_ERROR_FACTOR,
  STREET_TRACING_MAXIMUM_CONDITION,
  STREET_TRACING_MAXIMUM_COORDINATE,
  STREET_TRACING_MAXIMUM_RAW_ELEVATION,
  STREET_TRACING_MAXIMUM_WEIGHT,
  STREET_TRACING_MINIMUM_DETERMINANT,
  STREET_TRACING_SEPARATION_ERROR_DIVISOR
} from './street-tracing-parameters';

export const STREET_TRACING_UNDECIDED = 0;
export const STREET_TRACING_ACCEPTED = 1;
export const STREET_TRACING_REJECTED = 2;
export const STREET_TRACING_SPAN_STRIDE = 5;
export const STREET_TRACING_STATE_WORDS = 4;
// State words: valid parameters, executed rounds, next-round atomic pending flag, final pending.
export const STREET_TRACING_AFFINE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
fn finiteVector(value: vec2f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}
fn parameter(word: u32) -> f32 {
  return settings[settingsOffset + word];
}
fn columnAxis() -> vec2f { return vec2f(parameter(2u), parameter(4u)); }
fn rowAxis() -> vec2f { return vec2f(parameter(3u), parameter(5u)); }
fn affineExtent() -> vec2f {
  return abs(vec2f(parameter(0u), parameter(1u))) +
    abs(columnAxis()) * f32(WIDTH) + abs(rowAxis()) * f32(HEIGHT);
}
fn coordinateError() -> f32 {
  return length(affineExtent()) * ${getWGSLFloatLiteral(STREET_TRACING_COORDINATE_ERROR_FACTOR)};
}
fn inverseColumn() -> vec2f { return vec2f(parameter(5u), -parameter(3u)) / parameter(6u); }
fn inverseRow() -> vec2f { return vec2f(-parameter(4u), parameter(2u)) / parameter(6u); }
fn pixelToWorld(position: vec2f) -> vec2f {
  let pixel = position + vec2f(PIXEL_SHIFT);
  return vec2f(parameter(0u), parameter(1u)) + columnAxis() * pixel.x + rowAxis() * pixel.y;
}
`;

export const STREET_TRACING_EIGEN_WGSL = /* wgsl */ `
${SMALLEST_SYMMETRIC_EIGEN_2_WGSL}
fn majorDirection(tensor: vec2f) -> vec2f {
  if (!finiteVector(tensor) || all(tensor == vec2f(0.0))) { return vec2f(0.0); }
  // The major eigenvector of T is the minor eigenvector of -T.
  return getSmallestSymmetricEigen2(-tensor.x, -tensor.y, tensor.x).vector;
}
fn perpendicular(direction: vec2f) -> vec2f { return vec2f(-direction.y, direction.x); }
`;

export function getStreetGridWGSL({grid}: GPUTensorFieldStreetTracingProps): string {
  return /* wgsl */ `
const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;
const PIXEL_SHIFT: f32 = ${grid.pixelInterpretation === 'point' ? '-0.5' : '0.0'};
`;
}

export function getStreetInitializationWGSL(props: GPUTensorFieldStreetTracingProps): string {
  const basisCount = (props.basis?.length ?? 0) / GPU_TENSOR_STREET_BASIS_STRIDE;
  return /* wgsl */ `
const MAXIMUM_COORDINATE: f32 = ${getWGSLFloatLiteral(STREET_TRACING_MAXIMUM_COORDINATE)};
const MAXIMUM_WEIGHT: f32 = ${getWGSLFloatLiteral(STREET_TRACING_MAXIMUM_WEIGHT)};
const GRID_DIRECTION_NORM_TOLERANCE: f32 = 0.000001;
fn bounded(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}
fn validParameters() -> bool {
  let origin = vec2f(parameter(0u), parameter(1u));
  let column = columnAxis();
  let row = rowAxis();
  let determinant = parameter(6u);
  if (!finiteVector(origin) || !finiteVector(column) || !finiteVector(row) ||
      !isFiniteValue(determinant) ||
      abs(determinant) < ${getWGSLFloatLiteral(STREET_TRACING_MINIMUM_DETERMINANT)}) { return false; }
  let expectedDeterminant = column.x * row.y - row.x * column.y;
  if (!isFiniteValue(expectedDeterminant) ||
      abs(determinant - expectedDeterminant) > abs(determinant) * 0.00025) { return false; }
  let inverseNorm = max(length(inverseColumn()), length(inverseRow()));
  let conditionNumber = max(length(column), length(row)) * inverseNorm;
  let extent = affineExtent();
  let stepLength = parameter(8u);
  let separation = parameter(9u);
  let tolerance = snapTolerance[snapToleranceOffset];
  return finiteVector(extent) && all(extent <= vec2f(MAXIMUM_COORDINATE)) &&
    bounded(conditionNumber, 0.0, ${getWGSLFloatLiteral(STREET_TRACING_MAXIMUM_CONDITION)}) &&
    bounded(stepLength, 0.0, MAXIMUM_COORDINATE) && stepLength > 0.0 && stepLength * inverseNorm <= 0.5 &&
    bounded(separation, 0.0, MAXIMUM_COORDINATE) && separation > 0.0 && bounded(parameter(7u), 0.0, 1.0) &&
    coordinateError() <= separation / ${STREET_TRACING_SEPARATION_ERROR_DIVISOR}.0 &&
    bounded(parameter(10u), 0.0, MAXIMUM_WEIGHT) && bounded(parameter(11u), 0.0, MAXIMUM_WEIGHT) &&
    bounded(tolerance, 0.0, MAXIMUM_COORDINATE)
    ${props.elevation ? '' : '&& parameter(11u) == 0.0'};
}
fn validBasis() -> bool {
  ${
    props.basis
      ? /* wgsl */ `
  for (var element = 0u; element < ${basisCount}u; element++) {
    let base = basisOffset + ${GPU_TENSOR_STREET_BASIS_STRIDE}u * element;
    if (!bounded(basis[base], -MAXIMUM_COORDINATE, MAXIMUM_COORDINATE) ||
        !bounded(basis[base + 1u], -MAXIMUM_COORDINATE, MAXIMUM_COORDINATE) ||
        !bounded(basis[base + 2u], -1.0, 1.0) || !bounded(basis[base + 3u], -1.0, 1.0) ||
        !bounded(basis[base + 4u], 0.0, MAXIMUM_WEIGHT) ||
        !bounded(basis[base + 5u], 0.0, MAXIMUM_WEIGHT) || !isFiniteValue(basis[base + 6u]) ||
        (basis[base + 6u] != 0.0 && basis[base + 6u] != 1.0)) { return false; }
    let direction = vec2f(basis[base + 2u], basis[base + 3u]);
    if (basis[base + 6u] == 0.0 && abs(dot(direction, direction) - 1.0) > GRID_DIRECTION_NORM_TOLERANCE) {
      return false;
    }
  }`
      : ''
  }
  return true;
}
`;
}

export function getStreetFieldWGSL(props: GPUTensorFieldStreetTracingProps): string {
  const {elevation, waterMask} = props;
  const basisCount = (props.basis?.length ?? 0) / GPU_TENSOR_STREET_BASIS_STRIDE;
  const elevationNoData = elevation?.noDataValue;
  return /* wgsl */ `
fn cellIndex(cell: vec2u) -> u32 { return cell.y * WIDTH + cell.x; }
fn doubledDirection(direction: vec2f) -> vec2f {
  return vec2f(direction.x * direction.x - direction.y * direction.y, 2.0 * direction.x * direction.y);
}
${
  elevation
    ? /* wgsl */ `
fn readHeight(cell: vec2u) -> vec2f {
  let cellRow = cellIndex(cell);
  let raw = elevations[elevationsOffset + cellRow];
  let value = raw * ${getWGSLFloatLiteral(elevation.scale ?? 1)} + ${getWGSLFloatLiteral(elevation.offset ?? 0)};
  if (!isFiniteValue(raw) || abs(raw) > ${getWGSLFloatLiteral(STREET_TRACING_MAXIMUM_RAW_ELEVATION)}
      || !isFiniteValue(value)
      ${elevation.validity ? '|| heightValidity[heightValidityOffset + cellRow] == 0u' : ''}
      ${
        elevationNoData !== undefined && !Number.isNaN(elevationNoData)
          ? `|| raw == ${getWGSLFloatLiteral(elevationNoData)}`
          : ''
      }) {
    return vec2f(0.0);
  }
  return vec2f(raw, 1.0);
}
fn terrainGradient(cell: vec2u) -> vec3f {
  let center = readHeight(cell);
  if (center.y == 0.0) { return vec3f(0.0); }
  let west = vec2u(max(cell.x, 1u) - 1u, cell.y);
  let east = vec2u(min(cell.x + 1u, WIDTH - 1u), cell.y);
  let earlier = vec2u(cell.x, max(cell.y, 1u) - 1u);
  let later = vec2u(cell.x, min(cell.y + 1u, HEIGHT - 1u));
  let westHeight = readHeight(west);
  let eastHeight = readHeight(east);
  let earlierHeight = readHeight(earlier);
  let laterHeight = readHeight(later);
  if (westHeight.y * eastHeight.y * earlierHeight.y * laterHeight.y == 0.0) {
    return vec3f(0.0);
  }
  let scale = ${getWGSLFloatLiteral(elevation.scale ?? 1)};
  if (scale == 0.0) { return vec3f(0.0, 0.0, 1.0); }
  // Calibration offset cancels, so differencing the raw values retains small slopes.
  let columnDerivative = (eastHeight.x - westHeight.x) * (scale / f32(max(east.x - west.x, 1u)));
  let rowDerivative = (laterHeight.x - earlierHeight.x) * (scale / f32(max(later.y - earlier.y, 1u)));
  return vec3f(columnDerivative * inverseColumn() + rowDerivative * inverseRow(), 1.0);
}
`
    : ''
}
fn evaluateCell(index: u32) -> vec3f {
  if (state[stateOffset] == 0u) { return vec3f(0.0); }
  ${
    waterMask
      ? /* wgsl */ `
  let water = waterCells[waterCellsOffset + index];
  if (water != 0u
      ${waterMask.validity ? '|| waterValidity[waterValidityOffset + index] == 0u' : ''}
      ${waterMask.noDataValue !== undefined ? `|| water == ${waterMask.noDataValue}u` : ''}) {
    return vec3f(0.0);
  }`
      : ''
  }
  let cell = vec2u(index % WIDTH, index / WIDTH);
  var tensor = vec2f(0.0);
  ${
    elevation
      ? /* wgsl */ `
  let terrain = terrainGradient(cell);
  let gradient = terrain.xy;
  if (terrain.z == 0.0 || !finiteVector(gradient)) { return vec3f(0.0); }
  let slope = length(gradient);
  if (!isFiniteValue(slope) || slope > parameter(10u)) { return vec3f(0.0); }
  if (slope > 0.0) {
    // Rotate the major axis a quarter turn from the gradient. Doubling the angle negates the tensor.
    tensor = -doubledDirection(gradient / slope) * (slope * parameter(11u));
  }`
      : ''
  }
  ${
    props.basis
      ? /* wgsl */ `
  let world = pixelToWorld(vec2f(cell) + vec2f(0.5));
  for (var element = 0u; element < ${basisCount}u; element++) {
    let base = basisOffset + ${GPU_TENSOR_STREET_BASIS_STRIDE}u * element;
    let delta = world - vec2f(basis[base], basis[base + 1u]);
    let scaledDelta = sqrt(basis[base + 5u]) * delta;
    var component = vec2f(basis[base + 2u], basis[base + 3u]);
    if (basis[base + 6u] == 1.0) { component = -doubledDirection(delta); }
    tensor += component * (basis[base + 4u] * exp(-dot(scaledDelta, scaledDelta)));
  }`
      : ''
  }
  if (!finiteVector(tensor)) { return vec3f(0.0); }
  return vec3f(tensor, 1.0);
}
`;
}

export function getStreetPathWGSL(props: GPUTensorFieldStreetTracingProps): string {
  return /* wgsl */ `
const STEPS_PER_DIRECTION: u32 = ${props.stepsPerDirection}u;
const PATH_STRIDE: u32 = 2u * STEPS_PER_DIRECTION + 1u;
const SPAN_STRIDE: u32 = ${STREET_TRACING_SPAN_STRIDE}u;
const UNDECIDED: u32 = ${STREET_TRACING_UNDECIDED}u;
const ACCEPTED: u32 = ${STREET_TRACING_ACCEPTED}u;
const REJECTED: u32 = ${STREET_TRACING_REJECTED}u;
fn readCandidate(slot: u32) -> vec2f {
  let component = candidatesOffset + 2u * slot;
  return vec2f(candidates[component], candidates[component + 1u]);
}
`;
}

export function getStreetTraceWGSL(props: GPUTensorFieldStreetTracingProps): string {
  return /* wgsl */ `
${PHILOX_WGSL}
const SEED_COLUMNS: u32 = ${props.seedColumns}u;
const SEED_ROWS: u32 = ${props.seedRows}u;
fn readCell(cell: vec2u) -> vec3f {
  let word = fieldOffset + 3u * (cell.y * WIDTH + cell.x);
  return vec3f(field[word], field[word + 1u], field[word + 2u]);
}
fn inside(position: vec2f) -> bool {
  return finiteVector(position) && all(position >= vec2f(0.0)) &&
    all(position < vec2f(f32(WIDTH), f32(HEIGHT)));
}
fn allowedSegment(first: vec2f, second: vec2f) -> bool {
  if (!inside(first) || !inside(second)) { return false; }
  let lower = vec2u(floor(min(first, second)));
  let upper = vec2u(floor(max(first, second)));
  // Inverse-affine row norms bound a requested step to half a pixel in either axis.
  if (any(upper - lower > vec2u(1u))) { return false; }
  for (var row = lower.y; row <= upper.y; row++) {
    for (var column = lower.x; column <= upper.x; column++) {
      if (readCell(vec2u(column, row)).z == 0.0) { return false; }
    }
  }
  return true;
}
// The positive normalization for usable taps changes neither the directions nor the zeros.
// Its omission leaves a bilinear numerator on each patch between sample centers.
fn sampleTensorNumerator(position: vec2f) -> vec2f {
  let last = vec2u(WIDTH - 1u, HEIGHT - 1u);
  let center = clamp(position - vec2f(0.5), vec2f(0.0), vec2f(last));
  let lower = vec2u(floor(center));
  let fraction = center - vec2f(lower);
  var total = vec2f(0.0);
  for (var corner = 0u; corner < 4u; corner++) {
    let offset = vec2u(corner & 1u, corner >> 1u);
    let weight = select(vec2f(1.0) - fraction, fraction, offset != vec2u(0u));
    let value = readCell(min(lower + offset, last));
    let combined = weight.x * weight.y * value.z;
    total += combined * value.xy;
  }
  return total;
}
fn sampleTensor(position: vec2f) -> vec2f {
  if (!inside(position) || readCell(vec2u(floor(position))).z == 0.0) { return vec2f(0.0); }
  return sampleTensorNumerator(position);
}

const TENSOR_SUBDIVISION_DEPTH: u32 = 8u;
struct TensorPatch {
  first: vec2f,
  control: vec2f,
  last: vec2f,
  depth: u32,
}
fn tensorPatchMayVanish(first: vec2f, middle: vec2f, last: vec2f) -> bool {
  let extent = max(max(abs(first), abs(middle)), abs(last));
  let magnitude = max(extent.x, extent.y);
  if (magnitude == 0.0) { return true; }
  let tolerance = vec2f(0.000004 * magnitude);
  // Along a straight segment, a bilinear tensor numerator is a quadratic. These
  // three Bernstein controls bound both components over the entire subsegment.
  var pending: array<TensorPatch, TENSOR_SUBDIVISION_DEPTH + 1u>;
  pending[0] = TensorPatch(first, 2.0 * middle - 0.5 * (first + last), last, 0u);
  var count = 1u;
  for (var inspection = 0u; inspection < (2u << TENSOR_SUBDIVISION_DEPTH) - 1u; inspection++) {
    if (count == 0u) { return false; }
    count--;
    let interval = pending[count];
    let lower = min(interval.first, min(interval.control, interval.last));
    let upper = max(interval.first, max(interval.control, interval.last));
    if (any(lower > tolerance) || any(upper < -tolerance)) { continue; }
    if (interval.depth == TENSOR_SUBDIVISION_DEPTH) { return true; }
    let leftControl = 0.5 * (interval.first + interval.control);
    let rightControl = 0.5 * (interval.control + interval.last);
    let split = 0.5 * (leftControl + rightControl);
    pending[count] = TensorPatch(split, rightControl, interval.last, interval.depth + 1u);
    pending[count + 1u] = TensorPatch(interval.first, leftControl, split, interval.depth + 1u);
    count += 2u;
  }
  return count != 0u;
}
fn patchMayVanish(start: vec2f, difference: vec2f, lower: f32, upper: f32) -> bool {
  if (lower >= upper) { return false; }
  return tensorPatchMayVanish(
    sampleTensorNumerator(start + difference * lower),
    sampleTensorNumerator(start + difference * (0.5 * (lower + upper))),
    sampleTensorNumerator(start + difference * upper)
  );
}
fn knotFraction(first: f32, last: f32) -> f32 {
  if (first == last) { return 1.0; }
  let knot = floor(min(first, last) - 0.5) + 1.5;
  let fraction = (knot - first) / (last - first);
  return select(1.0, fraction, fraction > 0.0 && fraction < 1.0);
}
fn segmentMayVanish(first: vec2f, last: vec2f) -> bool {
  // A step or closure spans less than one pixel per axis, hence at most two knots.
  let columnKnot = knotFraction(first.x, last.x);
  let rowKnot = knotFraction(first.y, last.y);
  let earlier = min(columnKnot, rowKnot);
  let later = max(columnKnot, rowKnot);
  let difference = last - first;
  return patchMayVanish(first, difference, 0.0, earlier) ||
    patchMayVanish(first, difference, earlier, later) ||
    patchMayVanish(first, difference, later, 1.0);
}
fn alignDirection(position: vec2f, family: u32, previous: vec2f) -> vec2f {
  let direction = majorDirection(sampleTensor(position));
  let oriented = select(direction, perpendicular(direction), family == 1u);
  return select(oriented, -oriented, dot(oriented, previous) < 0.0);
}
fn pixelDisplacement(direction: vec2f) -> vec2f {
  let planar = direction * parameter(8u);
  return vec2f(dot(inverseColumn(), planar), dot(inverseRow(), planar));
}
fn writeCandidate(slot: u32, point: vec2f) {
  let component = candidatesOffset + 2u * slot;
  candidates[component] = point.x;
  candidates[component + 1u] = point.y;
}
const TRACE_WALKING: u32 = 0u;
const TRACE_STOPPED: u32 = 1u;
const TRACE_CLOSED: u32 = 2u;
const MINIMUM_CLOSURE_STEPS: u32 = 6u;
const CLOSURE_DISTANCE_IN_STEPS: f32 = 1.05;
struct TraceArm {
  position: vec2f,
  direction: vec2f,
  steps: u32,
  mode: u32,
}
fn advanceArm(
  arm: TraceArm, other: TraceArm, family: u32, centerSlot: u32, sign: i32
) -> TraceArm {
  if (arm.mode != TRACE_WALKING || arm.steps == STEPS_PER_DIRECTION) { return arm; }
  let stopped = TraceArm(arm.position, arm.direction, arm.steps, TRACE_STOPPED);
  let first = alignDirection(arm.position, family, arm.direction);
  if (all(first == vec2f(0.0))) { return stopped; }
  let midpoint = arm.position + 0.5 * pixelDisplacement(first);
  if (!allowedSegment(arm.position, midpoint) || segmentMayVanish(arm.position, midpoint)) {
    return stopped;
  }
  let middle = alignDirection(midpoint, family, first);
  if (all(middle == vec2f(0.0))) { return stopped; }

  var next = arm.position + pixelDisplacement(middle);
  var mode = TRACE_WALKING;
  let gap = other.position - arm.position;
  let planarGap = columnAxis() * gap.x + rowAxis() * gap.y;
  let distance = length(planarGap);
  // Wait until the tips have separated, then connect approaching opposite tangents.
  // Write the other tip verbatim so the retained ring closes with identical endpoints.
  if (arm.steps + other.steps >= MINIMUM_CLOSURE_STEPS && distance > 0.0 &&
      distance <= CLOSURE_DISTANCE_IN_STEPS * parameter(8u) &&
      dot(middle, planarGap) > 0.5 * distance && dot(middle, other.direction) < -0.5 &&
      allowedSegment(arm.position, other.position) && !segmentMayVanish(arm.position, other.position)) {
    next = other.position;
    mode = TRACE_CLOSED;
  }
  if (!allowedSegment(arm.position, next) || segmentMayVanish(arm.position, next) ||
      all(pixelToWorld(arm.position) == pixelToWorld(next))) {
    return stopped;
  }
  let steps = arm.steps + 1u;
  writeCandidate(u32(i32(centerSlot) + sign * i32(steps)), next);
  return TraceArm(next, middle, steps, select(mode, TRACE_STOPPED, mode != TRACE_CLOSED && steps == STEPS_PER_DIRECTION));
}
fn traceSeed(index: u32) {
  let spanBase = spansOffset + SPAN_STRIDE * index;
  spans[spanBase] = 0u;
  spans[spanBase + 1u] = 0u;
  spans[spanBase + 2u] = 0u;
  spans[spanBase + 3u] = 0u;
  spans[spanBase + 4u] = REJECTED;
  if (atomicLoad(&state[stateOffset]) == 0u) { return; }
  let seedIndex = index / 2u;
  let family = index % 2u;
  let draw = philox4x32(vec4u(seedIndex, 0u, 0u, 0u),
    vec2u(seedWord[seedWordOffset], ${PHILOX_PURPOSES.streamlinesJitter.id}u));
  let jitter = mix(vec2f(0.5), vec2f(philoxOpenUnitFloat(draw.x), philoxOpenUnitFloat(draw.y)), parameter(7u));
  let lattice = vec2f(f32(seedIndex % SEED_COLUMNS), f32(seedIndex / SEED_COLUMNS));
  let start = (lattice + jitter) * vec2f(f32(WIDTH) / f32(SEED_COLUMNS), f32(HEIGHT) / f32(SEED_ROWS));
  let direction = alignDirection(start, family, vec2f(0.0));
  if (all(direction == vec2f(0.0))) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  writeCandidate(centerSlot, start);
  var backward = TraceArm(start, -direction, 0u, TRACE_WALKING);
  var forward = TraceArm(start, direction, 0u, TRACE_WALKING);
  for (var increment = 0u; increment < STEPS_PER_DIRECTION; increment++) {
    backward = advanceArm(backward, forward, family, centerSlot, -1);
    if (backward.mode == TRACE_CLOSED) { break; }
    forward = advanceArm(forward, backward, family, centerSlot, 1);
    if (forward.mode == TRACE_CLOSED || (backward.mode == TRACE_STOPPED && forward.mode == TRACE_STOPPED)) {
      break;
    }
  }
  if (backward.steps + forward.steps == 0u) { return; }
  spans[spanBase] = backward.steps;
  spans[spanBase + 1u] = forward.steps;
  spans[spanBase + 4u] = UNDECIDED;
  keys[keysOffset + index] = ((draw.z >> 16u) << 16u) | (0xffffu - seedIndex);
  atomicOr(&state[stateOffset + 2u], 1u);
}
`;
}

// A capsule lies in this expanded pixel AABB. If two different polylines are closer than
// separation, the pixel position of their Euclidean midpoint belongs to both AABBs, and thus to
// a shared bin. Bounds are clipped to the convex domain, which also contains the midpoint.
export const STREET_TRACING_OCCUPANCY_WGSL = /* wgsl */ `
struct CellBounds { lower: vec2u, upper: vec2u, }
fn getCellBounds(first: vec2f, second: vec2f) -> CellBounds {
  let rowNorms = vec2f(length(inverseColumn()), length(inverseRow()));
  let separation = parameter(9u) + 2.0 * coordinateError();
  // The packed determinant can differ from the affine's exact determinant. Cover the
  // validation tolerance before transforming the enlarged world-space separation.
  let radius = (0.5005 * separation) * rowNorms;
  let pitch = max(1.0, 2.0 * max(radius.x, radius.y));
  let last = vec2f(f32(WIDTH - 1u), f32(HEIGHT - 1u));
  // One small pixel-space halo accounts for a few float32 ulps at the maximum grid axis.
  let halo = radius + vec2f(0.002);
  let lower = clamp(floor((min(first, second) - halo) / pitch), vec2f(0.0), last);
  let upper = clamp(floor((max(first, second) + halo) / pitch), vec2f(0.0), last);
  return CellBounds(vec2u(lower), vec2u(upper));
}
fn occupancyCell(family: u32, column: u32, row: u32) -> u32 {
  return (family * HEIGHT + row) * WIDTH + column;
}
`;

export const STREET_TRACING_CLAIM_WGSL = /* wgsl */ `
fn canReserve(bounds: CellBounds, family: u32) -> bool {
  for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
    for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
      if (occupied[occupiedOffset + occupancyCell(family, column, row)] != 0u) { return false; }
    }
  }
  return true;
}
fn claimLine(index: u32) {
  let spanBase = spansOffset + index * SPAN_STRIDE;
  if (spans[spanBase + 4u] != UNDECIDED) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  let center = readCandidate(centerSlot);
  let family = index % 2u;
  if (!canReserve(getCellBounds(center, center), family)) {
    spans[spanBase + 4u] = REJECTED;
    return;
  }
  var backward = 0u;
  for (var distance = 0u; distance < STEPS_PER_DIRECTION; distance++) {
    if (distance >= spans[spanBase]) { break; }
    let slot = centerSlot - distance;
    if (!canReserve(getCellBounds(readCandidate(slot - 1u), readCandidate(slot)), family)) { break; }
    backward++;
  }
  var forward = 0u;
  for (var distance = 0u; distance < STEPS_PER_DIRECTION; distance++) {
    if (distance >= spans[spanBase + 1u]) { break; }
    let slot = centerSlot + distance;
    if (!canReserve(getCellBounds(readCandidate(slot), readCandidate(slot + 1u)), family)) { break; }
    forward++;
  }
  if (backward + forward == 0u) {
    spans[spanBase + 4u] = REJECTED;
    return;
  }
  spans[spanBase + 2u] = backward;
  spans[spanBase + 3u] = forward;
  let key = keys[keysOffset + index];
  let first = centerSlot - backward;
  let last = centerSlot + forward;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        atomicMax(&claims[claimsOffset + occupancyCell(family, column, row)], key);
      }
    }
  }
}
`;

export const STREET_TRACING_DECIDE_WGSL = /* wgsl */ `
fn decideLine(index: u32) {
  let spanBase = spansOffset + index * SPAN_STRIDE;
  if (spans[spanBase + 4u] != UNDECIDED) { return; }
  let centerSlot = index * PATH_STRIDE + STEPS_PER_DIRECTION;
  let first = centerSlot - spans[spanBase + 2u];
  let last = centerSlot + spans[spanBase + 3u];
  let key = keys[keysOffset + index];
  let family = index % 2u;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        if (claims[claimsOffset + occupancyCell(family, column, row)] != key) {
          atomicOr(&state[stateOffset + 2u], 1u);
          return;
        }
      }
    }
  }
  // Accepted lines of this family claimed disjoint cells. Multiple visits within this invocation
  // may write the same cell, but no two invocations can write it.
  spans[spanBase + 4u] = ACCEPTED;
  for (var segment = 0u; segment < PATH_STRIDE - 1u; segment++) {
    let slot = first + segment;
    if (slot >= last) { break; }
    let bounds = getCellBounds(readCandidate(slot), readCandidate(slot + 1u));
    for (var row = bounds.lower.y; row <= bounds.upper.y; row++) {
      for (var column = bounds.lower.x; column <= bounds.upper.x; column++) {
        occupied[occupiedOffset + occupancyCell(family, column, row)] = 1u;
      }
    }
  }
}
`;
