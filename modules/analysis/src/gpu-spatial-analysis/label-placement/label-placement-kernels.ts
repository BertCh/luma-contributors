// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_COORDINATE_MAGNITUDE,
  MAXIMUM_REFINEMENT_STEP,
  MINIMUM_CELL_SIZE
} from './label-placement-parameters';

export function getPlacementDeclarations(
  labelCount: number,
  gridSize: number,
  maximumCellOccupancy: number,
  candidateIndices: readonly number[]
): string {
  return /* wgsl */ `
const LABEL_COUNT = ${labelCount}u;
const CANDIDATE_COUNT = ${candidateIndices.length}u;
const FOOTPRINT_EXACT = 0u;
const FOOTPRINT_ROUNDED = 1u;
const FOOTPRINT_UNENCODABLE = 2u;
const OBSTACLE_START = LABEL_COUNT * CANDIDATE_COUNT;
const GRID_SIZE = ${gridSize}u;
const MAXIMUM_CELL_OCCUPANCY = ${maximumCellOccupancy}u;
const POSITIONS = array<u32, CANDIDATE_COUNT>(${candidateIndices.map(index => `${index}u`).join(', ')});
const PENDING = 0x100u;
const PRECISION_LIMITED = 0x200u;
const REJECTED = 8u;
const EXCLUDED = 9u;
const INVALID = 10u;
const NOT_PLACED = 0xffffffffu;
const MAXIMUM_COORDINATE = ${getWGSLFloatLiteral(MAXIMUM_COORDINATE_MAGNITUDE)};
const MINIMUM_CELL_SIZE = ${getWGSLFloatLiteral(MINIMUM_CELL_SIZE)};
const MAXIMUM_REFINEMENT_STEP = ${getWGSLFloatLiteral(MAXIMUM_REFINEMENT_STEP)};

fn placementState(packed: u32) -> u32 { return packed & ~PRECISION_LIMITED; }
fn isPending(packed: u32) -> bool { return (packed & PENDING) != 0u; }
fn candidateBit(slot: u32) -> u32 { return 1u << slot; }
`;
}

export const PARAMETER_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
struct Lattice {
  origin: vec2f,
  cellSize: f32,
}

fn getLattice() -> Lattice {
  return Lattice(vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]), parameters[parametersOffset + 2u]);
}

fn getGap() -> f32 { return parameters[parametersOffset + 3u]; }
fn getRefinementStep() -> f32 { return parameters[parametersOffset + 4u]; }

fn isUsablePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && all(abs(point) <= vec2f(MAXIMUM_COORDINATE));
}

fn parametersAreUsable(lattice: Lattice) -> bool {
  return isUsablePoint(lattice.origin) &&
    isFiniteValue(lattice.cellSize) && lattice.cellSize >= MINIMUM_CELL_SIZE && lattice.cellSize <= MAXIMUM_COORDINATE &&
    isFiniteValue(getGap()) && getGap() >= 0.0 && getGap() <= lattice.cellSize &&
    isFiniteValue(getRefinementStep()) && getRefinementStep() >= 0.0 && getRefinementStep() <= MAXIMUM_REFINEMENT_STEP;
}
`;

export const LATTICE_WGSL = /* wgsl */ `
const COLUMNS = GRID_SIZE;
const ROWS = GRID_SIZE;
// Two overlapping boxes' indexed minima differ by at most one cell side plus float32
// rounding. Both boxes can move by up to a quarter of a cell during refinement. A
// two-cell halo covers that 1.5-cell bound plus rounding at the supported grid scale.
const CELL_HALO = 2u;

fn getCellCoordinate(value: f32, origin: f32, cellSize: f32) -> u32 {
  return u32(clamp(floor((value - origin) / cellSize), 0.0, f32(GRID_SIZE - 1u)));
}
fn getCellColumn(lattice: Lattice, coordinate: f32) -> u32 {
  return getCellCoordinate(coordinate, lattice.origin.x, lattice.cellSize);
}
fn getCellRow(lattice: Lattice, coordinate: f32) -> u32 {
  return getCellCoordinate(coordinate, lattice.origin.y, lattice.cellSize);
}
${POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL}

fn getCellBounds(lattice: Lattice, corner: vec2f) -> vec4u {
  let center = vec2u(getCellColumn(lattice, corner.x), getCellRow(lattice, corner.y));
  return vec4u(max(center, vec2u(CELL_HALO)) - vec2u(CELL_HALO),
    min(center + vec2u(CELL_HALO), vec2u(GRID_SIZE - 1u)));
}

fn boxesOverlap(first: vec4f, second: vec4f) -> bool {
  return all(first.xy < second.zw) && all(second.xy < first.zw);
}
`;

export function getReadBoxWGSL(binding: 'boxes' | 'obstacles' | 'proposals', name: string): string {
  return /* wgsl */ `
fn ${name}(row: u32) -> vec4f {
  let word = ${binding}Offset + row * 4u;
  return vec4f(${binding}[word], ${binding}[word + 1u], ${binding}[word + 2u], ${binding}[word + 3u]);
}
`;
}

export function getWriteBoxWGSL(
  binding: 'boxes' | 'boxOutput' | 'proposals',
  name: string
): string {
  return /* wgsl */ `
fn ${name}(row: u32, box: vec4f) {
  let word = ${binding}Offset + row * 4u;
  ${binding}[word] = box.x;
  ${binding}[word + 1u] = box.y;
  ${binding}[word + 2u] = box.z;
  ${binding}[word + 3u] = box.w;
}
`;
}

export const INDEX_WRITE_WGSL = /* wgsl */ `
fn storeIndexPosition(row: u32, indexable: bool, box: vec4f, lattice: Lattice) {
  var position = vec2f(-1.0);
  if (indexable) { position = getGridUnitPosition(lattice, box.x, box.y); }
  let word = gridPositionsOffset + row * 2u;
  gridPositions[word] = position.x;
  gridPositions[word + 1u] = position.y;
}
`;

export const ANCHOR_WGSL = /* wgsl */ `
fn getAnchor(row: u32) -> vec2f {
  let word = anchorsOffset + row * 2u;
  return vec2f(anchors[word], anchors[word + 1u]);
}
`;

// The shared integer rounding-error helper is exact for these finite additions. Keep an
// exact pass-through for normal values added to zero, including values below its error cutoff.
export const BOX_ARITHMETIC_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
fn isNormalOrZero(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  return magnitude == 0u || magnitude >= 0x00800000u;
}

fn spanFitsCell(minimum: f32, maximum: f32, cellSize: f32) -> bool {
  let span = maximum - minimum;
  if (span != cellSize) { return span < cellSize; }
  // At the limit the subtraction may have rounded down. If one endpoint accounts
  // for the entire rounded span, the other gives the error even below 2^-103.
  if (span == maximum) { return minimum >= 0.0; }
  if (span == -minimum) { return maximum <= 0.0; }
  return getAdditionRoundingError(maximum, -minimum, span) <= 0.0;
}

fn isUsableBox(box: vec4f, lattice: Lattice) -> bool {
  return isUsablePoint(box.xy) && isUsablePoint(box.zw) &&
    isNormalOrZero(box.x) && isNormalOrZero(box.y) &&
    isNormalOrZero(box.z) && isNormalOrZero(box.w) &&
    all(box.xy < box.zw) && spanFitsCell(box.x, box.z, lattice.cellSize) &&
    spanFitsCell(box.y, box.w, lattice.cellSize);
}

fn canTrackSum(first: f32, second: f32) -> bool {
  let firstMagnitude = bitcast<u32>(first) & 0x7fffffffu;
  let secondMagnitude = bitcast<u32>(second) & 0x7fffffffu;
  if (min(firstMagnitude, secondMagnitude) == 0u) {
    return isNormalOrZero(first) && isNormalOrZero(second);
  }
  // The rounding error may be subnormal below the shared helper's 2^-103 operand cutoff.
  return min(firstMagnitude, secondMagnitude) >= 0x0c000000u;
}

struct FootprintEdge {
  value: f32,
  accuracy: u32,
}

fn outwardSum(first: f32, second: f32, upper: bool) -> FootprintEdge {
  let sum = first + second;
  let error = getAdditionRoundingError(first, second, sum);
  let inwardError = select(-error, error, upper);
  if (inwardError > 0.0) {
    // Tracked, inexact sums are nonzero normal values. Advance one ulp outwards.
    let bits = bitcast<u32>(sum);
    let increment = upper == ((bits & 0x80000000u) == 0u);
    return FootprintEdge(bitcast<f32>(select(bits - 1u, bits + 1u, increment)), FOOTPRINT_ROUNDED);
  }
  return FootprintEdge(sum, select(FOOTPRINT_EXACT, FOOTPRINT_ROUNDED, error != 0.0));
}
`;

export function getPlacementDirectionsWGSL(verticalSign: number): string {
  return /* wgsl */ `
const VERTICAL_SIGN = ${verticalSign}.0;
const DIRECTIONS = array<vec2f, 8>(
  vec2f(1.0, VERTICAL_SIGN), vec2f(1.0, -VERTICAL_SIGN),
  vec2f(-1.0, VERTICAL_SIGN), vec2f(-1.0, -VERTICAL_SIGN),
  vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, VERTICAL_SIGN), vec2f(0.0, -VERTICAL_SIGN)
);
`;
}

export const CANDIDATE_BOX_WGSL = /* wgsl */ `
struct AxisFootprint {
  minimum: f32,
  maximum: f32,
  accuracy: u32,
}

fn getAxisFootprint(anchor: f32, size: f32, direction: f32, gap: f32) -> AxisFootprint {
  if (!isNormalOrZero(size) || (direction != 0.0 && !isNormalOrZero(gap))) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  // The factor is exactly 0, 0.5 or 1. Guard a half-size that could flush on a device.
  if (direction == 0.0 && (bitcast<u32>(size) & 0x7fffffffu) < 0x01000000u) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  let displacement = direction * gap;
  if (!canTrackSum(anchor, displacement)) { return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE); }
  let lowerAnchor = outwardSum(anchor, displacement, false);
  let upperAnchor = outwardSum(anchor, displacement, true);
  let lowerOffset = -(1.0 - direction) * 0.5 * size;
  let upperOffset = (1.0 + direction) * 0.5 * size;
  if (!canTrackSum(lowerAnchor.value, lowerOffset) || !canTrackSum(upperAnchor.value, upperOffset)) {
    return AxisFootprint(0.0, 0.0, FOOTPRINT_UNENCODABLE);
  }
  let minimum = outwardSum(lowerAnchor.value, lowerOffset, false);
  let maximum = outwardSum(upperAnchor.value, upperOffset, true);
  let accuracy = max(max(lowerAnchor.accuracy, upperAnchor.accuracy), max(minimum.accuracy, maximum.accuracy));
  return AxisFootprint(minimum.value, maximum.value, accuracy);
}

struct CandidateFootprint {
  box: vec4f,
  accuracy: u32,
}

fn getCandidateBox(anchor: vec2f, size: vec2f, slot: u32) -> CandidateFootprint {
  let direction = DIRECTIONS[POSITIONS[slot]];
  let gap = getGap();
  let horizontal = getAxisFootprint(anchor.x, size.x, direction.x, gap);
  let vertical = getAxisFootprint(anchor.y, size.y, direction.y, gap);
  return CandidateFootprint(
    vec4f(horizontal.minimum, vertical.minimum, horizontal.maximum, vertical.maximum),
    max(horizontal.accuracy, vertical.accuracy)
  );
}
`;

export const PRIORITY_WGSL = /* wgsl */ `
fn getPriorityKey(row: u32) -> u32 {
  let bits = priorities[prioritiesOffset + row];
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn outranks(first: u32, second: u32) -> bool {
  let firstPriority = getPriorityKey(first);
  let secondPriority = getPriorityKey(second);
  return firstPriority > secondPriority || (firstPriority == secondPriority && first < second);
}
`;

const GRID_WALK_WGSL = /* wgsl */ `
fn getCellSpan(column: u32, gridRow: u32) -> vec2u {
  let cell = cellOffsetsOffset + gridRow * GRID_SIZE + column;
  let start = cellOffsets[cell];
  // The grid occupancy check disarms all walks before this limit can drop a candidate.
  return vec2u(start, min(cellOffsets[cell + 1u], start + MAXIMUM_CELL_OCCUPANCY));
}
`;

export const RESOLVE_WGSL = /* wgsl */ `
${GRID_WALK_WGSL}

fn waitsForHigherPriority(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) { continue; }
        let otherRow = other / CANDIDATE_COUNT;
        let otherState = states[statesOffset + otherRow];
        let otherSlot = other % CANDIDATE_COUNT;
        if (isPending(otherState) && (otherState & candidateBit(otherSlot)) != 0u &&
            outranks(otherRow, row) && boxesOverlap(box, loadBox(other))) { return true; }
      }
    }
  }
  return false;
}

fn choosePosition(row: u32, packed: u32, lattice: Lattice) -> u32 {
  let live = packed & 0xffu;
  let slot = firstTrailingBit(live);
  if (waitsForHigherPriority(row, loadBox(row * CANDIDATE_COUNT + slot), lattice)) {
    return packed;
  }
  return slot | (packed & PRECISION_LIMITED);
}
`;

export function getRetireCandidatesWGSL(retireWinners: boolean): string {
  return /* wgsl */ `
${GRID_WALK_WGSL}

fn isBlocked(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        ${
          retireWinners
            ? `if (other >= OBSTACLE_START) { continue; }
        let otherRow = other / CANDIDATE_COUNT;
        if (placementState(decisions[decisionsOffset + otherRow]) != other % CANDIDATE_COUNT ||
            !outranks(otherRow, row)) { continue; }`
            : 'if (other < OBSTACLE_START) { continue; }'
        }
        if (boxesOverlap(box, loadBox(other))) { return true; }
      }
    }
  }
  return false;
}

fn retireCandidates(row: u32, packed: u32, lattice: Lattice) -> u32 {
  var live = packed & 0xffu;
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    let bit = candidateBit(slot);
    if ((live & bit) != 0u && isBlocked(row, loadBox(row * CANDIDATE_COUNT + slot), lattice)) {
      live &= ~bit;
    }
  }
  return select(REJECTED, PENDING | live, live != 0u) | (packed & PRECISION_LIMITED);
}
`;
}

export const PROPOSE_REFINEMENT_WGSL = /* wgsl */ `
${GRID_WALK_WGSL}

fn isPlacedOrObstacle(boxIndex: u32, row: u32) -> bool {
  if (boxIndex >= OBSTACLE_START) { return true; }
  let otherRow = boxIndex / CANDIDATE_COUNT;
  let otherSlot = boxIndex % CANDIDATE_COUNT;
  return row != otherRow && placementState(states[statesOffset + otherRow]) == otherSlot;
}

fn getRepulsion(box: vec4f, other: vec4f, radius: f32) -> vec4f {
  let projection = min(box.zw, other.zw) - max(box.xy, other.xy);
  let positiveGaps = box.xy - other.zw;
  let negativeGaps = other.xy - box.zw;
  let facing = projection.yx > vec2f(0.0);
  let gaps = vec4f(positiveGaps, negativeGaps);
  let weights = vec4f(1.0) - clamp(gaps / radius, vec4f(0.0), vec4f(1.0));
  let facingWeights = select(vec4f(0.0), weights, vec4<bool>(facing, facing));
  return select(vec4f(0.0), facingWeights, gaps >= vec4f(0.0));
}

fn preservesAxisGap(minimum: f32, maximum: f32, anchor: f32, direction: f32, gap: f32) -> bool {
  if (direction == 0.0) { return true; }
  // Round the clearance threshold away from the anchor so comparisons enforce the full gap.
  let positive = direction > 0.0;
  let threshold = outwardSum(anchor, direction * gap, positive);
  if (positive) { return minimum >= threshold.value; }
  return maximum <= threshold.value;
}

fn proposeBox(row: u32, box: vec4f, anchor: vec2f, slot: u32, lattice: Lattice) -> vec4f {
  let bounds = getCellBounds(lattice, box.xy);
  let radius = lattice.cellSize * MAXIMUM_REFINEMENT_STEP;
  // Each side uses the strongest nearby pressure, independent of the index's scatter order.
  var pressure = vec4f(0.0);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (isPlacedOrObstacle(other, row)) {
          pressure = max(pressure, getRepulsion(box, loadBox(other), radius));
        }
      }
    }
  }
  let center = box.xy + (box.zw - box.xy) * 0.5;
  let spring = clamp((anchor - center) / lattice.cellSize, vec2f(-1.0), vec2f(1.0));
  let force = clamp(spring + pressure.xy - pressure.zw, vec2f(-1.0), vec2f(1.0));
  let shift = force * (lattice.cellSize * getRefinementStep());
  let proposal = box + vec4f(shift, shift);
  // A rounded edge can change the box size, including when the other edge rounds the
  // opposite way at a large origin. Accept only rigid translations of the stored box.
  if (!canTrackSum(box.x, shift.x) || !canTrackSum(box.z, shift.x) ||
      !canTrackSum(box.y, shift.y) || !canTrackSum(box.w, shift.y) ||
      getAdditionRoundingError(box.x, shift.x, proposal.x) != 0.0 ||
      getAdditionRoundingError(box.z, shift.x, proposal.z) != 0.0 ||
      getAdditionRoundingError(box.y, shift.y, proposal.y) != 0.0 ||
      getAdditionRoundingError(box.w, shift.y, proposal.w) != 0.0) { return box; }
  let direction = DIRECTIONS[POSITIONS[slot]];
  let gap = getGap();
  if (!isUsableBox(proposal, lattice) ||
      !preservesAxisGap(proposal.x, proposal.z, anchor.x, direction.x, gap) ||
      !preservesAxisGap(proposal.y, proposal.w, anchor.y, direction.y, gap) ||
      any(abs(proposal - box) > vec4f(radius))) {
    return box;
  }
  return proposal;
}
`;

export const ACCEPT_REFINEMENT_WGSL = /* wgsl */ `
${GRID_WALK_WGSL}

fn canMove(row: u32, original: vec4f, proposal: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, original.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let span = getCellSpan(column, gridRow);
      for (var cursor = span.x; cursor < span.y; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) {
          if (boxesOverlap(proposal, loadBox(other))) { return false; }
          continue;
        }
        let otherRow = other / CANDIDATE_COUNT;
        if (otherRow == row) { continue; }
        let otherState = placementState(states[statesOffset + otherRow]);
        if (otherState == other % CANDIDATE_COUNT) {
          // A neighbor might keep its old box. If two proposed moves conflict, only
          // the greater priority can move, even if it subsequently keeps its old box.
          if (boxesOverlap(proposal, loadBox(other)) ||
              (outranks(otherRow, row) && boxesOverlap(proposal, loadProposal(otherRow)))) {
            return false;
          }
        }
        if (otherState == REJECTED && outranks(row, otherRow)) {
          let otherBox = loadBox(other);
          if (boxesOverlap(original, otherBox) && !boxesOverlap(proposal, otherBox)) { return false; }
        }
      }
    }
  }
  return true;
}
`;
