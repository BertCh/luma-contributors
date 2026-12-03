// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  SPARSE_FACILITY_MAXIMUM_CUTOFF,
  SPARSE_FACILITY_MINIMUM_CUTOFF,
  SPARSE_FACILITY_MINIMUM_GRID_SPAN
} from './sparse-facility-location-parameters';
import {FACILITY_EXACT_SUM_WGSL} from './sparse-facility-exact-sum';

export const FACILITY_DISTANCE_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
fn getFacilityDistance(first: vec2f, second: vec2f) -> f32 {
  let difference = abs(first - second);
  if (min(difference.x, difference.y) == 0.0) {
    return max(difference.x, difference.y);
  }
  return convertPlanarDistanceValue(getPlanarDistanceVectorLength(getPlanarDistanceVector(first, second)));
}
`;

export const FACILITY_CUTOFF_WGSL = /* wgsl */ `
${FACILITY_EXACT_SUM_WGSL}
fn squareFacilityDifference(first: f32, second: f32) -> FacilitySum {
  var zero: FacilitySum;
  if (bitcast<u32>(first) == bitcast<u32>(second)) { return zero; }
  let squares = addFacilitySum(encodeFacilityProduct(first, first), encodeFacilityProduct(second, second));
  let cross = encodeFacilityProduct(first, second);
  let twiceCross = addFacilitySum(cross, cross);
  if (((bitcast<u32>(first) ^ bitcast<u32>(second)) & 0x80000000u) == 0u) {
    return subtractFacilitySum(squares, twiceCross);
  }
  return addFacilitySum(squares, twiceCross);
}
fn isWithinFacilityCutoff(first: vec2f, second: vec2f, cutoff: f32) -> bool {
  let difference = abs(first - second);
  if (max(difference.x, difference.y) > cutoff) { return false; }

  // The largest relevant square is at most 2^78. Scale small radii up so flushing
  // subnormal squares cannot erase a term large enough to affect the comparison.
  let scale = select(1.0, 4294967296.0, cutoff < 1.0);
  let scaled = difference * scale;
  let radius = cutoff * scale;
  let squared = bitcast<u32>(scaled.x * scaled.x + scaled.y * scaled.y);
  let limit = bitcast<u32>(radius * radius);
  // Near equality, compare in integer arithmetic. This includes the bits rounded
  // away by coordinate subtraction as well as by squaring and addition.
  if (squared + 8u < limit) { return true; }
  if (squared > limit + 8u) { return false; }
  let squaredX = squareFacilityDifference(first.x, second.x);
  let squaredY = squareFacilityDifference(first.y, second.y);
  let exactSquared = addFacilitySum(squaredX, squaredY);
  return compareFacilitySum(exactSquared, encodeFacilityProduct(cutoff, cutoff)) <= 0;
}
fn canReachFacilityBounds(candidate: vec2f, minimum: vec2f, maximum: vec2f, cutoff: f32) -> bool {
  if (all(candidate >= minimum) && all(candidate <= maximum)) { return true; }
  return isWithinFacilityCutoff(candidate, clamp(candidate, minimum, maximum), cutoff);
}
`;

export function getFacilityLatticeWGSL(gridSize: readonly [number, number]): string {
  return /* wgsl */ `
const COLUMNS: u32 = ${gridSize[0]}u;
const ROWS: u32 = ${gridSize[1]}u;
${IS_FINITE_VALUE_WGSL}
struct Lattice {
  minimum: vec2f,
  maximum: vec2f,
  cellSize: vec2f,
  cutoff: f32,
  boundsValid: bool,
  valid: bool
}
fn isFinitePoint(position: vec2f) -> bool {
  return isFiniteValue(position.x) && isFiniteValue(position.y);
}
fn flushFacilityGridBounds(bounds: vec2f) -> vec2f {
  let magnitudes = bitcast<vec2u>(bounds) & vec2u(0x7fffffffu);
  return select(vec2f(0.0), bounds, magnitudes >= vec2u(0x00800000u));
}
fn readLattice() -> Lattice {
  let minimum = vec2f(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let maximum = vec2f(parameters[parametersOffset + 2u], parameters[parametersOffset + 3u]);
  let span = maximum - minimum;
  let portableSpan = flushFacilityGridBounds(maximum) - flushFacilityGridBounds(minimum);
  let minimumSpan = vec2f(${getWGSLFloatLiteral(SPARSE_FACILITY_MINIMUM_GRID_SPAN)});
  let cutoff = parameters[parametersOffset + 4u];
  let boundsValid = isFinitePoint(minimum) && isFinitePoint(maximum) &&
    isFinitePoint(span) && all(span >= minimumSpan) &&
    isFinitePoint(portableSpan) && all(portableSpan >= minimumSpan);
  let valid = boundsValid && isFiniteValue(cutoff) && cutoff >= ${getWGSLFloatLiteral(SPARSE_FACILITY_MINIMUM_CUTOFF)} &&
    cutoff <= ${getWGSLFloatLiteral(SPARSE_FACILITY_MAXIMUM_CUTOFF)};
  var cellSize = vec2f(1.0);
  if (valid) {
    cellSize = max(span / vec2f(f32(COLUMNS), f32(ROWS)), vec2f(2.0 * cutoff));
  }
  return Lattice(minimum, maximum, cellSize, cutoff, boundsValid, valid);
}
fn getFacilityCell(value: f32, lower: f32, upper: f32, width: f32, count: u32) -> u32 {
  let relative = clamp(value, lower, upper) - lower;
  var coordinate = 0.0;
  // Keep the divisor in the normal range covered by WGSL's f32 division error bound.
  if (width > ${getWGSLFloatLiteral(2 ** 120)}) {
    if (relative < width) { return 0u; }
    // Both operands are large normal values here. Shift their exponents by the same amount.
    let exponentShift = 16u << 23u;
    let scaledRelative = bitcast<f32>(bitcast<u32>(relative) - exponentShift);
    let scaledWidth = bitcast<f32>(bitcast<u32>(width) - exponentShift);
    coordinate = scaledRelative / scaledWidth;
  } else {
    coordinate = relative / width;
  }
  return u32(clamp(floor(coordinate), 0.0, f32(count - 1u)));
}
fn getCellColumn(lattice: Lattice, value: f32) -> u32 {
  return getFacilityCell(value, lattice.minimum.x, lattice.maximum.x, lattice.cellSize.x, COLUMNS);
}
fn getCellRow(lattice: Lattice, value: f32) -> u32 {
  return getFacilityCell(value, lattice.minimum.y, lattice.maximum.y, lattice.cellSize.y, ROWS);
}
${POINT_NEIGHBOR_GRID_UNIT_POSITION_WGSL}
`;
}

/**
 * 64 lanes visit each grid range in strides. Each axis has at most 2^20 cells and cells are at
 * least twice the cutoff. An accepted displacement is at most about half a cell. Float32
 * subtraction/division in cell coordinates adds less than half a cell of error at either
 * endpoint. Taking floors can therefore put a valid match at most two cells away. Both the
 * index and the candidate walk use the same cell definition and clamp to the same bounds.
 */
export function getFacilityGridWalkWGSL(action: string): string {
  return /* wgsl */ `
  let lattice = readLattice();
  if (workgroupIndex < FACILITY_COUNT && lattice.valid) {
    let candidate = vec2f(candidates[candidatesOffset + 2u * workgroupIndex],
      candidates[candidatesOffset + 2u * workgroupIndex + 1u]);
    if (isFinitePoint(candidate) &&
        canReachFacilityBounds(candidate, lattice.minimum, lattice.maximum, lattice.cutoff)) {
      let column = getCellColumn(lattice, candidate.x);
      let row = getCellRow(lattice, candidate.y);
      let firstColumn = max(column, 2u) - 2u;
      let lastColumn = min(column + 2u, COLUMNS - 1u);
      let firstRow = max(row, 2u) - 2u;
      let lastRow = min(row + 2u, ROWS - 1u);
      for (var rowOffset = 0u; rowOffset < 5u; rowOffset++) {
        let cellRow = firstRow + rowOffset;
        if (cellRow > lastRow) { break; }
        for (var columnOffset = 0u; columnOffset < 5u; columnOffset++) {
          let cellColumn = firstColumn + columnOffset;
          if (cellColumn > lastColumn) { break; }
          let cell = cellRow * COLUMNS + cellColumn;
          let begin = cellOffsets[cellOffsetsOffset + cell];
          let end = cellOffsets[cellOffsetsOffset + cell + 1u];
          // A cell's population is bounded by the input demand row limit. Lanes cooperate on
          // dense cells without insertion-sorting or repeatedly shifting any result.
          for (var item = begin + localInvocationIndex; item < end; item += WORKGROUP_SIZE) {
            let demandRow = indexedRows[indexedRowsOffset + item];
            let demand = vec2f(demands[demandsOffset + 2u * demandRow],
              demands[demandsOffset + 2u * demandRow + 1u]);
            if (isWithinFacilityCutoff(candidate, demand, lattice.cutoff)) {
              ${action}
            }
          }
        }
      }
    }
  }
`;
}
