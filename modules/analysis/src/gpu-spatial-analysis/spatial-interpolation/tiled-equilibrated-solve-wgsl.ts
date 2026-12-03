// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPredictionSystemConstantsWGSL,
  PREDICTION_SYSTEM_EQUILIBRATION_WGSL
} from './equilibrated-solve-wgsl';

/** Matches the conditional simulation family's uniform-offset cooperative dispatch. @internal */
export const INTERPOLATION_SOLVE_WORKGROUP_SIZE = 256;

/** Workgroup storage for the matrix, mutable RHS, scale, size and success flag. @internal */
export function getTiledEquilibratedSolveStorageBytes(capacity: number): number {
  // WebGPU rounds each declared workgroup variable up to 16 bytes separately.
  const matrixBytes = Math.ceil((capacity * capacity) / 4) * 16;
  const vectorBytes = Math.ceil(capacity / 4) * 16;
  return matrixBytes + 2 * vectorBytes + 2 * 16;
}

/**
 * Workgroup-storage counterpart to the private prediction LU. It keeps the private route's four
 * sequential symmetric Ruiz passes, partial pivoting and relative pivot tests. Each lane updates
 * its own tile of trailing rows. Row permutations and the forward solve are applied directly to
 * the single RHS as elimination proceeds, and the unscale follows the full backward solve.
 * The shared dense LU accepts function-space arrays. This variant uses workgroup storage and
 * an in-place RHS, so changes to pivot handling must be reviewed for both variants.
 * @internal
 */
export function getTiledEquilibratedSolveWGSL(capacity: number): string {
  return /* wgsl */ `
${getPredictionSystemConstantsWGSL(capacity)}
var<workgroup> matrix: array<f32, ${capacity * capacity}>;
var<workgroup> right: array<f32, ${capacity}>;
var<workgroup> systemScale: array<f32, ${capacity}>;
var<workgroup> systemSize: u32;
var<workgroup> solveSucceeded: u32;
// Only lane zero reads and writes this diagnostic.
var<private> pivotRatio: f32;

fn equilibratePredictionSystem(size: u32) -> bool {
${PREDICTION_SYSTEM_EQUILIBRATION_WGSL}
  return true;
}

fn solveTiledSystem(size: u32, lane: u32) -> bool {
  if (lane == 0u) {
    pivotRatio = 0.0;
    solveSucceeded = select(0u, 1u, equilibratePredictionSystem(size));
  }
  if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
  // This barrier keeps the next leader write from overlapping the uniform load on other lanes.
  workgroupBarrier();
  for (var row = lane; row < size; row += ${INTERPOLATION_SOLVE_WORKGROUP_SIZE}u) {
    let rowScale = systemScale[row];
    right[row] *= rowScale;
    for (var column = 0u; column < size; column++) {
      matrix[row * SYSTEM_CAPACITY + column] *= rowScale * systemScale[column];
    }
  }
  workgroupBarrier();
  var largestEntry = 0.0;
  var smallestPivot = 3.4028234663852886e38;
  var largestPivot = 0.0;
  if (lane == 0u) {
    var finiteEntries = true;
    for (var row = 0u; row < size; row++) {
      for (var column = 0u; column < size; column++) {
        let entry = matrix[row * SYSTEM_CAPACITY + column];
        finiteEntries = finiteEntries && isFiniteValue(entry);
        largestEntry = max(largestEntry, abs(entry));
      }
    }
    solveSucceeded = select(0u, 1u, finiteEntries);
  }
  if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
  workgroupBarrier();
  for (var column = 0u; column < size; column++) {
    let pivotBase = column * SYSTEM_CAPACITY;
    if (lane == 0u) {
      var pivotRow = column;
      for (var row = column + 1u; row < size; row++) {
        if (abs(matrix[row * SYSTEM_CAPACITY + column]) > abs(matrix[pivotRow * SYSTEM_CAPACITY + column])) {
          pivotRow = row;
        }
      }
      let pivotMagnitude = abs(matrix[pivotRow * SYSTEM_CAPACITY + column]);
      let usablePivot = isFiniteValue(pivotMagnitude) && pivotMagnitude > SYSTEM_PIVOT_TOLERANCE * largestEntry && pivotMagnitude > 0.0;
      solveSucceeded = select(0u, 1u, usablePivot);
      if (usablePivot) {
        smallestPivot = min(smallestPivot, pivotMagnitude);
        largestPivot = max(largestPivot, pivotMagnitude);
        if (pivotRow != column) {
          let swapBase = pivotRow * SYSTEM_CAPACITY;
          for (var entry = column; entry < size; entry++) {
            let held = matrix[pivotBase + entry];
            matrix[pivotBase + entry] = matrix[swapBase + entry];
            matrix[swapBase + entry] = held;
          }
          let held = right[column];
          right[column] = right[pivotRow];
          right[pivotRow] = held;
        }
      }
    }
    // Broadcast success after the pivot-row and RHS swap have been published.
    if (workgroupUniformLoad(&solveSucceeded) == 0u) { return false; }
    let pivot = matrix[pivotBase + column];
    let pivotRight = right[column];
    for (var row = column + 1u + lane; row < size; row += ${INTERPOLATION_SOLVE_WORKGROUP_SIZE}u) {
      let rowBase = row * SYSTEM_CAPACITY;
      let multiplier = matrix[rowBase + column] / pivot;
      right[row] -= multiplier * pivotRight;
      for (var entry = column + 1u; entry < size; entry++) {
        matrix[rowBase + entry] -= multiplier * matrix[pivotBase + entry];
      }
    }
    // The next pivot's scan reads every updated trailing row.
    workgroupBarrier();
  }
  if (lane == 0u) {
    pivotRatio = smallestPivot / largestPivot;
    solveSucceeded = select(0u, 1u, pivotRatio >= SYSTEM_PIVOT_RATIO_TOLERANCE);
    if (solveSucceeded != 0u) {
      for (var remaining = size; remaining > 0u; remaining--) {
        let row = remaining - 1u;
        let rowBase = row * SYSTEM_CAPACITY;
        var value = right[row];
        for (var column = row + 1u; column < size; column++) {
          value -= matrix[rowBase + column] * right[column];
        }
        right[row] = value / matrix[rowBase + row];
      }
      for (var row = 0u; row < size; row++) {
        right[row] *= systemScale[row];
        if (!isFiniteValue(right[row])) { solveSucceeded = 0u; }
      }
    }
  }
  return workgroupUniformLoad(&solveSucceeded) != 0u;
}
`;
}
