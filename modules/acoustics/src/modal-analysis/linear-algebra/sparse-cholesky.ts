// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeApproximateMinimumDegree, computeReverseCuthillMcKee} from './sparse-ordering';
import type {CompressedSparseRowMatrix} from './sparse-matrix';

/** Column-compressed lower factor of P A Pᵀ. permutation[newIndex] is the original degree. */
export interface SparseCholeskyFactor {
  readonly size: number;
  readonly permutation: Int32Array;
  readonly columnOffsets: Int32Array;
  readonly rowIndices: Int32Array;
  readonly values: Float64Array;
  readonly nonzeroCount: number;
  /** @internal Scratch used by each solve. */
  readonly workspace: Float64Array;
}

/** Fill-reducing ordering, or a permutation mapping new indices to original degrees. */
export interface SparseCholeskyOptions {
  ordering?: 'approximate-minimum-degree' | 'reverse-cuthill-mckee' | 'natural' | Int32Array;
}

function createPermutation(
  matrix: CompressedSparseRowMatrix,
  ordering: NonNullable<SparseCholeskyOptions['ordering']>
): Int32Array {
  const {rowCount, rowOffsets, columnIndices, values} = matrix;
  if (ordering instanceof Int32Array) {
    const seen = new Uint8Array(rowCount);
    if (ordering.length !== rowCount) {
      throw new RangeError('Sparse Cholesky permutation length must match the matrix.');
    }
    for (const index of ordering) {
      if (index < 0 || index >= rowCount || seen[index]) {
        throw new RangeError('Sparse Cholesky permutation must contain each degree once.');
      }
      seen[index] = 1;
    }
    return ordering.slice();
  }
  if (ordering === 'natural') {
    return Int32Array.from({length: rowCount}, (_, index) => index);
  }
  const graph: number[][] = Array.from({length: rowCount}, () => []);
  for (let row = 0; row < rowCount; row++) {
    for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
      const column = columnIndices[entry];
      if (column >= row) {
        break;
      }
      if (values[entry] !== 0) {
        graph[row].push(column);
        graph[column].push(row);
      }
    }
  }
  return ordering === 'reverse-cuthill-mckee'
    ? computeReverseCuthillMcKee(graph)
    : computeApproximateMinimumDegree(graph);
}

// The lower input triangle becomes a row-compressed lower triangle of P A Pᵀ.
// The order of entries within those rows is immaterial to the elimination-tree traversal.
function permuteLowerTriangle(
  matrix: CompressedSparseRowMatrix,
  permutation: Int32Array
): CompressedSparseRowMatrix {
  const {rowCount, rowOffsets, columnIndices, values} = matrix;
  const inverse = new Int32Array(rowCount);
  for (let index = 0; index < rowCount; index++) {
    inverse[permutation[index]] = index;
  }
  const offsets = new Int32Array(rowCount + 1);
  for (let row = 0; row < rowCount; row++) {
    for (
      let entry = rowOffsets[row];
      entry < rowOffsets[row + 1] && columnIndices[entry] <= row;
      entry++
    ) {
      if (values[entry] !== 0) {
        offsets[Math.max(inverse[row], inverse[columnIndices[entry]]) + 1]++;
      }
    }
  }
  for (let row = 0; row < rowCount; row++) {
    offsets[row + 1] += offsets[row];
  }
  const columns = new Int32Array(offsets[rowCount]);
  const permutedValues = new Float64Array(columns.length);
  const cursor = offsets.slice();
  for (let row = 0; row < rowCount; row++) {
    for (
      let entry = rowOffsets[row];
      entry < rowOffsets[row + 1] && columnIndices[entry] <= row;
      entry++
    ) {
      if (values[entry] !== 0) {
        const first = inverse[row];
        const second = inverse[columnIndices[entry]];
        const destination = cursor[Math.max(first, second)]++;
        columns[destination] = Math.min(first, second);
        permutedValues[destination] = values[entry];
      }
    }
  }
  return {
    rowCount,
    columnCount: rowCount,
    rowOffsets: offsets,
    columnIndices: columns,
    values: permutedValues
  };
}

function computeEliminationTree(matrix: CompressedSparseRowMatrix): Int32Array {
  const {rowCount, rowOffsets, columnIndices} = matrix;
  const parents = new Int32Array(rowCount).fill(-1);
  const ancestors = new Int32Array(rowCount).fill(-1);
  for (let row = 0; row < rowCount; row++) {
    for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
      let column = columnIndices[entry];
      while (column >= 0 && column < row) {
        const next = ancestors[column];
        ancestors[column] = row;
        if (next === -1) {
          parents[column] = row;
        }
        column = next;
      }
    }
  }
  return parents;
}

// Topologically ordered reach of this row in previous factor columns.
function computeRowReach(
  matrix: CompressedSparseRowMatrix,
  row: number,
  parents: Int32Array,
  marks: Int32Array,
  reach: Int32Array
): number {
  let top = matrix.rowCount;
  marks[row] = row;
  for (let entry = matrix.rowOffsets[row]; entry < matrix.rowOffsets[row + 1]; entry++) {
    let column = matrix.columnIndices[entry];
    let length = 0;
    while (marks[column] !== row) {
      reach[length++] = column;
      marks[column] = row;
      column = parents[column];
    }
    while (length > 0) {
      reach[--top] = reach[--length];
    }
  }
  return top;
}

/** Factors the lower triangle of an SPD CSR matrix. Uses approximate minimum degree by default.
 * Errors report the original degree and the zero-based permuted pivot. */
export function computeSparseCholeskyFactorization(
  matrix: CompressedSparseRowMatrix,
  options: SparseCholeskyOptions = {}
): SparseCholeskyFactor {
  const size = matrix.rowCount;
  if (size !== matrix.columnCount) {
    throw new RangeError('Sparse Cholesky requires a square matrix.');
  }
  const permutation = createPermutation(matrix, options.ordering ?? 'approximate-minimum-degree');
  const lower = permuteLowerTriangle(matrix, permutation);
  const parents = computeEliminationTree(lower);
  const marks = new Int32Array(size).fill(-1);
  const reach = new Int32Array(size);
  const columnOffsets = new Int32Array(size + 1).fill(1, 1);
  for (let row = 0; row < size; row++) {
    const top = computeRowReach(lower, row, parents, marks, reach);
    for (let index = top; index < size; index++) {
      columnOffsets[reach[index] + 1]++;
    }
  }
  for (let column = 0; column < size; column++) {
    const offset = columnOffsets[column + 1] + columnOffsets[column];
    if (offset > 0x7fffffff) {
      throw new RangeError('Sparse factor exceeds signed 32-bit index capacity.');
    }
    columnOffsets[column + 1] = offset;
  }
  const nonzeroCount = columnOffsets[size];
  const rowIndices = new Int32Array(nonzeroCount);
  const values = new Float64Array(nonzeroCount);
  const cursor = columnOffsets.slice();
  const workspace = new Float64Array(size);
  marks.fill(-1);
  for (let row = 0; row < size; row++) {
    const top = computeRowReach(lower, row, parents, marks, reach);
    for (let entry = lower.rowOffsets[row]; entry < lower.rowOffsets[row + 1]; entry++) {
      workspace[lower.columnIndices[entry]] = lower.values[entry];
    }
    let pivot = workspace[row];
    workspace[row] = 0;
    for (let index = top; index < size; index++) {
      const column = reach[index];
      const start = columnOffsets[column];
      const end = cursor[column];
      const coefficient = workspace[column] / values[start];
      workspace[column] = 0;
      for (let entry = start + 1; entry < end; entry++) {
        workspace[rowIndices[entry]] -= values[entry] * coefficient;
      }
      pivot -= coefficient * coefficient;
      rowIndices[end] = row;
      values[end] = coefficient;
      cursor[column]++;
    }
    if (!(pivot > 0) || !Number.isFinite(pivot)) {
      throw new Error(
        `Sparse Cholesky failed at pivot ${row} (degree ${permutation[row]}): ${pivot}`
      );
    }
    rowIndices[cursor[row]] = row;
    values[cursor[row]++] = Math.sqrt(pivot);
  }
  return {size, permutation, columnOffsets, rowIndices, values, nonzeroCount, workspace};
}

/** Solves A x = b in the original degree order, without allocation. Input and result may alias.
 * Each solve uses the factor's mutable workspace. */
export function solveSparseCholeskySystem(
  factor: SparseCholeskyFactor,
  rightHandSide: Float64Array,
  result: Float64Array
): void {
  const {size, permutation, columnOffsets, rowIndices, values, workspace} = factor;
  if (rightHandSide.length !== size || result.length !== size) {
    throw new RangeError('Sparse Cholesky vector lengths must equal the matrix size.');
  }
  for (let index = 0; index < size; index++) {
    workspace[index] = rightHandSide[permutation[index]];
  }
  for (let column = 0; column < size; column++) {
    const start = columnOffsets[column];
    const coefficient = workspace[column] / values[start];
    workspace[column] = coefficient;
    for (let entry = start + 1; entry < columnOffsets[column + 1]; entry++) {
      workspace[rowIndices[entry]] -= values[entry] * coefficient;
    }
  }
  for (let column = size - 1; column >= 0; column--) {
    const start = columnOffsets[column];
    let coefficient = workspace[column];
    for (let entry = start + 1; entry < columnOffsets[column + 1]; entry++) {
      coefficient -= values[entry] * workspace[rowIndices[entry]];
    }
    workspace[column] = coefficient / values[start];
    result[permutation[column]] = workspace[column];
  }
}
