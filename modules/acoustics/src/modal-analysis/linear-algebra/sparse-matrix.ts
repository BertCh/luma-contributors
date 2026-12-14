// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Zero-based CSR matrix with sorted, unique column indices within each row. Values retain the operator's units. */
export interface CompressedSparseRowMatrix {
  rowCount: number;
  columnCount: number;
  rowOffsets: Int32Array;
  columnIndices: Int32Array;
  values: Float64Array;
}

const MAXIMUM_INDEX = 0x7fffffff;

/** Assembles a CSR operator from zero-based triplets, summing repeated entries. */
export class SparseMatrixBuilder {
  private rows = new Int32Array(1024);
  private columns = new Int32Array(1024);
  private values = new Float64Array(1024);
  private count = 0;

  /** Creates a builder with dimensions that fit signed 32-bit indices. */
  constructor(
    private readonly rowCount: number,
    private readonly columnCount: number
  ) {
    if (
      !Number.isInteger(rowCount) ||
      !Number.isInteger(columnCount) ||
      rowCount < 0 ||
      columnCount < 0 ||
      rowCount >= MAXIMUM_INDEX ||
      columnCount >= MAXIMUM_INDEX
    ) {
      throw new RangeError('Sparse matrix dimensions must fit nonnegative signed 32-bit indices.');
    }
  }

  /** Adds one contribution in the matrix's units, allowing repeated row/column pairs. */
  add(row: number, column: number, value: number): void {
    if (
      !Number.isInteger(row) ||
      !Number.isInteger(column) ||
      row < 0 ||
      row >= this.rowCount ||
      column < 0 ||
      column >= this.columnCount
    ) {
      throw new RangeError(`Sparse matrix index (${row}, ${column}) is out of bounds.`);
    }
    if (this.count === this.values.length) {
      const capacity = Math.min(MAXIMUM_INDEX, this.count * 2);
      if (capacity === this.count) {
        throw new RangeError('Sparse triplet count exceeds signed 32-bit capacity.');
      }
      const rows = new Int32Array(capacity);
      const columns = new Int32Array(capacity);
      const values = new Float64Array(capacity);
      rows.set(this.rows);
      columns.set(this.columns);
      values.set(this.values);
      this.rows = rows;
      this.columns = columns;
      this.values = values;
    }
    this.rows[this.count] = row;
    this.columns[this.count] = column;
    this.values[this.count] = value;
    this.count++;
  }

  /** Adds a square row-major element block using the same index map on both axes. */
  addBlock(indices: ArrayLike<number>, block: Float64Array): void {
    const size = indices.length;
    if (block.length !== size * size) {
      throw new RangeError('Sparse block size must match the index map.');
    }
    for (let row = 0; row < size; row++) {
      for (let column = 0; column < size; column++) {
        this.add(indices[row], indices[column], block[row * size + column]);
      }
    }
  }

  /** Counting-sorts triplets by row, accumulates duplicates, and sorts each row's unique columns. */
  build(): CompressedSparseRowMatrix {
    const {rowCount, columnCount, count, rows, columns, values} = this;
    const rowOffsets = new Int32Array(rowCount + 1);
    for (let entry = 0; entry < count; entry++) {
      rowOffsets[rows[entry] + 1]++;
    }
    for (let row = 0; row < rowCount; row++) {
      rowOffsets[row + 1] += rowOffsets[row];
    }
    const cursors = rowOffsets.slice();
    const sortedColumns = new Int32Array(count);
    const sortedValues = new Float64Array(count);
    for (let entry = 0; entry < count; entry++) {
      const destination = cursors[rows[entry]]++;
      sortedColumns[destination] = columns[entry];
      sortedValues[destination] = values[entry];
    }
    const marks = new Int32Array(columnCount).fill(-1);
    const sums = new Float64Array(columnCount);
    const touched = new Int32Array(columnCount);
    let outputCount = 0;
    for (let row = 0; row < rowCount; row++) {
      let touchedCount = 0;
      for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
        const column = sortedColumns[entry];
        if (marks[column] !== row) {
          marks[column] = row;
          touched[touchedCount++] = column;
          sums[column] = 0;
        }
        sums[column] += sortedValues[entry];
      }
      rowOffsets[row] = outputCount;
      const unique = touched.subarray(0, touchedCount);
      unique.sort();
      for (let index = 0; index < touchedCount; index++) {
        const column = unique[index];
        sortedColumns[outputCount] = column;
        sortedValues[outputCount++] = sums[column];
      }
    }
    rowOffsets[rowCount] = outputCount;
    return {
      rowCount,
      columnCount,
      rowOffsets,
      columnIndices: outputCount === count ? sortedColumns : sortedColumns.slice(0, outputCount),
      values: outputCount === count ? sortedValues : sortedValues.slice(0, outputCount)
    };
  }
}

/** Writes the CSR matrix times a vector. Input and output must occupy distinct memory. */
export function multiplySparseMatrixVector(
  matrix: CompressedSparseRowMatrix,
  vector: Float64Array,
  result: Float64Array
): void {
  const {rowCount, columnCount, rowOffsets, columnIndices, values} = matrix;
  if (
    vector.length !== columnCount ||
    result.length !== rowCount ||
    (vector.buffer === result.buffer &&
      vector.byteOffset < result.byteOffset + result.byteLength &&
      result.byteOffset < vector.byteOffset + vector.byteLength)
  ) {
    throw new RangeError('Sparse matrix multiplication needs matching, nonoverlapping vectors.');
  }
  for (let row = 0; row < rowCount; row++) {
    let value = 0;
    for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
      value += values[entry] * vector[columnIndices[entry]];
    }
    result[row] = value;
  }
}

/** Merges two equal-sized CSR operators, retaining the union of their patterns, including cancellations. */
export function addScaledSparseMatrices(
  first: CompressedSparseRowMatrix,
  firstScale: number,
  second: CompressedSparseRowMatrix,
  secondScale: number
): CompressedSparseRowMatrix {
  const {rowCount, columnCount} = first;
  if (rowCount !== second.rowCount || columnCount !== second.columnCount) {
    throw new RangeError('Sparse matrix dimensions must match for addition.');
  }
  const rowOffsets = new Int32Array(rowCount + 1);
  const columnIndices = new Int32Array(first.values.length + second.values.length);
  const values = new Float64Array(columnIndices.length);
  let output = 0;
  for (let row = 0; row < rowCount; row++) {
    let left = first.rowOffsets[row];
    let right = second.rowOffsets[row];
    const leftEnd = first.rowOffsets[row + 1];
    const rightEnd = second.rowOffsets[row + 1];
    while (left < leftEnd || right < rightEnd) {
      const leftColumn = left < leftEnd ? first.columnIndices[left] : Infinity;
      const rightColumn = right < rightEnd ? second.columnIndices[right] : Infinity;
      let value = 0;
      if (leftColumn <= rightColumn) {
        value += firstScale * first.values[left++];
      }
      if (rightColumn <= leftColumn) {
        value += secondScale * second.values[right++];
      }
      columnIndices[output] = Math.min(leftColumn, rightColumn);
      values[output++] = value;
    }
    rowOffsets[row + 1] = output;
  }
  return {
    rowCount,
    columnCount,
    rowOffsets,
    columnIndices: columnIndices.subarray(0, output),
    values: values.subarray(0, output)
  };
}

/** Copies a CSR operator to a dense row-major array in the same units. */
export function convertSparseToDense(matrix: CompressedSparseRowMatrix): Float64Array {
  const {rowCount, columnCount, rowOffsets, columnIndices, values} = matrix;
  const result = new Float64Array(rowCount * columnCount);
  for (let row = 0; row < rowCount; row++) {
    for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
      result[row * columnCount + columnIndices[entry]] = values[entry];
    }
  }
  return result;
}

/** Takes the principal submatrix in the supplied order of unique original degree indices. */
export function reduceSparseMatrix(
  matrix: CompressedSparseRowMatrix,
  keptDegrees: Int32Array
): CompressedSparseRowMatrix {
  const {rowCount, columnCount, rowOffsets, columnIndices, values} = matrix;
  if (rowCount !== columnCount) {
    throw new RangeError('Principal submatrix requires a square sparse matrix.');
  }
  const map = new Int32Array(rowCount).fill(-1);
  const size = keptDegrees.length;
  for (let index = 0; index < size; index++) {
    const degree = keptDegrees[index];
    if (degree < 0 || degree >= rowCount || map[degree] >= 0) {
      throw new RangeError('Kept degrees must be unique valid matrix indices.');
    }
    map[degree] = index;
  }
  const builder = new SparseMatrixBuilder(size, size);
  for (let index = 0; index < size; index++) {
    const row = keptDegrees[index];
    for (let entry = rowOffsets[row]; entry < rowOffsets[row + 1]; entry++) {
      const column = map[columnIndices[entry]];
      if (column >= 0) {
        builder.add(index, column, values[entry]);
      }
    }
  }
  return builder.build();
}

/** Removes rows and columns with nonzero/true flags. keptDegrees maps reduced indices to original indices. */
export function applyDirichletConstraints(
  matrix: CompressedSparseRowMatrix,
  constrainedDegrees: Uint8Array | ArrayLike<boolean>
): {matrix: CompressedSparseRowMatrix; keptDegrees: Int32Array} {
  if (constrainedDegrees.length !== matrix.rowCount) {
    throw new RangeError('Dirichlet flags must match the original degree count.');
  }
  const degrees = new Int32Array(matrix.rowCount);
  let count = 0;
  for (let degree = 0; degree < matrix.rowCount; degree++) {
    if (!constrainedDegrees[degree]) {
      degrees[count++] = degree;
    }
  }
  const keptDegrees = degrees.slice(0, count);
  return {matrix: reduceSparseMatrix(matrix, keptDegrees), keptDegrees};
}

/** Computes ‖Kφ − λMφ‖ / (‖Kφ‖ + |λ|‖Mφ‖) for sparse operators, a dimensionless residual. */
export function computeSparseEigenResidualNorm(
  stiffness: CompressedSparseRowMatrix,
  mass: CompressedSparseRowMatrix,
  eigenvector: Float64Array,
  eigenvalue: number
): number {
  const stiffnessVector = new Float64Array(eigenvector.length);
  const massVector = new Float64Array(eigenvector.length);
  multiplySparseMatrixVector(stiffness, eigenvector, stiffnessVector);
  multiplySparseMatrixVector(mass, eigenvector, massVector);
  let stiffnessSquared = 0;
  let massSquared = 0;
  let residualSquared = 0;
  for (let degree = 0; degree < eigenvector.length; degree++) {
    stiffnessSquared += stiffnessVector[degree] ** 2;
    massSquared += massVector[degree] ** 2;
    residualSquared += (stiffnessVector[degree] - eigenvalue * massVector[degree]) ** 2;
  }
  const scale = Math.sqrt(stiffnessSquared) + Math.abs(eigenvalue) * Math.sqrt(massSquared);
  return scale === 0 ? 0 : Math.sqrt(residualSquared) / scale;
}
