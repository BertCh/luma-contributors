// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeSymmetricEigendecomposition} from './dense-matrix';
import {computeSparseCholeskyFactorization, solveSparseCholeskySystem} from './sparse-cholesky';
import {
  addScaledSparseMatrices,
  type CompressedSparseRowMatrix,
  multiplySparseMatrixVector
} from './sparse-matrix';

/** Shift-invert controls for Kφ = λMφ, where λ and shift are in s⁻² for structural modes. */
export interface GeneralizedEigenOptions {
  modeCount: number;
  /** Shift below the lowest eigenvalue. Defaults to −0.001 times the ratio of the matrix traces. */
  shift?: number;
  /** Relative residual tolerance. The default also accepts a normwise backward error at
   * the accumulated floating-point precision of the solve. An explicit tolerance requires
   * the relative residual. */
  tolerance?: number;
  /** Maximum applications of the inverse operator, defaulting to 12 basis lengths. */
  maximumIterationCount?: number;
  /** Maximum basis size, default min(n, max(2 modeCount + 20, modeCount + 40)). */
  lanczosVectorCount?: number;
  /** Integer seed for reproducible starting vectors. */
  seed?: number;
  /**
   * Block size of the block Lanczos iteration. Defaults to min(modeCount, 6). A block at least
   * as large as the largest eigenvalue multiplicity (six for the rigid modes of a free solid,
   * two for axisymmetric pairs) resolves repeated eigenvalues without relying on rounding noise.
   */
  blockSize?: number;
}

/** Lowest Ritz pairs, in ascending s⁻² for structural modes. */
export interface GeneralizedEigenResult {
  eigenvalues: Float64Array;
  /** Mode-major eigenvectors with unit M-norm, indexed by mode * degreeCount + degree. */
  eigenvectors: Float64Array;
  /** ‖Kφ − λMφ‖ / (‖Kφ‖ + |λ|‖Mφ‖), or normwise backward error for a numerical null mode. */
  residualNorms: Float64Array;
  /** Number of inverse operator applications, including restarts. */
  iterationCount: number;
  /** Whether every requested mode met the residual tolerance. */
  converged: boolean;
}

function computeDot(first: Float64Array, second: Float64Array): number {
  let value = 0;
  for (let degree = 0; degree < first.length; degree++) {
    value += first[degree] * second[degree];
  }
  return value;
}

function addScaledVector(target: Float64Array, vector: Float64Array, scale: number): void {
  for (let degree = 0; degree < target.length; degree++) {
    target[degree] += scale * vector[degree];
  }
}

function computeTrace(matrix: CompressedSparseRowMatrix): number {
  let trace = 0;
  for (let row = 0; row < matrix.rowCount; row++) {
    for (let entry = matrix.rowOffsets[row]; entry < matrix.rowOffsets[row + 1]; entry++) {
      if (matrix.columnIndices[entry] === row) {
        trace += matrix.values[entry];
        break;
      }
    }
  }
  return trace;
}

function computeInfinityNorm(matrix: CompressedSparseRowMatrix): number {
  let norm = 0;
  for (let row = 0; row < matrix.rowCount; row++) {
    let rowSum = 0;
    for (let entry = matrix.rowOffsets[row]; entry < matrix.rowOffsets[row + 1]; entry++) {
      rowSum += Math.abs(matrix.values[entry]);
    }
    norm = Math.max(norm, rowSum);
  }
  return norm;
}

/**
 * Computes the lowest eigenpairs of symmetric CSR operators with M positive definite, by
 * shift-invert block Lanczos in the M-inner product with full reorthogonalization.
 *
 * The operator A = (K − σM)⁻¹M is applied through one sparse Cholesky factorization of K − σM,
 * which must be positive definite (choose σ below the lowest eigenvalue; a negative shift suits
 * free structures with rigid modes). Each basis vector is M-orthogonalized twice against the whole
 * basis by classical Gram-Schmidt; the projection H = VᵀMAV is formed from the same products and
 * solved by Jacobi (Rayleigh-Ritz). The largest Ritz values θ give λ = σ + 1/θ. When the basis
 * reaches lanczosVectorCount without convergence, it thick-restarts from the wanted Ritz vectors.
 * Residuals are measured against the original, unshifted matrices.
 * Model builders can supply their existing default relative tolerance as the last argument.
 */
export function solveSparseGeneralizedEigenproblem(
  stiffness: CompressedSparseRowMatrix,
  mass: CompressedSparseRowMatrix,
  options: GeneralizedEigenOptions,
  defaultTolerance = 1e-8
): GeneralizedEigenResult {
  const size = stiffness.rowCount;
  const {modeCount, tolerance = defaultTolerance, seed = 0x5ec0a87} = options;
  const blockSize = Math.max(1, Math.min(size, options.blockSize ?? Math.min(modeCount, 6)));
  const lanczosVectorCount = Math.min(
    size,
    Math.max(
      options.lanczosVectorCount ?? Math.max(2 * modeCount + 20, modeCount + 40),
      modeCount + 2 * blockSize
    )
  );
  const maximumIterationCount = options.maximumIterationCount ?? 12 * lanczosVectorCount;
  if (
    stiffness.columnCount !== size ||
    mass.rowCount !== size ||
    mass.columnCount !== size ||
    !Number.isSafeInteger(modeCount) ||
    modeCount < 0 ||
    modeCount > size ||
    !Number.isSafeInteger(blockSize) ||
    !Number.isSafeInteger(lanczosVectorCount) ||
    !Number.isSafeInteger(maximumIterationCount) ||
    maximumIterationCount < modeCount ||
    !(tolerance > 0) ||
    !Number.isFinite(tolerance)
  ) {
    throw new RangeError(
      'Invalid sparse eigensolver dimensions, basis size, iteration budget, or tolerance.'
    );
  }
  const eigenvalues = new Float64Array(modeCount);
  const eigenvectors = new Float64Array(size * modeCount);
  const residualNorms = new Float64Array(modeCount);
  const result = {
    eigenvalues,
    eigenvectors,
    residualNorms,
    iterationCount: 0,
    converged: modeCount === 0
  };
  if (modeCount === 0) {
    return result;
  }
  const traceRatio = computeTrace(stiffness) / computeTrace(mass);
  const shift = options.shift ?? (traceRatio > 0 ? -0.001 * traceRatio : -0.001);
  if (!Number.isFinite(shift)) {
    throw new RangeError('The shift must be finite.');
  }
  const factor = computeSparseCholeskyFactorization(
    addScaledSparseMatrices(stiffness, 1, mass, -shift)
  );
  const stiffnessNorm = computeInfinityNorm(stiffness);
  const massNorm = computeInfinityNorm(mass);
  // M-inner products sum up to size terms; use their worst-case roundoff scale with a
  // floor for the sparse factorization, projection and two reorthogonalization passes.
  const backwardErrorTolerance = Math.max(size, 128) * Number.EPSILON;
  const capacity = lanczosVectorCount;
  const basis = Array.from({length: capacity}, () => new Float64Array(size));
  const massBasis = Array.from({length: capacity}, () => new Float64Array(size));
  // projected[row * capacity + column] = basisᵀ_row M A basis_column, symmetric.
  const projected = new Float64Array(capacity * capacity);
  const images = Array.from({length: blockSize}, () => new Float64Array(size));
  const work = new Float64Array(size);
  const massWork = new Float64Array(size);
  const ritzWork = new Float64Array(size);
  const previousRitzValues = new Float64Array(modeCount).fill(Number.NaN);
  let randomState = seed >>> 0 || 1;
  let basisCount = 0;
  let appliedCount = 0;

  // M-orthogonalizes work (with massWork = M work) against the basis twice and appends it.
  function appendCandidate(referenceNorm: number): boolean {
    for (let pass = 0; pass < 2; pass++) {
      for (let previous = 0; previous < basisCount; previous++) {
        const coefficient = computeDot(basis[previous], massWork);
        addScaledVector(work, basis[previous], -coefficient);
        addScaledVector(massWork, massBasis[previous], -coefficient);
      }
    }
    const norm = Math.sqrt(Math.max(0, computeDot(work, massWork)));
    if (!(norm > 1e-10 * referenceNorm)) {
      return false;
    }
    for (let degree = 0; degree < size; degree++) {
      basis[basisCount][degree] = work[degree] / norm;
      massBasis[basisCount][degree] = massWork[degree] / norm;
    }
    basisCount++;
    return true;
  }

  function appendRandomVector(): void {
    for (let attempt = 0; attempt < 4; attempt++) {
      for (let degree = 0; degree < size; degree++) {
        randomState ^= randomState << 13;
        randomState ^= randomState >>> 17;
        randomState ^= randomState << 5;
        work[degree] = (randomState >>> 0) / 2 ** 32 - 0.5;
      }
      multiplySparseMatrixVector(mass, work, massWork);
      if (appendCandidate(Math.sqrt(computeDot(work, massWork)))) {
        return;
      }
    }
    throw new Error(
      'Could not extend the Lanczos basis. Verify that the mass matrix is positive definite.'
    );
  }

  function appendImage(image: Float64Array): void {
    work.set(image);
    multiplySparseMatrixVector(mass, work, massWork);
    if (!appendCandidate(Math.sqrt(Math.max(0, computeDot(work, massWork))))) {
      // Invariant subspace or deflated direction: continue with a fresh random direction.
      appendRandomVector();
    }
  }

  // Applies A to basis vectors [first, last), filling their projection columns, and
  // appends the orthogonalized images (when there is room) as the next block.
  function applyBlock(first: number, last: number): void {
    const count = last - first;
    for (let offset = 0; offset < count; offset++) {
      const column = first + offset;
      const image = images[offset];
      solveSparseCholeskySystem(factor, massBasis[column], image);
      result.iterationCount++;
      for (let row = 0; row < basisCount; row++) {
        const coefficient = computeDot(image, massBasis[row]);
        projected[row * capacity + column] = coefficient;
        projected[column * capacity + row] = coefficient;
      }
    }
    appliedCount = Math.max(appliedCount, last);
    for (let offset = 0; offset < count && basisCount < capacity; offset++) {
      appendImage(images[offset]);
    }
  }

  function computeRitzVector(
    target: Float64Array,
    ritzVectors: Float64Array,
    projectedSize: number,
    index: number
  ): void {
    target.fill(0);
    for (let row = 0; row < projectedSize; row++) {
      const coefficient = ritzVectors[row * projectedSize + index];
      if (coefficient !== 0) {
        addScaledVector(target, basis[row], coefficient);
      }
    }
  }

  // Ritz vectors of the wanted modes and their residual norms, returning convergence.
  function measureRitzPairs(
    projectedSize: number,
    force: boolean
  ): {
    converged: boolean;
    ritz: Float64Array;
    values: Float64Array;
  } {
    const projection = new Float64Array(projectedSize * projectedSize);
    for (let row = 0; row < projectedSize; row++) {
      projection.set(
        projected.subarray(row * capacity, row * capacity + projectedSize),
        row * projectedSize
      );
    }
    const decomposition = computeSymmetricEigendecomposition(projection, projectedSize);
    // Ritz values converge quadratically in the residual; skip the costly residual
    // evaluation until the wanted values have stabilized to about the tolerance.
    let stable = !force;
    for (let mode = 0; mode < modeCount; mode++) {
      const theta = decomposition.eigenvalues[projectedSize - 1 - mode];
      stable &&= Math.abs(theta - previousRitzValues[mode]) <= tolerance * Math.abs(theta);
      previousRitzValues[mode] = theta;
    }
    if (!stable && !force) {
      return {
        converged: false,
        ritz: decomposition.eigenvectors,
        values: decomposition.eigenvalues
      };
    }
    let converged = true;
    for (let mode = 0; mode < modeCount; mode++) {
      const index = projectedSize - 1 - mode;
      const vector = eigenvectors.subarray(mode * size, (mode + 1) * size);
      computeRitzVector(vector, decomposition.eigenvectors, projectedSize, index);
      multiplySparseMatrixVector(stiffness, vector, work);
      multiplySparseMatrixVector(mass, vector, massWork);
      const theta = decomposition.eigenvalues[index];
      let eigenvalue = theta > 0 ? shift + 1 / theta : Number.POSITIVE_INFINITY;
      const stiffnessLength = Math.sqrt(computeDot(work, work));
      const massLength = Math.sqrt(computeDot(massWork, massWork));
      const nullScale = stiffnessNorm * Math.sqrt(computeDot(vector, vector));
      let denominator = stiffnessLength + Math.abs(eigenvalue) * massLength;
      if (denominator <= 32 * Number.EPSILON * nullScale) {
        // The usual denominator vanishes for a rigid mode, so use the normwise scale.
        eigenvalue = 0;
        denominator = nullScale;
      }
      addScaledVector(work, massWork, -eigenvalue);
      const residual =
        denominator === 0 || !Number.isFinite(eigenvalue)
          ? Number.POSITIVE_INFINITY
          : Math.sqrt(computeDot(work, work)) / denominator;
      eigenvalues[mode] = eigenvalue;
      residualNorms[mode] = residual;
      let accurate = residual <= tolerance;
      if (!accurate && options.tolerance === undefined && Number.isFinite(eigenvalue)) {
        let vectorNorm = 0;
        let residualNorm = 0;
        for (let degree = 0; degree < size; degree++) {
          vectorNorm = Math.max(vectorNorm, Math.abs(vector[degree]));
          residualNorm = Math.max(residualNorm, Math.abs(work[degree]));
        }
        const scale = (stiffnessNorm + Math.abs(eigenvalue) * massNorm) * vectorNorm;
        accurate = scale > 0 && residualNorm <= backwardErrorTolerance * scale;
      }
      converged &&= accurate;
    }
    return {converged, ritz: decomposition.eigenvectors, values: decomposition.eigenvalues};
  }

  for (let column = 0; column < Math.min(blockSize, capacity); column++) {
    appendRandomVector();
  }
  for (;;) {
    const first = appliedCount;
    const last = Math.min(basisCount, first + blockSize);
    if (last <= first || result.iterationCount + (last - first) > maximumIterationCount) {
      break;
    }
    applyBlock(first, last);
    const projectedSize = appliedCount;
    if (projectedSize < modeCount) {
      continue;
    }
    const restartDue = basisCount >= capacity && appliedCount >= basisCount;
    const budgetExhausted =
      result.iterationCount + blockSize > maximumIterationCount || projectedSize === size;
    const {converged, ritz, values} = measureRitzPairs(
      projectedSize,
      restartDue || budgetExhausted
    );
    result.converged = converged;
    if (converged || projectedSize === size) {
      break;
    }
    if (restartDue) {
      // Thick restart: keep the wanted Ritz vectors plus one block of the next ones, whose
      // projection is diagonal, then continue the Krylov sequence from the newest images.
      const keepCount = Math.min(projectedSize, capacity - blockSize, modeCount + blockSize);
      const kept = Array.from({length: keepCount}, () => new Float64Array(size));
      for (let keep = 0; keep < keepCount; keep++) {
        computeRitzVector(kept[keep], ritz, projectedSize, projectedSize - 1 - keep);
      }
      basisCount = 0;
      projected.fill(0);
      for (let keep = 0; keep < keepCount; keep++) {
        work.set(kept[keep]);
        multiplySparseMatrixVector(mass, work, massWork);
        if (appendCandidate(1e-6)) {
          projected[(basisCount - 1) * (capacity + 1)] = values[projectedSize - 1 - keep];
        }
      }
      appliedCount = basisCount;
      // New directions: orthogonalized A applied to the least-converged kept vectors.
      const sourceCount = Math.min(blockSize, basisCount);
      for (let source = 0; source < sourceCount; source++) {
        const index = Math.max(0, Math.min(basisCount, modeCount) - 1 - source);
        solveSparseCholeskySystem(factor, massBasis[index], ritzWork);
        result.iterationCount++;
        appendImage(ritzWork);
      }
    }
  }
  // Order the returned pairs by ascending eigenvalue (largest θ first already, but rigid
  // modes snapped to zero may tie), keeping residuals aligned.
  const order = Array.from({length: modeCount}, (_, index) => index).sort(
    (firstMode, secondMode) => eigenvalues[firstMode] - eigenvalues[secondMode]
  );
  if (order.some((mode, index) => mode !== index)) {
    const sortedValues = Float64Array.from(order, mode => eigenvalues[mode]);
    const sortedResiduals = Float64Array.from(order, mode => residualNorms[mode]);
    const sortedVectors = new Float64Array(size * modeCount);
    order.forEach((mode, index) =>
      sortedVectors.set(eigenvectors.subarray(mode * size, (mode + 1) * size), index * size)
    );
    eigenvalues.set(sortedValues);
    residualNorms.set(sortedResiduals);
    eigenvectors.set(sortedVectors);
  }
  return result;
}
