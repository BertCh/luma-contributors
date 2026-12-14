// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {solveGeneralizedSymmetricEigenproblem} from '../linear-algebra/dense-matrix';
import {solveSparseGeneralizedEigenproblem} from '../linear-algebra/lanczos';
import {convertSparseToDense, multiplySparseMatrixVector} from '../linear-algebra/sparse-matrix';
import type {MaterialProperties} from '../materials';
import type {AxisymmetricOperators} from './axisymmetric-elasticity';
import {createAxisymmetricElementSample, evaluateAxisymmetricElement} from './axisymmetric-element';
import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';

/** Structural diagnostics for one Fourier order. Times are in milliseconds and errors dimensionless. */
export interface AxisymmetricOrderStatistics {
  circumferentialOrder: number;
  degreeCount: number;
  rigidModeCount: number;
  solvedModeCount: number;
  assemblyMilliseconds: number;
  solveMilliseconds: number;
  maximumResidualNorm: number;
  maximumMassOrthonormalityError: number;
}

/** One meridian eigenvector in cylindrical node order (kg⁻¹ᐟ²), with its elastic frequency in Hz. @internal */
export interface AxisymmetricMeridianMode {
  frequency: number;
  displacements: Float64Array;
}

/** Solves the lowest elastic modes in Hz and measures their unshifted equation and mass errors. @internal */
export function solveAxisymmetricOrder(
  operators: AxisymmetricOperators,
  material: MaterialProperties,
  lengthScale: number,
  requested: number,
  statistics: AxisymmetricOrderStatistics
): AxisymmetricMeridianMode[] {
  const {stiffness, mass, componentDegrees, componentSigns, rigidModeCount} = operators;
  const degreeCount = stiffness.rowCount;
  const count = Math.min(degreeCount, requested + rigidModeCount);
  if (requested === 0 || count <= rigidModeCount) {
    return [];
  }
  const start = Date.now();
  const sparse = degreeCount > 90;
  const decomposition = sparse
    ? solveSparseGeneralizedEigenproblem(stiffness, mass, {
        modeCount: count,
        shift: (-0.0003 * material.youngsModulus) / (material.density * lengthScale ** 2),
        tolerance: 5e-8
      })
    : solveGeneralizedSymmetricEigenproblem(
        convertSparseToDense(stiffness),
        convertSparseToDense(mass),
        degreeCount
      );
  statistics.solveMilliseconds += Date.now() - start;
  statistics.solvedModeCount = count - rigidModeCount;

  const vectors: Float64Array[] = [];
  const massVector = new Float64Array(degreeCount);
  const stiffnessVector = new Float64Array(degreeCount);
  const modes: AxisymmetricMeridianMode[] = [];
  for (let modeIndex = rigidModeCount; modeIndex < count; modeIndex++) {
    const eigenvalue = decomposition.eigenvalues[modeIndex];
    if (!(eigenvalue > 0) || !Number.isFinite(eigenvalue)) {
      throw new Error(
        `Axisymmetric order ${statistics.circumferentialOrder} has an invalid elastic eigenvalue.`
      );
    }
    const vector = new Float64Array(degreeCount);
    for (let degree = 0; degree < degreeCount; degree++) {
      vector[degree] =
        decomposition.eigenvectors[
          sparse ? modeIndex * degreeCount + degree : degree * degreeCount + modeIndex
        ];
    }
    vectors.push(vector);
    multiplySparseMatrixVector(mass, vector, massVector);
    multiplySparseMatrixVector(stiffness, vector, stiffnessVector);
    let massSquared = 0;
    let stiffnessSquared = 0;
    let residualSquared = 0;
    for (let degree = 0; degree < degreeCount; degree++) {
      massSquared += massVector[degree] ** 2;
      stiffnessSquared += stiffnessVector[degree] ** 2;
      residualSquared += (stiffnessVector[degree] - eigenvalue * massVector[degree]) ** 2;
    }
    const residual =
      Math.sqrt(residualSquared) /
      (Math.sqrt(stiffnessSquared) + eigenvalue * Math.sqrt(massSquared));
    if (!(residual < 1e-6)) {
      throw new Error(
        `Axisymmetric order ${statistics.circumferentialOrder} did not converge (residual ${residual}).`
      );
    }
    statistics.maximumResidualNorm = Math.max(statistics.maximumResidualNorm, residual);
    for (const previous of vectors) {
      let product = 0;
      for (let degree = 0; degree < degreeCount; degree++) {
        product += previous[degree] * massVector[degree];
      }
      statistics.maximumMassOrthonormalityError = Math.max(
        statistics.maximumMassOrthonormalityError,
        Math.abs(product - (previous === vector ? 1 : 0))
      );
    }
    const displacements = new Float64Array(componentDegrees.length);
    for (let component = 0; component < componentDegrees.length; component++) {
      const degree = componentDegrees[component];
      if (degree >= 0) {
        displacements[component] = componentSigns[component] * vector[degree];
      }
    }
    modes.push({frequency: Math.sqrt(eigenvalue) / (2 * Math.PI), displacements});
  }
  return modes;
}

/**
 * Counts sign changes of the normal, mid-surface displacement along the crown-to-lip meridian.
 * Values within 0.1% of the largest amplitude are treated as zeros, and endpoints are not counted.
 * @internal
 */
export function countAxisymmetricNodalCircles(
  section: AxisymmetricSectionMesh,
  displacements: Float64Array
): number {
  const {meridianSamples, elements} = section;
  const values = new Float64Array(meridianSamples.length / 3);
  const sample = createAxisymmetricElementSample();
  let maximum = 0;
  let maximumDisplacement = 0;
  for (const displacement of displacements) {
    maximumDisplacement = Math.max(maximumDisplacement, Math.abs(displacement));
  }
  for (let sampleIndex = 0; sampleIndex < values.length; sampleIndex++) {
    const offset = 3 * sampleIndex;
    const elementOffset = 9 * meridianSamples[offset];
    evaluateAxisymmetricElement(
      section,
      elementOffset,
      meridianSamples[offset + 1],
      meridianSamples[offset + 2],
      sample
    );
    let radial = 0;
    let axial = 0;
    for (let localNode = 0; localNode < 9; localNode++) {
      const componentOffset = 3 * elements[elementOffset + localNode];
      radial += sample.shape[localNode] * displacements[componentOffset];
      axial += sample.shape[localNode] * displacements[componentOffset + 2];
    }
    values[sampleIndex] =
      (sample.radiusProfile * axial - sample.heightProfile * radial) /
      Math.hypot(sample.radiusProfile, sample.heightProfile);
    maximum = Math.max(maximum, Math.abs(values[sampleIndex]));
  }
  const tolerance = Math.max(1e-3 * maximum, 1e-8 * maximumDisplacement);
  let count = 0;
  let previousSign = 0;
  for (const value of values) {
    if (Math.abs(value) > tolerance) {
      const sign = Math.sign(value);
      if (previousSign && sign !== previousSign) {
        count++;
      }
      previousSign = sign;
    }
  }
  return count;
}
