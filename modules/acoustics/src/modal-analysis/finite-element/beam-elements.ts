// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialProperties} from '../materials';
import {createUnitQuadrature, validatePositiveParameter} from '../modal-sampling';

/** Rectangular section dimensions in metres, bending about the width axis. */
export interface BeamSection {
  width: number;
  thickness: number;
}

// Eight points integrate the Hermite mass and stiffness exactly on smooth
// quartic thickness intervals of constant width. Rotary inertia is also integrated.
const BEAM_QUADRATURE = createUnitQuadrature(8);

/** Rectangular shear coefficient, NASA TM-78837 Appendix I. */
const RECTANGULAR_SHEAR_COEFFICIENT = 5 / 6;

/** Euler–Bernoulli kinematics or Timoshenko shear and rotary inertia. */
export type BeamTheory = 'euler-bernoulli' | 'timoshenko';

/** Fraction of the end displacement mismatch carried as bending in the static element. */
export function computeBeamBendingFraction(
  elementLength: number,
  thickness: number,
  youngsModulus: number,
  shearModulus: number
): number {
  const shearScale = RECTANGULAR_SHEAR_COEFFICIENT * shearModulus * elementLength ** 2;
  return 1 / (1 + (youngsModulus * thickness ** 2) / shearScale);
}

/** Writes [w₀, θ₀, w₁, θ₁] shape coefficients at a dimensionless position on an element.
 * Rotation coefficients include the element length in metres. */
export function evaluateBeamShapeFunctions(
  fraction: number,
  length: number,
  result: Float64Array,
  bendingFraction = 1
): void {
  const complement = 1 - fraction;
  if (bendingFraction === 1) {
    result[0] = complement ** 2 * (1 + 2 * fraction);
    result[1] = length * fraction * complement ** 2;
    result[2] = fraction ** 2 * (3 - 2 * fraction);
    result[3] = -length * fraction ** 2 * complement;
    return;
  }
  const shearFraction = 1 - bendingFraction;
  const endDisplacement = fraction ** 2 * (3 - 2 * fraction);
  result[0] = bendingFraction * complement ** 2 * (1 + 2 * fraction) + shearFraction * complement;
  result[1] =
    length *
    (bendingFraction * fraction * complement ** 2 + (shearFraction * fraction * complement) / 2);
  result[2] = bendingFraction * endDisplacement + shearFraction * fraction;
  result[3] =
    -length *
    (bendingFraction * fraction ** 2 * complement + (shearFraction * fraction * complement) / 2);
}

/**
 * Integrates two 4 × 4 row-major beam matrices in SI units.
 * Local degrees are [w₀, θ₀, w₁, θ₁], with displacement in metres and rotation in radians.
 * Optional increasing axial breakpoints (metres) split integration across section transitions.
 */
export function computeBeamElementMatrices(
  start: number,
  length: number,
  material: MaterialProperties,
  section: (position: number) => BeamSection,
  breakpoints: readonly number[] = [],
  stiffness = new Float64Array(16),
  mass = new Float64Array(16),
  shearModulus?: number
): {stiffness: Float64Array; mass: Float64Array; maximumThickness: number} {
  validatePositiveParameter(length, 'element length');
  stiffness.fill(0);
  mass.fill(0);
  const curvature = new Float64Array(4);
  const shape = new Float64Array(4);
  const rotation = new Float64Array(4);
  const end = start + length;
  const bendingFraction =
    shearModulus === undefined
      ? 1
      : computeBeamBendingFraction(
          length,
          section(start + length / 2).thickness,
          material.youngsModulus,
          shearModulus
        );
  // Friedman and Kosmatka (1993), doi:10.1016/0045-7949(93)90243-7.
  // With constant reference section the static equations give constant shear strain
  // and quadratic rotation. Their interpolation avoids locking as shear stiffness grows.
  // Evaluate the actual area and second moment at each quadrature point of tapered elements.
  const shearDisplacement = (1 - bendingFraction) / length;
  const shearRotation = -(1 - bendingFraction) / 2;
  const shear = [-shearDisplacement, shearRotation, shearDisplacement, shearRotation];
  let maximumThickness = 0;
  let left = start;
  for (let interval = 0; interval <= breakpoints.length; interval++) {
    const right = interval === breakpoints.length ? end : Math.min(end, breakpoints[interval]);
    if (right <= left) {
      continue;
    }
    const span = right - left;
    for (let sample = 0; sample < BEAM_QUADRATURE.nodes.length; sample++) {
      const position = left + span * BEAM_QUADRATURE.nodes[sample];
      const fraction = (position - start) / length;
      const weight = span * BEAM_QUADRATURE.weights[sample];
      const {width, thickness} = section(position);
      validatePositiveParameter(width, 'beam section width');
      validatePositiveParameter(thickness, 'beam section thickness');
      maximumThickness = Math.max(maximumThickness, thickness);
      const area = width * thickness;
      const secondMoment = (area * thickness ** 2) / 12;
      const bendingWeight = (weight * material.youngsModulus * area * thickness ** 2) / 12;
      const massWeight = weight * material.density * area;
      const rotaryWeight =
        shearModulus === undefined ? 0 : weight * material.density * secondMoment;
      const shearWeight = weight * RECTANGULAR_SHEAR_COEFFICIENT * (shearModulus ?? 0) * area;
      evaluateBeamShapeFunctions(fraction, length, shape, bendingFraction);
      const curvatureScale = (6 * bendingFraction * (1 - 2 * fraction)) / length;
      // Retain the original Hermite arithmetic as the rigid-mode cancellation on
      // fine Euler–Bernoulli meshes is sensitive to roundoff.
      curvature[0] =
        shearModulus === undefined ? (12 * fraction - 6) / length ** 2 : -curvatureScale / length;
      curvature[1] =
        shearModulus === undefined ? (6 * fraction - 4) / length : -1 / length - curvatureScale / 2;
      curvature[2] = -curvature[0];
      curvature[3] =
        shearModulus === undefined ? (6 * fraction - 2) / length : 1 / length - curvatureScale / 2;
      const rotationScale = 6 * bendingFraction * fraction * (1 - fraction);
      rotation[0] = -rotationScale / length;
      rotation[1] = 1 - fraction - rotationScale / 2;
      rotation[2] = -rotation[0];
      rotation[3] = fraction - rotationScale / 2;
      for (let row = 0; row < 4; row++) {
        for (let column = row; column < 4; column++) {
          stiffness[row * 4 + column] +=
            bendingWeight * curvature[row] * curvature[column] +
            shearWeight * shear[row] * shear[column];
          mass[row * 4 + column] +=
            massWeight * shape[row] * shape[column] +
            rotaryWeight * rotation[row] * rotation[column];
        }
      }
    }
    left = right;
  }
  for (let row = 0; row < 4; row++) {
    for (let column = 0; column < row; column++) {
      stiffness[row * 4 + column] = stiffness[column * 4 + row];
      mass[row * 4 + column] = mass[column * 4 + row];
    }
  }
  return {stiffness, mass, maximumThickness};
}
