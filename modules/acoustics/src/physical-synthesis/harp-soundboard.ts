// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {solveGeneralizedSymmetricEigenproblem} from '../modal-analysis/linear-algebra/dense-matrix';
import type {MaterialProperties} from '../modal-analysis/materials';
import {createUnitQuadrature} from '../modal-analysis/modal-sampling';

/** Simply supported Kirchhoff plate with optional beams, with dimensions in metres. */
export interface HarpSoundboardParameters {
  length: number;
  bassWidth: number;
  trebleWidth: number;
  bassThickness: number;
  trebleThickness: number;
  material: MaterialProperties;
  stringBar?: {width: number; thickness: number; material: MaterialProperties};
  /** Edge-to-edge transverse beams at dimensionless longitudinal positions. */
  ribs?: {positions: number[]; width: number; height: number; material: MaterialProperties};
  longitudinalOrder: number;
  transverseOrder: number;
}

export function computeHarpSoundboardWidth(
  {bassWidth, trebleWidth}: HarpSoundboardParameters,
  longitudinal: number
): number {
  return bassWidth + longitudinal * (trebleWidth - bassWidth);
}

/** Evaluates the simply supported trial functions at dimensionless mapped coordinates. */
export function evaluateHarpSoundboardBasis(
  {longitudinalOrder, transverseOrder}: HarpSoundboardParameters,
  longitudinal: number,
  transverse: number,
  values: Float64Array
): void {
  for (let across = 1; across <= transverseOrder; across++) {
    const transverseShape =
      transverse === 0 || transverse === 1 ? 0 : Math.sin(across * Math.PI * transverse);
    for (let along = 1; along <= longitudinalOrder; along++) {
      const longitudinalShape =
        longitudinal === 0 || longitudinal === 1 ? 0 : Math.sin(along * Math.PI * longitudinal);
      values[(across - 1) * longitudinalOrder + along - 1] = longitudinalShape * transverseShape;
    }
  }
}

/**
 * Solves the Ritz problem with sin(mπξ) sin(nπη) on the tapered planform. The trial
 * functions impose zero edge displacement; edge moments are natural boundary conditions.
 * Grain runs across the board (+y) and the radial material axis runs along +x.
 * Returned shapes are mass-normalized coefficients of the trial functions in kg⁻¹ᐟ².
 */
export function solveHarpSoundboard(parameters: HarpSoundboardParameters) {
  const {
    length,
    bassWidth,
    trebleWidth,
    bassThickness,
    trebleThickness,
    material,
    stringBar,
    ribs,
    longitudinalOrder,
    transverseOrder
  } = parameters;
  const size = longitudinalOrder * transverseOrder;
  const stiffness = new Float64Array(size * size);
  const mass = new Float64Array(size * size);
  const shape = new Float64Array(size);
  const curvatureX = new Float64Array(size);
  const curvatureY = new Float64Array(size);
  const twist = new Float64Array(size);

  const elasticity = material.orthotropic;
  const modulusY = elasticity?.longitudinalModulus ?? material.youngsModulus;
  const modulusX = elasticity?.radialModulus ?? material.youngsModulus;
  const poissonLongitudinalRadial =
    elasticity?.longitudinalRadialPoissonRatio ?? material.poissonRatio;
  const poissonRadialLongitudinal = (poissonLongitudinalRadial * modulusX) / modulusY;
  const planeStress = 1 - poissonLongitudinalRadial * poissonRadialLongitudinal;
  const shearModulus =
    elasticity?.longitudinalRadialShearModulus ??
    material.shearModulus ??
    material.youngsModulus / (2 * (1 + material.poissonRatio));
  const widthSlope = (trebleWidth - bassWidth) / length;
  const barLineMass = stringBar
    ? stringBar.material.density * stringBar.width * stringBar.thickness
    : 0;
  const barRigidity = stringBar
    ? ((stringBar.material.orthotropic?.longitudinalModulus ?? stringBar.material.youngsModulus) *
        stringBar.width *
        stringBar.thickness ** 3) /
      12
    : 0;

  // Resolve products of the highest trigonometric orders as well as the rational
  // width factors from the taper. Symmetry about the centreline decouples transverse parities.
  const longitudinalRule = createUnitQuadrature(2 * longitudinalOrder + 8);
  const transverseRule = createUnitQuadrature(2 * transverseOrder + 8);
  const longitudinalSines = new Float64Array(longitudinalOrder);
  const longitudinalDerivatives = new Float64Array(longitudinalOrder);
  const longitudinalRates = Float64Array.from(
    {length: longitudinalOrder},
    (_, along) => ((along + 1) * Math.PI) / length
  );
  for (const [column, longitudinal] of longitudinalRule.nodes.entries()) {
    const width = computeHarpSoundboardWidth(parameters, longitudinal);
    const thickness = bassThickness + longitudinal * (trebleThickness - bassThickness);
    const longitudinalWeight = longitudinalRule.weights[column] * length;
    const bendingScale = thickness ** 3 / 12;
    const rigidityX = (modulusX * bendingScale) / planeStress;
    const rigidityY = (modulusY * bendingScale) / planeStress;
    const rigidityPoisson = poissonLongitudinalRadial * rigidityX;
    const rigidityTwist = 4 * shearModulus * bendingScale;
    for (let along = 0; along < longitudinalOrder; along++) {
      const phase = longitudinalRates[along] * length * longitudinal;
      longitudinalSines[along] = Math.sin(phase);
      longitudinalDerivatives[along] = longitudinalRates[along] * Math.cos(phase);
    }
    for (const [row, transverse] of transverseRule.nodes.entries()) {
      const area = longitudinalWeight * transverseRule.weights[row] * width;
      // At fixed y, η_x = −(η−½) w'/w and η_xx = −2(w'/w)η_x.
      const relativeSlope = widthSlope / width;
      const transverseSlope = -(transverse - 0.5) * relativeSlope;
      const transverseCurvature = -2 * relativeSlope * transverseSlope;
      for (let across = 0; across < transverseOrder; across++) {
        const transverseRate = (across + 1) * Math.PI;
        const transverseSine = Math.sin(transverseRate * transverse);
        const transverseDerivative = transverseRate * Math.cos(transverseRate * transverse);
        const transverseSecondDerivative = -(transverseRate ** 2) * transverseSine;
        for (let along = 0; along < longitudinalOrder; along++) {
          const index = across * longitudinalOrder + along;
          const longitudinalSine = longitudinalSines[along];
          const longitudinalDerivative = longitudinalDerivatives[along];
          shape[index] = longitudinalSine * transverseSine;
          curvatureX[index] =
            -(longitudinalRates[along] ** 2) * shape[index] +
            2 * longitudinalDerivative * transverseDerivative * transverseSlope +
            longitudinalSine *
              (transverseSecondDerivative * transverseSlope ** 2 +
                transverseDerivative * transverseCurvature);
          curvatureY[index] = (longitudinalSine * transverseSecondDerivative) / width ** 2;
          twist[index] =
            (longitudinalDerivative * transverseDerivative +
              longitudinalSine *
                (transverseSecondDerivative * transverseSlope -
                  transverseDerivative * relativeSlope)) /
            width;
        }
      }
      const surfaceMass = material.density * thickness * area;
      for (let across = 0; across < transverseOrder; across++) {
        for (let along = 0; along < longitudinalOrder; along++) {
          const first = across * longitudinalOrder + along;
          const firstX = area * rigidityX * curvatureX[first];
          const firstY = area * rigidityY * curvatureY[first];
          const firstPoissonX = area * rigidityPoisson * curvatureX[first];
          const firstPoissonY = area * rigidityPoisson * curvatureY[first];
          const firstTwist = area * rigidityTwist * twist[first];
          const firstMass = surfaceMass * shape[first];
          for (let otherAcross = across % 2; otherAcross <= across; otherAcross += 2) {
            const start = otherAcross * longitudinalOrder;
            const end = Math.min(first + 1, start + longitudinalOrder);
            for (let second = start; second < end; second++) {
              const offset = first * size + second;
              stiffness[offset] +=
                (firstX + firstPoissonY) * curvatureX[second] +
                (firstY + firstPoissonX) * curvatureY[second] +
                firstTwist * twist[second];
              mass[offset] += firstMass * shape[second];
            }
          }
        }
      }
    }

    if (stringBar) {
      // At η = ½ the longitudinal chain-rule terms vanish. Even transverse orders
      // have a nodal line there, while odd orders have alternating signs.
      for (let across = 0; across < transverseOrder; across += 2) {
        const sign = across % 4 === 0 ? 1 : -1;
        for (let along = 0; along < longitudinalOrder; along++) {
          const index = across * longitudinalOrder + along;
          shape[index] = sign * longitudinalSines[along];
          curvatureX[index] = -(longitudinalRates[along] ** 2) * shape[index];
        }
      }
      for (let across = 0; across < transverseOrder; across += 2) {
        for (let along = 0; along < longitudinalOrder; along++) {
          const first = across * longitudinalOrder + along;
          for (let otherAcross = 0; otherAcross <= across; otherAcross += 2) {
            const start = otherAcross * longitudinalOrder;
            const end = Math.min(first + 1, start + longitudinalOrder);
            for (let second = start; second < end; second++) {
              const offset = first * size + second;
              stiffness[offset] +=
                longitudinalWeight * barRigidity * curvatureX[first] * curvatureX[second];
              mass[offset] += longitudinalWeight * barLineMass * shape[first] * shape[second];
            }
          }
        }
      }
    }
  }
  if (ribs) {
    const lineMass = ribs.material.density * ribs.width * ribs.height;
    const longitudinalModulus =
      ribs.material.orthotropic?.longitudinalModulus ?? ribs.material.youngsModulus;
    const rigidity = (longitudinalModulus * ribs.width * ribs.height ** 3) / 12;
    for (const longitudinal of ribs.positions) {
      const width = computeHarpSoundboardWidth(parameters, longitudinal);
      for (const [row, transverse] of transverseRule.nodes.entries()) {
        evaluateHarpSoundboardBasis(parameters, longitudinal, transverse, shape);
        const weight = transverseRule.weights[row] * width;
        for (let across = 0; across < transverseOrder; across++) {
          // At fixed x, ∂²/∂y² = width⁻² ∂²/∂η².
          const curvatureScale = -(((across + 1) * Math.PI) ** 2) / width ** 2;
          for (let along = 0; along < longitudinalOrder; along++) {
            const index = across * longitudinalOrder + along;
            curvatureY[index] = curvatureScale * shape[index];
          }
        }
        for (let across = 0; across < transverseOrder; across++) {
          for (let along = 0; along < longitudinalOrder; along++) {
            const first = across * longitudinalOrder + along;
            const firstStiffness = weight * rigidity * curvatureY[first];
            const firstMass = weight * lineMass * shape[first];
            for (let otherAcross = across % 2; otherAcross <= across; otherAcross += 2) {
              const start = otherAcross * longitudinalOrder;
              const end = Math.min(first + 1, start + longitudinalOrder);
              for (let second = start; second < end; second++) {
                const offset = first * size + second;
                stiffness[offset] += firstStiffness * curvatureY[second];
                mass[offset] += firstMass * shape[second];
              }
            }
          }
        }
      }
    }
  }
  for (let first = 0; first < size; first++) {
    for (let second = 0; second < first; second++) {
      stiffness[second * size + first] = stiffness[first * size + second];
      mass[second * size + first] = mass[first * size + second];
    }
  }

  const modes = solveGeneralizedSymmetricEigenproblem(stiffness, mass, size);
  const angularFrequencies = modes.eigenvalues.map(Math.sqrt);
  return {...modes, angularFrequencies};
}
