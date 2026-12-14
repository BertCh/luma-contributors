// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from './modal-model';

/** Principal elastic constants in wood's longitudinal, radial and tangential directions.
 * Moduli are in pascals. A Poisson ratio νij is transverse strain in j under loading in i,
 * with the sign reversed. Reciprocal ratios are implied by symmetry. */
export interface OrthotropicElasticity {
  longitudinalModulus: number;
  radialModulus: number;
  tangentialModulus: number;
  longitudinalRadialShearModulus: number;
  longitudinalTangentialShearModulus: number;
  radialTangentialShearModulus: number;
  longitudinalRadialPoissonRatio: number;
  longitudinalTangentialPoissonRatio: number;
  radialTangentialPoissonRatio: number;
}

/** Directions in mesh coordinates. The radial direction is orthogonalized against
 * the grain, and their cross product defines the tangential axis. */
export interface MaterialFrame {
  grainDirection: Vector3Tuple;
  radialDirection: Vector3Tuple;
}

/** Material parameters for structural vibration. */
export interface MaterialProperties {
  /** Human-readable material name. */
  name: string;
  /** Mass density in kilograms per cubic metre. */
  density: number;
  /** Young's modulus in pascals. */
  youngsModulus: number;
  /** Beam shear modulus in pascals. Defaults to the isotropic E / (2(1 + ν)). */
  shearModulus?: number;
  /** Dimensionless Poisson ratio. */
  poissonRatio: number;
  /** Elastic constants for solid FEM. The scalar E and ν remain available to
   * isotropic models, which do not use this tensor. */
  orthotropic?: OrthotropicElasticity;
  /** Dimensionless structural loss factor η. The damping ratio is approximately η/2. */
  lossFactor: number;
}

/** Keys for the material presets. */
export type MaterialName =
  | 'wood-rosewood'
  | 'maple'
  | 'spruce'
  | 'steel'
  | 'brass'
  | 'aluminium'
  | 'glass'
  | 'bronze-bell';

/** Approximate structural material presets. Wood values are along-grain, isotropic approximations. */
export const MATERIALS: Readonly<Record<MaterialName, Readonly<MaterialProperties>>> =
  Object.freeze({
    'wood-rosewood': Object.freeze({
      name: 'Rosewood',
      density: 1100,
      youngsModulus: 2.0e10,
      poissonRatio: 0.3,
      lossFactor: 0.01
    }),
    maple: Object.freeze({
      name: 'Maple',
      density: 705,
      youngsModulus: 1.26e10,
      poissonRatio: 0.35,
      lossFactor: 0.012
    }),
    spruce: Object.freeze({
      name: 'Spruce',
      density: 450,
      youngsModulus: 1.1e10,
      poissonRatio: 0.37,
      lossFactor: 0.008
    }),
    steel: Object.freeze({
      name: 'Steel',
      density: 7850,
      youngsModulus: 2.0e11,
      poissonRatio: 0.29,
      lossFactor: 0.0002
    }),
    brass: Object.freeze({
      name: 'Brass',
      density: 8500,
      youngsModulus: 1.0e11,
      poissonRatio: 0.34,
      lossFactor: 0.0005
    }),
    aluminium: Object.freeze({
      name: 'Aluminium',
      density: 2700,
      youngsModulus: 6.9e10,
      poissonRatio: 0.33,
      lossFactor: 0.0003
    }),
    glass: Object.freeze({
      name: 'Glass',
      density: 2500,
      youngsModulus: 6.4e10,
      poissonRatio: 0.23,
      lossFactor: 0.001
    }),
    'bronze-bell': Object.freeze({
      name: 'Bell bronze',
      density: 8600,
      youngsModulus: 1.05e11,
      poissonRatio: 0.34,
      lossFactor: 0.0002
    })
  });

// USDA FPL-GTR-282 (2021), Tables 5–1, 5–2 (ratios at about 12% moisture),
// and Table 5–3 (longitudinal bending modulus). Sitka and sugar maple are
// North American proxies for Norway spruce and European maple tonewoods.
// Representative stock densities of 425 and 630 kg/m³ are within measured
// Norway spruce and sycamore ranges (doi:10.1111/j.1469-8137.2008.02524.x).
export const VIOLIN_SPRUCE: Readonly<MaterialProperties> = Object.freeze({
  ...MATERIALS.spruce,
  name: 'Sitka spruce',
  density: 425,
  orthotropic: Object.freeze({
    longitudinalModulus: 11e9,
    radialModulus: 0.078 * 11e9,
    tangentialModulus: 0.043 * 11e9,
    longitudinalRadialShearModulus: 0.064 * 11e9,
    longitudinalTangentialShearModulus: 0.061 * 11e9,
    radialTangentialShearModulus: 0.003 * 11e9,
    longitudinalRadialPoissonRatio: 0.372,
    longitudinalTangentialPoissonRatio: 0.467,
    radialTangentialPoissonRatio: 0.435
  })
});

const MAPLE_LONGITUDINAL_MODULUS = 12.6e9;
export const VIOLIN_MAPLE: Readonly<MaterialProperties> = Object.freeze({
  ...MATERIALS.maple,
  name: 'Sugar maple',
  density: 630,
  orthotropic: Object.freeze({
    longitudinalModulus: MAPLE_LONGITUDINAL_MODULUS,
    radialModulus: 0.132 * MAPLE_LONGITUDINAL_MODULUS,
    tangentialModulus: 0.065 * MAPLE_LONGITUDINAL_MODULUS,
    longitudinalRadialShearModulus: 0.111 * MAPLE_LONGITUDINAL_MODULUS,
    longitudinalTangentialShearModulus: 0.063 * MAPLE_LONGITUDINAL_MODULUS,
    // Table 5–1 omits sugar maple G_RT. Tippner et al. (2023) use
    // G_RT/E_L = 0.02 for this species (doi:10.1080/17480272.2022.2071166).
    radialTangentialShearModulus: 0.02 * MAPLE_LONGITUDINAL_MODULUS,
    longitudinalRadialPoissonRatio: 0.424,
    longitudinalTangentialPoissonRatio: 0.476,
    radialTangentialPoissonRatio: 0.774
  })
});
