// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Elastic properties of the spherical mallet tip and effective moving mass. */
export interface MalletProperties {
  /** Human-readable mallet name. */
  name: string;
  /** Effective moving mass in kilograms. */
  mass: number;
  /** Radius of the spherical tip in metres. */
  radius: number;
  /** Effective Young's modulus of the tip in pascals. */
  youngsModulus: number;
  /** Dimensionless Poisson ratio of the tip. */
  poissonRatio: number;
  /** Hunt–Crossley hysteresis coefficient in seconds per metre. Defaults to zero (elastic). */
  hysteresisDamping?: number;
}

/** Approximate mallet properties for Hertz contact. Masses and radii are representative head values. */
export const MALLETS = Object.freeze({
  // Rubber stiffness is in the MPa range (Gent, On the Relation between Indentation Hardness and
  // Young's Modulus). Use near-incompressible rubber and representative hard/soft compounds.
  'rubber-hard': Object.freeze({
    name: 'Hard rubber',
    mass: 0.025,
    radius: 0.014,
    youngsModulus: 3e7,
    poissonRatio: 0.49
  }),
  'rubber-soft': Object.freeze({
    name: 'Soft rubber',
    mass: 0.025,
    radius: 0.016,
    youngsModulus: 5e6,
    poissonRatio: 0.49
  }),
  // Yamaha's marimba mallet guide describes yarn wrapping over rubber. For yarn and timpani
  // felt, use effective contact moduli for the compressed wraps, not bulk fibre moduli.
  yarn: Object.freeze({
    name: 'Yarn-wrapped',
    mass: 0.025,
    radius: 0.017,
    youngsModulus: 1.5e6,
    poissonRatio: 0.3
  }),
  'felt-timpani': Object.freeze({
    name: 'Timpani felt',
    mass: 0.018,
    radius: 0.017,
    youngsModulus: 1e6,
    poissonRatio: 0.3
  }),
  // Brass elastic constants agree with the structural brass preset. Radius describes the
  // rounded striking face and mass the moving portion of the hammer.
  'brass-hammer': Object.freeze({
    name: 'Brass hammer',
    mass: 0.065,
    radius: 0.018,
    youngsModulus: 1e11,
    poissonRatio: 0.34
  })
} satisfies Record<string, Readonly<MalletProperties>>);

/** Parameters for normal impact of a spherical mallet on an elastic surface. */
export interface HertzianContactOptions {
  /** Spherical mallet properties in SI units. */
  mallet: MalletProperties;
  /** Surface Young's modulus in pascals. */
  surfaceYoungsModulus: number;
  /** Dimensionless surface Poisson ratio. */
  surfacePoissonRatio: number;
  /** Normal approach speed in metres per second. Zero gives no contact pulse. */
  impactVelocity: number;
  /** Convex spherical surface radius in metres. Omit for a flat surface. */
  surfaceCurvatureRadius?: number;
  /** Effective target mass at the strike point in kilograms. Omit for a rigid target. */
  effectiveTargetMass?: number;
}

/** Elastic Hertz contact and its half-sine force approximation in SI units. */
export interface HertzianContact {
  /** Hertz stiffness K in N/m⁽³⁄²⁾. */
  contactStiffness: number;
  /** Maximum normal compression in metres. */
  maximumCompression: number;
  /** Full contact duration in seconds. */
  contactDuration: number;
  /** Maximum force of the nonlinear Hertz collision in newtons. */
  peakForce: number;
  /** Peak of the impulse-matched half-sine in newtons. */
  halfSinePeakForce: number;
  /** Elastic momentum transfer in newton seconds, twice the reduced mass times approach speed. */
  impulse: number;
}

/**
 * Computes elastic Hertz impact with small local deformation. The duration factor is
 * (4/5) B(2/5, 1/2) from the energy integral for loading and unloading a Hertz spring.
 */
export function computeHertzianContact(options: HertzianContactOptions): HertzianContact {
  const {
    mallet,
    surfaceYoungsModulus,
    surfacePoissonRatio,
    impactVelocity,
    surfaceCurvatureRadius,
    effectiveTargetMass = Infinity
  } = options;
  const reducedMass = 1 / (1 / mallet.mass + 1 / effectiveTargetMass);
  const effectiveRadius =
    surfaceCurvatureRadius === undefined
      ? mallet.radius
      : 1 / (1 / mallet.radius + 1 / surfaceCurvatureRadius);
  const compliance =
    (1 - mallet.poissonRatio ** 2) / mallet.youngsModulus +
    (1 - surfacePoissonRatio ** 2) / surfaceYoungsModulus;
  const contactStiffness = ((4 / 3) * Math.sqrt(effectiveRadius)) / compliance;
  const maximumCompression =
    ((5 * reducedMass * impactVelocity ** 2) / (4 * contactStiffness)) ** 0.4;
  const contactDuration =
    impactVelocity === 0 ? 0 : (2.943275184589 * maximumCompression) / impactVelocity;
  const peakForce = contactStiffness * maximumCompression ** 1.5;
  const impulse = 2 * reducedMass * impactVelocity;
  const halfSinePeakForce = contactDuration === 0 ? 0 : (Math.PI * impulse) / (2 * contactDuration);
  return {
    contactStiffness,
    maximumCompression,
    contactDuration,
    peakForce,
    halfSinePeakForce,
    impulse
  };
}

/**
 * Evaluates the standard half-sine approximation to the Hertz force in newtons at time in
 * seconds since onset. Its first spectral null is at 1.5/contactDuration Hz, so shorter
 * contacts transmit more high-frequency energy.
 */
export function computeContactForce(
  contact: Pick<HertzianContact, 'contactDuration' | 'peakForce'> &
    Partial<Pick<HertzianContact, 'halfSinePeakForce'>>,
  time: number
): number {
  return time >= 0 && time < contact.contactDuration
    ? (contact.halfSinePeakForce ?? contact.peakForce) *
        Math.sin((Math.PI * time) / contact.contactDuration)
    : 0;
}

/**
 * Estimates the dimensionless rigid-target restitution for a near-elastic impact.
 * Hunt and Crossley (1975), doi:10.1115/1.3423596, give e ≈ 1 − (2/3)λv to first order
 * in λv. Pass hysteresis damping in seconds per metre and approach speed in metres per
 * second. The approximation is valid for λv ≪ 1.
 */
export function computeImpliedRestitution(
  hysteresisDamping: number,
  impactVelocity: number
): number {
  return 1 - (2 / 3) * hysteresisDamping * impactVelocity;
}
