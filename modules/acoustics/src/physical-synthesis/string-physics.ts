// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MATERIALS} from '../modal-analysis/materials';

/** Parameters of a tensioned string with a solid circular core. */
export interface StringPhysicalProperties {
  /** Vibrating length in metres. */
  length: number;
  /** Longitudinal tension in newtons. */
  tension: number;
  /** Total mass per unit length in kilograms per metre, including any winding. */
  linearDensity: number;
  /** Load-bearing core diameter in metres. */
  diameter: number;
  /** Young's modulus of the core in pascals. Use zero for an ideal flexible string. */
  youngsModulus: number;
  /** Frequency-independent amplitude decay rate b₁ in inverse seconds. */
  frequencyIndependentDecayRate: number;
  /** Quadratic amplitude decay coefficient b₃ in seconds, for frequency expressed in hertz. */
  frequencyDependentDecayCoefficient: number;
}

/** Supported string core materials. */
export type StringMaterialName = 'steel' | 'nylon' | 'gut';

/** Solid material density (kg/m³), stiffness (Pa), and nominal decay constants (1/s and s). */
export interface StringMaterialProperties {
  density: number;
  youngsModulus: number;
  frequencyIndependentDecayRate: number;
  frequencyDependentDecayCoefficient: number;
}

/**
 * Representative steel, nylon and gut string presets. Steel uses the structural material
 * constants. Nylon and gut use rounded density and dynamic bending moduli from the ranges
 * reported by Lynch-Aird & Woodhouse (2017, 2018). The decay constants are synthesis defaults
 * inspired by the Chaigne–Askenfelt loss model. The actual values depend on gauge, tension,
 * mounting, and the instrument's soundboard.
 */
export const STRING_MATERIALS: Readonly<
  Record<StringMaterialName, Readonly<StringMaterialProperties>>
> = Object.freeze({
  steel: Object.freeze({
    density: MATERIALS.steel.density,
    youngsModulus: MATERIALS.steel.youngsModulus,
    frequencyIndependentDecayRate: 1.5,
    frequencyDependentDecayCoefficient: 1e-7
  }),
  nylon: Object.freeze({
    density: 1150,
    youngsModulus: 3e9,
    frequencyIndependentDecayRate: 4,
    frequencyDependentDecayCoefficient: 4e-7
  }),
  gut: Object.freeze({
    density: 1300,
    youngsModulus: 5e9,
    frequencyIndependentDecayRate: 3,
    frequencyDependentDecayCoefficient: 3e-7
  })
});

/** Computes the ideal flexible-string fundamental (Hz) from length (m), tension (N) and mass (kg/m). */
export function computeStringFundamental(
  length: number,
  tension: number,
  linearDensity: number
): number {
  return Math.sqrt(tension / linearDensity) / (2 * length);
}

/** Computes dimensionless stiffness B = π²EI/(TL²), using I = πd⁴/64 for a solid circular core. */
export function computeStiffStringInharmonicity(properties: StringPhysicalProperties): number {
  const {length, tension, diameter, youngsModulus} = properties;
  return (Math.PI ** 3 * youngsModulus * diameter ** 4) / (64 * tension * length ** 2);
}

/** Computes the pinned stiff string's nth partial (Hz) from the flexible fundamental (Hz) and B. */
export function computeStringPartialFrequency(
  fundamental: number,
  inharmonicity: number,
  partial: number
): number {
  return partial * fundamental * Math.sqrt(1 + inharmonicity * partial ** 2);
}

/** Computes mass per unit length (kg/m) from a solid string's diameter (m) and density (kg/m³). */
export function computeLinearDensity(diameter: number, density: number): number {
  return (Math.PI / 4) * diameter ** 2 * density;
}

/** Solves tension (N) for an ideal flexible string at the given frequency (Hz), length (m) and mass (kg/m). */
export function solveStringTension(
  frequency: number,
  length: number,
  linearDensity: number
): number {
  return linearDensity * (2 * length * frequency) ** 2;
}

/** Computes transverse wave impedance (N·s/m) from string tension (N) and linear density (kg/m). */
export function computeWaveImpedance(tension: number, linearDensity: number): number {
  return Math.sqrt(tension * linearDensity);
}

/**
 * Computes the amplitude decay rate σ(f) = b₁ + b₃ f² (1/s), with frequency f in Hz.
 * The Chaigne–Askenfelt / Valette approximation lumps air drag and other broadband losses
 * into b₁ and the increasing loss from internal friction into b₃. Any 2π conversion from
 * coefficients defined using angular frequency is absorbed into b₃.
 */
export function computePartialDecayRate(
  properties: StringPhysicalProperties,
  frequency: number
): number {
  return (
    properties.frequencyIndependentDecayRate +
    properties.frequencyDependentDecayCoefficient * frequency ** 2
  );
}

/** Returns the time (s) for a partial at frequency (Hz) to fall by 60 dB, ln(1000)/σ(f). */
export function computePartialDecayTime(
  properties: StringPhysicalProperties,
  frequency: number
): number {
  return Math.log(1000) / computePartialDecayRate(properties, frequency);
}

/** Inputs for a solid string with length and diameter in metres and a target frequency (Hz) or tension (N). */
export type StringPhysicalOptions = {
  length: number;
  diameter: number;
  material: StringMaterialName;
} & ({tension: number; frequency?: number} | {tension?: undefined; frequency: number});

/** Applies the material defaults and solves for tension (N) when only a flexible frequency (Hz) is supplied. */
export function createStringPhysicalProperties(
  options: StringPhysicalOptions
): StringPhysicalProperties {
  const {length, diameter} = options;
  const {density, ...material} = STRING_MATERIALS[options.material];
  const linearDensity = computeLinearDensity(diameter, density);
  const tension = options.tension ?? solveStringTension(options.frequency, length, linearDensity);
  if (
    !(length > 0 && diameter > 0 && tension > 0) ||
    !Number.isFinite(length) ||
    !Number.isFinite(diameter) ||
    !Number.isFinite(tension) ||
    !(linearDensity > 0) ||
    !Number.isFinite(linearDensity)
  ) {
    throw new RangeError(
      'String length, diameter, linear density and tension must be positive and finite'
    );
  }
  return {length, diameter, tension, linearDensity, ...material};
}
