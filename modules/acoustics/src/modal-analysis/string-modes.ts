// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DampingModel} from './damping';
import type {MaterialProperties} from './materials';
import type {ModalModel, Vector3Tuple} from './modal-model';
import {
  createAxisVertices,
  createSampledModalModel,
  validateModeCount,
  validatePositiveParameter
} from './modal-sampling';

const DEFAULT_STRING_DAMPING: DampingModel = {
  kind: 'decay-rate',
  constantDecayRate: 0.5,
  quadraticDecayCoefficient: 2e-7
};

/** Pinned string along +x, vibrating in one transverse plane. */
export interface StringModalOptions {
  /** Length in metres. */
  length: number;
  /** Axial tension in newtons. */
  tension: number;
  /** Mass per unit length in kg/m. Supersedes density and cross-sectional area for mass. */
  linearDensity?: number;
  /** Solid circular core diameter in metres. */
  diameter?: number;
  /** Volumetric density in kg/m³. Defaults to the material density when supplied. */
  density?: number;
  /** Young's modulus in Pa. Defaults to the material modulus and enables bending stiffness with diameter. */
  youngsModulus?: number;
  /** Maximum number of partials to include, starting at the fundamental. Defaults to 32. */
  modeCount?: number;
  /** Inclusive upper frequency limit in Hz. */
  maximumFrequency?: number;
  /** Default is material loss or a steel-string decay law with b₁ = 0.5 s⁻¹ and b₂ = 2 × 10⁻⁷ s. */
  damping?: DampingModel;
  /** Packed xyz samples in metres. The x coordinate is evaluated; defaults to 64 axial samples. */
  vertexPositions?: Float32Array;
  /** Unit direction for the displacement, defaulting to +z. */
  displacementDirection?: Vector3Tuple;
  /** Optional source of structural properties and loss factor. */
  material?: MaterialProperties;
  /** Optional name for the resulting model. */
  label?: string;
}

/** Computes dimensionless pinned-string inharmonicity B from length, tension and core stiffness. */
export function computeStringInharmonicity(options: StringModalOptions): number {
  return computeStringBendingTerm(options) / (options.tension * options.length ** 2);
}

/** Computes the ascending pinned-string partial frequencies in Hz. */
export function computeStringFrequencies(options: StringModalOptions): Float64Array {
  const {length, tension, modeCount = 32, maximumFrequency = Infinity} = options;
  validateModeCount(modeCount);
  validatePositiveParameter(length, 'length');
  validatePositiveParameter(tension, 'tension');
  const fundamentalScale = Math.sqrt(tension / resolveLinearDensity(options)) / (2 * length);
  const inharmonicity = computeStringInharmonicity(options);
  const frequencies: number[] = [];
  for (let partial = 1; partial <= modeCount; partial++) {
    const frequency = partial * fundamentalScale * Math.sqrt(1 + inharmonicity * partial ** 2);
    if (frequency > maximumFrequency) {
      break;
    }
    frequencies.push(frequency);
  }
  return Float64Array.from(frequencies);
}

/** Samples mass-normalized pinned-string displacement (kg⁻¹ᐟ²). The weights give the
 * transverse bridge-force magnitude |T·φ′(L) − EI·φ‴(L)| per unit modal displacement.
 * Use a mechanical bridge and body response to turn this force into pressure. */
export function createStringModalModel(options: StringModalOptions): ModalModel {
  const {length, tension, material, label, displacementDirection} = options;
  const frequencies = computeStringFrequencies(options);
  const normalization = Math.sqrt(2 / (resolveLinearDensity(options) * length));
  const waveNumberScale = Math.PI / length;
  const bendingTension = computeStringBendingTerm(options) / length ** 2;
  const radiationWeights = new Float64Array(frequencies.length);
  for (let modeIndex = 0; modeIndex < frequencies.length; modeIndex++) {
    const partial = modeIndex + 1;
    const waveNumber = waveNumberScale * partial;
    // For a pinned sine shape φ‴ = −k²φ′. The tension and bending shear add.
    radiationWeights[modeIndex] =
      normalization * waveNumber * (tension + bendingTension * partial ** 2);
  }
  return createSampledModalModel({
    frequencies,
    vertexPositions: options.vertexPositions ?? createAxisVertices(length),
    evaluateMode: (modeIndex, x) => normalization * Math.sin((modeIndex + 1) * waveNumberScale * x),
    direction: displacementDirection,
    radiationWeights,
    radiationWeightUnits: 'newton-per-modal-displacement',
    damping:
      options.damping ??
      (material ? {kind: 'loss-factor', lossFactor: material.lossFactor} : DEFAULT_STRING_DAMPING),
    material,
    label
  });
}

/** Solves for positive tension in newtons that gives the requested first partial in Hz. */
export function solveStringTensionForFrequency(
  options: Omit<StringModalOptions, 'tension'> & {frequency: number}
): number {
  const {length, frequency} = options;
  validatePositiveParameter(length, 'length');
  validatePositiveParameter(frequency, 'frequency');
  const idealTension = resolveLinearDensity(options) * (2 * length * frequency) ** 2;
  const bendingTension = computeStringBendingTerm(options) / length ** 2;
  if (bendingTension === 0) {
    return idealTension;
  }
  const target = idealTension - bendingTension;
  if (target <= 0) {
    throw new RangeError('frequency must exceed the first partial of the untensioned stiff string');
  }

  // Bisect the squared-frequency residual in tension units. Subtract the bending
  // contribution from the target first to retain precision near the untensioned limit.
  let lower = 0;
  let upper = idealTension;
  while (upper - lower > upper * 1e-13) {
    const middle = lower + (upper - lower) / 2;
    const residual = middle - target;
    if (residual === 0 || middle === lower || middle === upper) {
      return middle;
    }
    if (residual > 0) {
      upper = middle;
    } else {
      lower = middle;
    }
  }
  return lower + (upper - lower) / 2;
}

/** Solves for the length in metres that gives the requested first partial in Hz. */
export function solveStringLengthForFrequency(
  options: Omit<StringModalOptions, 'length'> & {frequency: number}
): number {
  const {tension, frequency} = options;
  validatePositiveParameter(tension, 'tension');
  validatePositiveParameter(frequency, 'frequency');
  const linearDensity = resolveLinearDensity(options);
  // f² L⁴ - (T / (4μ)) L² - π²EI / (4μ) = 0.
  const tensionLengthSquared = tension / (4 * linearDensity * frequency ** 2);
  const bendingLengthSquared =
    Math.sqrt(computeStringBendingTerm(options) / linearDensity) / frequency;
  return Math.sqrt(
    (tensionLengthSquared + Math.hypot(tensionLengthSquared, bendingLengthSquared)) / 2
  );
}

function resolveLinearDensity(
  options: Pick<StringModalOptions, 'linearDensity' | 'diameter' | 'density' | 'material'>
): number {
  const density = options.density ?? options.material?.density ?? 0;
  const linearDensity =
    options.linearDensity ?? (density * Math.PI * (options.diameter ?? 0) ** 2) / 4;
  validatePositiveParameter(linearDensity, 'linearDensity (or density times cross-sectional area)');
  return linearDensity;
}

function computeStringBendingTerm(
  options: Pick<StringModalOptions, 'youngsModulus' | 'diameter' | 'material'>
): number {
  const youngsModulus = options.youngsModulus ?? options.material?.youngsModulus ?? 0;
  return (Math.PI ** 3 * youngsModulus * (options.diameter ?? 0) ** 4) / 64;
}
