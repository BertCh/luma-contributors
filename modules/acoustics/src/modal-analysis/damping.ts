// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialProperties} from './materials';

/** Modal loss conventions. Loss factor is dimensionless, mass proportional terms are in 1/s,
 * and stiffness proportional or quadratic terms are in seconds. */
export type DampingModel =
  | {kind: 'loss-factor'; lossFactor: number}
  | {
      kind: 'frequency-dependent-loss-factor';
      /** Reference frequency in Hz. */
      referenceFrequency: number;
      lossFactorAtReference: number;
      /** Power of the frequency ratio, dimensionless. */
      exponent: number;
    }
  | {kind: 'combined'; models: DampingModel[]}
  | {kind: 'rayleigh'; massProportional: number; stiffnessProportional: number}
  | {kind: 'decay-rate'; constantDecayRate: number; quadraticDecayCoefficient: number};

/** Computes dimensionless damping ratios in input frequency order (Hz), clamped to [0, 0.999]. */
export function computeDampingRatios(frequencies: Float64Array, model: DampingModel): Float64Array {
  const ratios = new Float64Array(frequencies.length);
  for (let modeIndex = 0; modeIndex < frequencies.length; modeIndex++) {
    const ratio = evaluateDampingRatio(frequencies[modeIndex], model);
    ratios[modeIndex] = Math.min(0.999, Math.max(0, ratio));
  }
  return ratios;
}

/** Sets the bar/beam structural loss law. Wood uses a square-root fit referenced to 1 kHz,
 * approximating the frequency-dependent losses described by Chaigne and Doutaut (1997). */
export function createBarMaterialDamping(material: MaterialProperties): DampingModel {
  if (/\b(rosewood|maple|spruce)\b/i.test(material.name)) {
    return {
      kind: 'frequency-dependent-loss-factor',
      referenceFrequency: 1000,
      lossFactorAtReference: material.lossFactor,
      exponent: 0.5
    };
  }
  return {kind: 'loss-factor', lossFactor: material.lossFactor};
}

function evaluateDampingRatio(frequency: number, model: DampingModel): number {
  const angularFrequency = 2 * Math.PI * frequency;
  switch (model.kind) {
    case 'loss-factor':
      return model.lossFactor / 2;
    case 'frequency-dependent-loss-factor':
      return model.lossFactorAtReference === 0
        ? 0
        : (model.lossFactorAtReference / 2) *
            (frequency / model.referenceFrequency) ** model.exponent;
    case 'rayleigh':
      return (
        divideByAngularFrequency(model.massProportional, angularFrequency) / 2 +
        (model.stiffnessProportional * angularFrequency) / 2
      );
    case 'decay-rate':
      return (
        divideByAngularFrequency(model.constantDecayRate, angularFrequency) +
        model.quadraticDecayCoefficient * angularFrequency
      );
    case 'combined': {
      let ratio = 0;
      for (const component of model.models) {
        ratio += evaluateDampingRatio(frequency, component);
      }
      return ratio;
    }
  }
}

/** Returns the time in seconds for the amplitude to fall by 60 dB at the given frequency (Hz)
 * and dimensionless damping ratio. An undamped or zero-frequency mode returns infinity. */
export function computeDecayTime60(frequency: number, dampingRatio: number): number {
  return Math.log(1000) / (2 * Math.PI * frequency * dampingRatio);
}

function divideByAngularFrequency(coefficient: number, angularFrequency: number): number {
  return coefficient === 0 ? 0 : coefficient / angularFrequency;
}
