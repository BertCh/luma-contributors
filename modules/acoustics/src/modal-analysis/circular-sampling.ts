// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {DampingModel} from './damping';
import type {MaterialProperties} from './materials';
import type {ModalModel} from './modal-model';
import {createPolarVertices, createSampledModalModel, createUnitQuadrature} from './modal-sampling';
import {
  computeModalMultipoleMoments,
  computeRadiationDampingRatios,
  computeRadiationWeightsFromSurface
} from './radiation';

/** One circular eigenpair before angular degeneracy, with frequency in Hz and dimensionless root. */
export interface CircularMode {
  frequency: number;
  root: number;
  circularOrder: number;
  radialOrder: number;
}

/** One angular basis function, using the sine or cosine of the circular order times azimuth. */
export interface AngularMode {
  mode: CircularMode;
  sine: boolean;
}

/** Selects modes by ascending Hz, with ties ordered by circular order, radial order and cosine first. */
export function selectCircularModes(
  candidates: CircularMode[],
  modeCount: number,
  maximumFrequency: number,
  includeDegenerateModes: boolean
): AngularMode[] {
  candidates.sort(
    (first, second) =>
      first.frequency - second.frequency ||
      first.circularOrder - second.circularOrder ||
      first.radialOrder - second.radialOrder
  );
  const modes: AngularMode[] = [];
  for (const mode of candidates) {
    if (modes.length >= modeCount || mode.frequency > maximumFrequency) {
      break;
    }
    modes.push({mode, sine: false});
    if (includeDegenerateModes && mode.circularOrder > 0 && modes.length < modeCount) {
      modes.push({mode, sine: true});
    }
  }
  return modes;
}

/** Collects frequencies in Hz and corresponding dimensionless circular and radial orders. */
export function createCircularFrequencyArrays(modes: AngularMode[]): {
  frequencies: Float64Array;
  circularOrders: Uint32Array;
  radialOrders: Uint32Array;
} {
  return {
    frequencies: Float64Array.from(modes, ({mode}) => mode.frequency),
    circularOrders: Uint32Array.from(modes, ({mode}) => mode.circularOrder),
    radialOrders: Uint32Array.from(modes, ({mode}) => mode.radialOrder)
  };
}

/** Samples a kg⁻¹ᐟ² circular basis at xyz vertices in metres, with independent polar radiation quadrature. */
export function createCircularSampledModel(input: {
  modes: AngularMode[];
  radius: number;
  evaluateRadial: (mode: CircularMode, fraction: number) => number;
  vertexPositions?: Float32Array;
  damping: DampingModel;
  /** Adds compact-source radiation damping to the structural damping ratios. */
  includeRadiationDamping: boolean;
  material?: MaterialProperties;
  label?: string;
}): ModalModel {
  const {modes, radius, evaluateRadial, damping, material, label} = input;
  const frequencies = Float64Array.from(modes, ({mode}) => mode.frequency);
  const surface = {frequencies, ...sampleCircularModes(modes, radius, evaluateRadial)};
  const moments = computeModalMultipoleMoments(surface);
  const model = createSampledModalModel({
    frequencies,
    vertexPositions: input.vertexPositions ?? createPolarVertices(radius),
    evaluateMode: (modeIndex, x, y) => {
      const entry = modes[modeIndex];
      return (
        evaluateRadial(entry.mode, Math.hypot(x, y) / radius) *
        evaluateAngular(entry, Math.atan2(y, x))
      );
    },
    radiationWeights: computeRadiationWeightsFromSurface(surface, {}, moments),
    damping,
    material,
    label
  });
  if (input.includeRadiationDamping) {
    addRadiationDamping(
      model.dampingRatios,
      computeRadiationDampingRatios({...moments, frequencies})
    );
  }
  return model;
}

/** Samples circular shapes with Gauss radial weights and uniform azimuthal weights. */
export function sampleCircularModes(
  modes: AngularMode[],
  radius: number,
  evaluateRadial: (mode: CircularMode, fraction: number, modeIndex: number) => number,
  maximumAcousticPhase = 0
) {
  // Reserve additional samples for the propagation phase across the head.
  const phaseOrder = Math.ceil(maximumAcousticPhase);
  const modeCount = modes.length;
  const radialCount = modes.reduce(
    (count, {mode}) => Math.max(count, Math.ceil(mode.root + maximumAcousticPhase / 2) + 8),
    32
  );
  const angularCount = modes.reduce(
    (count, {mode}) => Math.max(count, 2 * (mode.circularOrder + phaseOrder) + 4),
    32
  );
  const {nodes, weights} = createUnitQuadrature(radialCount);
  const samplePositions = new Float64Array(3 * radialCount * angularCount);
  const sampleAreas = new Float64Array(radialCount * angularCount);
  const sampleShapes = new Float64Array(sampleAreas.length * modeCount);
  const radialShapes = new Float64Array(modeCount);
  const angularShapes = new Float64Array(angularCount * modeCount);
  const angularStep = (2 * Math.PI) / angularCount;

  for (let angleIndex = 0; angleIndex < angularCount; angleIndex++) {
    const angle = angleIndex * angularStep;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      angularShapes[angleIndex * modeCount + modeIndex] = evaluateAngular(modes[modeIndex], angle);
    }
  }
  for (let radialIndex = 0; radialIndex < radialCount; radialIndex++) {
    const fraction = nodes[radialIndex];
    const sampleRadius = radius * fraction;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      radialShapes[modeIndex] = evaluateRadial(modes[modeIndex].mode, fraction, modeIndex);
    }
    for (let angleIndex = 0; angleIndex < angularCount; angleIndex++) {
      const angle = angleIndex * angularStep;
      const sampleIndex = radialIndex * angularCount + angleIndex;
      samplePositions[3 * sampleIndex] = sampleRadius * Math.cos(angle);
      samplePositions[3 * sampleIndex + 1] = sampleRadius * Math.sin(angle);
      sampleAreas[sampleIndex] = radius * sampleRadius * weights[radialIndex] * angularStep;
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        sampleShapes[sampleIndex * modeCount + modeIndex] =
          radialShapes[modeIndex] * angularShapes[angleIndex * modeCount + modeIndex];
      }
    }
  }

  return {modeShapes: sampleShapes, modeCount, samplePositions, sampleAreas};
}

/** Adds radiation damping ratios in place, keeping each total below one. */
export function addRadiationDamping(
  dampingRatios: Float64Array,
  radiationRatios: Float64Array
): void {
  for (let modeIndex = 0; modeIndex < dampingRatios.length; modeIndex++) {
    dampingRatios[modeIndex] = Math.min(
      0.999,
      dampingRatios[modeIndex] + radiationRatios[modeIndex]
    );
  }
}

/** Returns the dimensionless squared norm of the angular basis on [0, 2π]. */
export function computeAngularNorm(circularOrder: number): number {
  return circularOrder === 0 ? 2 * Math.PI : Math.PI;
}

function evaluateAngular(entry: AngularMode, angle: number): number {
  const argument = entry.mode.circularOrder * angle;
  return entry.sine ? Math.sin(argument) : Math.cos(argument);
}
