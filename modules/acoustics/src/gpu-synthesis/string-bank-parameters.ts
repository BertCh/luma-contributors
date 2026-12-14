// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {PianoHammerProperties} from '../physical-synthesis/piano-string';
import type {StringPhysicalProperties} from '../physical-synthesis/string-physics';
import {SYNTHESIS_BLOCK_FRAMES, SYNTHESIS_SAMPLE_RATE} from './gpu-synthesis-types';

/** A physical string with optional per-string power-law contact and grid resolution. */
export type StiffStringProperties = Omit<StringPhysicalProperties, 'diameter'> &
  (
    | {
        /** Load-bearing core diameter in metres. */
        diameter: number;
        /** Optional cross-sectional second moment in m⁴. Defaults to π × diameter⁴ / 64. */
        secondMomentOfArea?: number;
      }
    | {
        /** Core diameter in metres may be omitted when the second moment is supplied. */
        diameter?: number;
        /** Cross-sectional second moment in m⁴. */
        secondMomentOfArea: number;
      }
  ) & {
    /** Grid intervals. Omit for the finest grid permitted by the explicit stability bound. */
    intervals?: number;
    /** Optional effective hammer mass (kg), contact stiffness (N/mᵖ) and exponent p. */
    hammer?: PianoHammerProperties;
  };

/** Physical inputs shared by the GPU parameter packer and the CPU twin. */
export interface StiffStringBankOptions {
  /** Physical properties in element order. Plain StringPhysicalProperties are accepted. */
  strings: readonly StiffStringProperties[];
  /** Samples per block. Defaults to 512. */
  blockFrames?: number;
  /** Samples per second. Defaults to 48,000. */
  sampleRate?: number;
  /** Simultaneous dynamic contacts per string. Defaults to one if any string has a hammer. */
  hammerCapacityPerString?: number;
}

/** Packed string layout. Each element has two planes followed by any hammer slots. */
export interface StiffStringBankLayout {
  /** Number of strings. */
  elementCount: number;
  /** Frames per block. */
  blockFrames: number;
  /** Sample rate in Hz. */
  sampleRate: number;
  /** Float32 values in each displacement plane (metres), padded to the largest string. */
  stateStride: number;
  /** Dynamic contact slots per string. */
  hammerCapacityPerString: number;
}

/** Float32 parameter words per string, in the order consumed by the kernel. @internal */
export const STRING_PARAMETER_FLOATS = 12;
/** Float32s per contact: point in grid intervals (0 inactive), displacement in m, velocity in m/s, and last force in N. */
export const STRING_HAMMER_STATE_FLOATS = 4;

// Leave four float32 steps below one before rounding the individual stencil coefficients.
const STABILITY_LIMIT = 1 - 2 ** -22;

/** Returns the size in float32 values of the caller-owned string state. */
export function getStiffStringDisplacementLength(layout: StiffStringBankLayout): number {
  return (
    layout.elementCount *
    (2 * layout.stateStride + STRING_HAMMER_STATE_FLOATS * layout.hammerCapacityPerString)
  );
}

/** Coefficients in N/m for the pinned string's static finite-difference operator. @internal */
export type StiffStringStaticModel = Pick<
  ReturnType<typeof createStiffStringBankParameters>['models'][number],
  'intervals' | 'tensionScale' | 'bendingScale'
>;

/**
 * Solves the pinned static operator for a point force in N at normalized position [0, 1].
 * With A the negative second difference on interior points, the stiffness is
 * A (T/h I + EI/h³ A). The inverse of A gives the nodal triangle, equivalent to linearly
 * distributing an off-grid force to the neighboring nodes. A tridiagonal solve then applies
 * the tension and bending terms. The output is displacement in metres, including the pins.
 * @internal
 */
export function createReleasedPluckShape(
  {intervals, tensionScale, bendingScale}: StiffStringStaticModel,
  position: number,
  force: number
): Float32Array<ArrayBuffer> {
  const positionInIntervals = position * intervals;
  const diagonal = tensionScale + 2 * bendingScale;
  const ratios = new Float64Array(intervals);
  const solution = new Float64Array(intervals + 1);
  for (let point = 1; point < intervals; point++) {
    const pivot = diagonal - bendingScale * ratios[point - 1];
    const triangle =
      (Math.min(point, positionInIntervals) * (intervals - Math.max(point, positionInIntervals))) /
      intervals;
    ratios[point] = bendingScale / pivot;
    solution[point] = (force * triangle + bendingScale * solution[point - 1]) / pivot;
  }
  const shape = new Float32Array(intervals + 1);
  for (let point = intervals - 1; point > 0; point--) {
    const displacement = solution[point] + ratios[point] * solution[point + 1];
    solution[point] = displacement;
    shape[point] = displacement;
  }
  return shape;
}

/**
 * Packs coefficients for Bilbao's simply supported explicit scheme. With k = 1/sampleRate,
 * c² = T/μ and κ² = EI/μ, the grid spacing is L/floor(L/h_min), where
 * h_min² = (a + sqrt(a² + 16κ²k²/s))/2, a = (c²k² + 4σ₁k)/s, and s = 1 − 2⁻²²
 * reserves a float32 rounding margin in the stability inequality. A coarser grid is optional.
 *
 * A mode of wavenumber q loses amplitude at σ₀ + σ₁q² in the PDE. Set σ₀ = b₁ and
 * σ₁ = b₃c²/(4π²) because f ≈ cq/(2π) on tension-dominated partials. As bending
 * dominates, the two-loss-term PDE underestimates the b₃f² law, which grows as q⁴.
 * The backward velocity Laplacian and spatial sampling also affect the discrete decay.
 * The rounding argument defaults to float32. The float64 reference uses unrounded model
 * coefficients and the same grid selection. The upload array always stores float32.
 */
export function createStiffStringBankParameters(
  options: StiffStringBankOptions,
  round = Math.fround
) {
  const id = 'stiff-string-bank';
  const {
    strings,
    sampleRate = SYNTHESIS_SAMPLE_RATE,
    blockFrames = SYNTHESIS_BLOCK_FRAMES,
    hammerCapacityPerString = Number(options.strings.some(string => string.hammer !== undefined))
  } = options;
  validateCapacity(id, 'strings.length', strings.length);
  validateCapacity(id, 'blockFrames', blockFrames);
  validateCapacity(id, 'hammerCapacityPerString', hammerCapacityPerString, 0, 128);
  validatePositiveFloat(id, 'sampleRate', sampleRate);
  const timeStep = 1 / sampleRate;
  const values = new Float32Array(strings.length * STRING_PARAMETER_FLOATS);
  let stateStride = 0;
  const models = strings.map((string, index) => {
    const {
      length,
      tension,
      linearDensity,
      diameter,
      youngsModulus,
      hammer,
      frequencyIndependentDecayRate: sigmaZero,
      frequencyDependentDecayCoefficient,
      secondMomentOfArea = (Math.PI * (diameter ?? 0) ** 4) / 64
    } = string;
    const name = `strings[${index}]`;
    for (const [property, value] of Object.entries({length, tension, linearDensity})) {
      validatePositiveFloat(id, `${name}.${property}`, value);
    }
    if (string.secondMomentOfArea === undefined)
      validatePositiveFloat(id, `${name}.diameter`, diameter ?? NaN);
    for (const [property, value] of Object.entries({
      youngsModulus,
      secondMomentOfArea,
      frequencyIndependentDecayRate: sigmaZero,
      frequencyDependentDecayCoefficient
    })) {
      validateRequirement(
        id,
        value >= 0 && Number.isFinite(value),
        `${name}.${property} must be finite and nonnegative`
      );
    }
    if (hammer) {
      validatePositiveFloat(id, `${name}.hammer.mass`, hammer.mass);
      validatePositiveFloat(id, `${name}.hammer.stiffness`, hammer.stiffness);
      validateRequirement(
        id,
        hammer.exponent >= 1 && Number.isFinite(Math.fround(hammer.exponent)),
        `${name}.hammer.exponent must be a finite float32 ≥ 1`
      );
    }
    const speedSquared = tension / linearDensity;
    const bendingModulus = youngsModulus * secondMomentOfArea;
    const stiffnessSquared = bendingModulus / linearDensity;
    const sigmaOne = (frequencyDependentDecayCoefficient * speedSquared) / (4 * Math.PI ** 2);
    const waveAndLoss = (speedSquared * timeStep ** 2 + 4 * sigmaOne * timeStep) / STABILITY_LIMIT;
    const minimumSpacing = Math.sqrt(
      (waveAndLoss +
        Math.hypot(waveAndLoss, 4 * Math.sqrt(stiffnessSquared / STABILITY_LIMIT) * timeStep)) /
        2
    );
    const maximumIntervals = Math.min(0xffffff, Math.floor(length / minimumSpacing));
    const intervals = string.intervals ?? maximumIntervals;
    validateCapacity(id, `${name}.intervals (stability bound)`, intervals, 4, maximumIntervals);
    const spacing = length / intervals;
    stateStride = Math.max(stateStride, intervals + 1);
    const model = {
      intervals,
      spacing,
      wave: round(speedSquared * (timeStep / spacing) ** 2),
      bend: round(stiffnessSquared * (timeStep / spacing ** 2) ** 2),
      loss: round((2 * sigmaOne * timeStep) / spacing ** 2),
      damping: round(2 * sigmaZero * timeStep),
      inverseDenominator: round(1 / (1 + sigmaZero * timeStep)),
      forceScale: round(timeStep ** 2 / (linearDensity * spacing)),
      tensionScale: round(tension / spacing),
      bendingScale: round(bendingModulus / spacing ** 3),
      hammerVelocityScale: hammer ? round(timeStep / hammer.mass) : 0,
      hammerStiffness: round(hammer?.stiffness ?? 0),
      hammerExponent: round(hammer?.exponent ?? 1)
    };
    const packed = [
      model.intervals,
      model.wave,
      model.bend,
      model.loss,
      model.damping,
      model.inverseDenominator,
      model.forceScale,
      model.tensionScale,
      model.bendingScale,
      model.hammerVelocityScale,
      model.hammerStiffness,
      model.hammerExponent
    ];
    validateRequirement(
      id,
      packed.every(value => Number.isFinite(Math.fround(value))) &&
        Math.fround(model.forceScale) > 0 &&
        Math.fround(model.inverseDenominator) > 0,
      `${name} coefficients must fit finite float32 with positive force scale and denominator`
    );
    values.set(packed, index * STRING_PARAMETER_FLOATS);
    return model;
  });
  const layout: StiffStringBankLayout = {
    elementCount: strings.length,
    blockFrames,
    sampleRate,
    stateStride,
    hammerCapacityPerString
  };
  return {...layout, models, values};
}

/** Validates a positive, representable SI coefficient. @internal */
export function validatePositiveFloat(id: string, name: string, value: number): void {
  const rounded = Math.fround(value);
  validateRequirement(
    id,
    rounded > 0 && Number.isFinite(rounded),
    `${name} must round to a positive finite float32`
  );
}
