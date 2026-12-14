// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {SYNTHESIS_BLOCK_FRAMES, SYNTHESIS_SAMPLE_RATE} from './gpu-synthesis-types';
import {validatePositiveFloat} from './string-bank-parameters';

/** Physical inputs per square membrane or circular head inscribed in the square. */
export interface MembranePhysicalProperties {
  /** Side length of the square or diameter of the circle in metres. */
  length: number;
  /** Isotropic tension in N/m. */
  tensionPerLength: number;
  /** Mass of membrane per unit area in kg/m². */
  arealDensity: number;
  /** Frequency-independent amplitude loss in s⁻¹. Default is zero. */
  sigmaZero?: number;
  /** Velocity-Laplacian loss in m²/s. Default is zero. */
  sigmaOne?: number;
  /** Default is square. Circle fixes all grid nodes on or outside the inscribed circle. */
  boundary?: 'square' | 'circle';
}

/** Physical inputs shared by the GPU parameter packer and CPU twin. */
export interface MembraneBankOptions {
  /** Independent membranes in element order. */
  membranes: readonly MembranePhysicalProperties[];
  /** Number of interior samples per axis. The fixed exterior of the square is implicit. */
  gridSize: number;
  /** Samples per second. Defaults to 48,000. */
  sampleRate?: number;
  /** Frames per block. Defaults to 512. */
  blockFrames?: number;
  /** Ambient air density in kg/m³ used only for radiation. Defaults to 1.2 kg/m³. */
  airDensity?: number;
}

/** Packed membrane layout. Each element contains two N² row-major displacement planes in m. */
export interface MembraneBankLayout {
  /** Number of membranes. */
  elementCount: number;
  /** Number of interior samples per axis. */
  gridSize: number;
  /** Samples per second. */
  sampleRate: number;
  /** Frames per block. */
  blockFrames: number;
  /** Whether any uploaded model uses a previous-plane Laplacian. */
  hasFrequencyDependentLoss: boolean;
}

/** Float32 parameter words per membrane. @internal */
export const MEMBRANE_PARAMETER_FLOATS = 7;

/** Maximum number of lane-strided partials on interior grids smaller than 64². @internal */
export const MEMBRANE_REDUCTION_LANES = 128;

/** Number of interleaved sums in the final pressure reduction. @internal */
export const MEMBRANE_PRESSURE_GROUPS = 8;

/** Logical pressure lanes shared by the twin and GPU, regardless of device workgroup limits. @internal */
export function getMembranePressureLaneCount(gridSize: number): number {
  return Math.min(gridSize ** 2, gridSize < 64 ? MEMBRANE_REDUCTION_LANES : 1024);
}

/** Returns the size in float32 values of the caller-owned membrane displacement. */
export function getMembraneDisplacementLength(layout: MembraneBankLayout): number {
  return layout.elementCount * 2 * layout.gridSize ** 2;
}

/**
 * Packs five-point leapfrog coefficients using h = length/(gridSize+1), k = 1/sampleRate
 * and c² = tensionPerLength/arealDensity. The z = −1 stability bound for the highest
 * spatial wavenumber is c²k²/h² + 4σ₁k/h² ≤ 1/2.
 * Circular boundaries use the same five-point stencil with zero exterior nodes, so the
 * effective edge is a staircase. The 64² circular fixture measures its first two modes about
 * 15 cents flat against the continuum Bessel modes, with a 17-cent test tolerance.
 * The rounding argument defaults to float32. The float64 reference uses unrounded model
 * coefficients. The upload array always stores float32.
 */
export function createMembraneBankParameters(options: MembraneBankOptions, round = Math.fround) {
  const id = 'membrane-bank';
  const {
    membranes,
    gridSize,
    sampleRate = SYNTHESIS_SAMPLE_RATE,
    blockFrames = SYNTHESIS_BLOCK_FRAMES,
    airDensity = 1.2
  } = options;
  validateCapacity(id, 'membranes.length', membranes.length);
  validateCapacity(id, 'gridSize', gridSize, 2, 32767);
  validateCapacity(id, 'blockFrames', blockFrames);
  validatePositiveFloat(id, 'sampleRate', sampleRate);
  validatePositiveFloat(id, 'airDensity', airDensity);
  const timeStep = 1 / sampleRate;
  const values = new Float32Array(membranes.length * MEMBRANE_PARAMETER_FLOATS);
  const models = membranes.map((membrane, index) => {
    const {
      length,
      tensionPerLength,
      arealDensity,
      sigmaZero = 0,
      sigmaOne = 0,
      boundary = 'square'
    } = membrane;
    const name = `membranes[${index}]`;
    for (const [property, value] of Object.entries({length, tensionPerLength, arealDensity})) {
      validatePositiveFloat(id, `${name}.${property}`, value);
    }
    validateRequirement(
      id,
      boundary === 'square' || boundary === 'circle',
      `${name}.boundary must be square or circle`
    );
    validateRequirement(
      id,
      sigmaZero >= 0 && Number.isFinite(sigmaZero),
      `${name}.sigmaZero must be finite and nonnegative`
    );
    validateRequirement(
      id,
      sigmaOne >= 0 && Number.isFinite(sigmaOne),
      `${name}.sigmaOne must be finite and nonnegative`
    );
    const spacing = length / (gridSize + 1);
    const wave = (tensionPerLength / arealDensity) * (timeStep / spacing) ** 2;
    const loss = (2 * sigmaOne * timeStep) / spacing ** 2;
    validateRequirement(
      id,
      wave + 2 * loss <= 0.5 && Math.fround(wave) + 2 * Math.fround(loss) <= 0.5,
      `${name} gridSize and wave/loss coefficients must satisfy wave + 2 × loss ≤ 0.5`
    );
    const model = {
      spacing,
      wave: round(wave),
      loss: round(loss),
      damping: round(2 * sigmaZero * timeStep),
      inverseDenominator: round(1 / (1 + sigmaZero * timeStep)),
      forceScale: round((timeStep / spacing) ** 2 / arealDensity),
      pressureScale: round((airDensity / (2 * Math.PI)) * (spacing / timeStep) ** 2),
      circular: boundary === 'circle'
    };
    const packed = [
      model.wave,
      model.loss,
      model.damping,
      model.inverseDenominator,
      model.forceScale,
      model.pressureScale,
      Number(model.circular)
    ];
    validateRequirement(
      id,
      packed.every(value => Number.isFinite(Math.fround(value))) &&
        Math.fround(model.forceScale) > 0 &&
        Math.fround(model.pressureScale) > 0 &&
        Math.fround(model.inverseDenominator) > 0,
      `${name} coefficients must fit finite float32 with positive force/pressure scales and denominator`
    );
    values.set(packed, index * MEMBRANE_PARAMETER_FLOATS);
    return model;
  });
  const layout: MembraneBankLayout = {
    elementCount: membranes.length,
    gridSize,
    sampleRate,
    blockFrames,
    hasFrequencyDependentLoss: models.some(model => model.loss !== 0)
  };
  return {...layout, models, values};
}

/** Tests the fixed circular mask using integer grid coordinates. @internal */
export function isMembranePointActive(gridSize: number, point: number, circular: boolean): boolean {
  const diameter = gridSize + 1;
  const horizontal = 2 * ((point % gridSize) + 1) - diameter;
  const vertical = 2 * (Math.floor(point / gridSize) + 1) - diameter;
  return !circular || horizontal ** 2 + vertical ** 2 < diameter ** 2;
}
