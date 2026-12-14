// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialProperties} from './materials';

/** Cartesian coordinates or components in x, y, z order, in the units of the containing field. */
export type Vector3Tuple = readonly [number, number, number];

/** Structural resonance data shared by audio synthesis and mesh deformation. */
export interface ModalModel {
  /** Resonant frequencies in hertz, in ascending order, with one entry per mode. */
  frequencies: Float64Array;
  /** Dimensionless damping ratios ζ, in mode order. */
  dampingRatios: Float64Array;
  /** Number of modes represented by the model. */
  modeCount: number;
  /** Number of mesh vertices at which the mode shapes are sampled. */
  vertexCount: number;
  /** Packed xyz coordinates in metres, with three entries per vertex. */
  vertexPositions: Float32Array;
  /**
   * Scalar displacement along each vertex's displacement direction or surface normal.
   * Entries are stored as `modeShapes[vertex * modeCount + mode]`. Shapes are mass-normalized
   * (φᵀ M φ = 1, giving displacement components in kg⁻¹ᐟ²) unless modalMasses is provided.
   */
  modeShapes: Float32Array;
  /** Packed xyz unit vectors, three components per vertex. If omitted, the consumer supplies surface normals. */
  displacementDirections?: Float32Array;
  /**
   * Optional full displacement vectors for solid (3D finite element) models, stored as
   * `modeShapeVectors[(vertex * modeCount + mode) * 3 + component]`, same normalization as
   * modeShapes. When present, modeShapes holds the projection onto displacementDirections.
   */
  modeShapeVectors?: Float32Array;
  /**
   * Far-field pressure amplitude per unit modal velocity amplitude, at the producer's
   * reference distance (1 m by default) and with its documented directional averaging.
   * For mass-normalized shapes the units are Pa/(kg¹ᐟ²·m/s). Sum wᵢ q̇ᵢ for pressure.
   * String models instead supply bridge-force amplitudes per unit modal displacement.
   */
  radiationWeights: Float64Array;
  /**
   * Defaults to 'pascal-per-modal-velocity' for surface models. Relative pressure weights
   * have first radiating weight 1. Pinned strings provide mechanical bridge-force weights
   * ('newton-per-modal-displacement'), which require a radiating body for synthesis.
   */
  radiationWeightUnits?:
    | 'pascal-per-modal-velocity'
    | 'relative-pascal-per-modal-velocity'
    | 'newton-per-modal-displacement';
  /** Playback scale for relative weights. Shipped factories use it to retain their fundamental output level. */
  relativeRadiationOutputGain?: number;
  /** Effective modal masses in kilograms, provided only for unnormalized shapes. Normalized modes have unit mass. */
  modalMasses?: Float64Array;
  /** Material used to determine the structural modes, when available. */
  material?: MaterialProperties;
  /** Optional human-readable name for the model. */
  label?: string;
}

/** Mechanical support condition for the vibrating structure. */
export type ModalBoundaryCondition = 'free' | 'clamped' | 'simply-supported' | 'pinned';
