// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';

/** Dimensionless CFL limit c·Δt/h for the 7-point 3D leapfrog scheme on cubic cells. */
export const WAVE_COURANT_LIMIT_3D = 1 / Math.sqrt(3);

/** Cell material index of a solid (obstacle) cell. Air cells use material indices of one or more. */
export const WAVE_CELL_SOLID = 0;

/**
 * Normalized specific admittance β = ρc / Z of the six outer grid faces, in the order
 * [x−, x+, y−, y+, z−, z+]. For a shoebox room in room coordinates this is
 * [left, right, front, back, floor, ceiling]. Zero is rigid and one is the first-order
 * absorbing (normal-incidence matched) condition.
 */
export type WaveFaceAdmittances3D = readonly [number, number, number, number, number, number];

/** Spatial part of a uniform cubic-cell 3D grid, positioned in world space. */
export interface WaveSpatialGrid3D {
  /** Number of cells along the x axis. */
  cellCountX: number;
  /** Number of cells along the y axis. */
  cellCountY: number;
  /** Number of cells along the z axis. */
  cellCountZ: number;
  /** Edge length of one cubic cell in metres. */
  cellSize: number;
  /** World position in metres of the centre of cell (0, 0, 0). Cell faces lie half a cell outward. */
  origin: Vector3Tuple;
}

/**
 * Uniform 3D acoustic pressure grid and its time discretization. Fields are packed with x fastest:
 * `index = x + cellCountX × (y + cellCountY × z)`, which is the layout of an r32float 3D texture
 * with width cellCountX, height cellCountY and depthOrArrayLayers cellCountZ (before row padding).
 */
export interface WaveGrid3DDescriptor extends WaveSpatialGrid3D {
  /** Speed of sound in metres per second. */
  waveSpeed: number;
  /** Time step in seconds, at most WAVE_COURANT_LIMIT_3D × cellSize / waveSpeed. */
  timeStep: number;
}

/**
 * Vibrating surface sampled at discrete patches, the producer-side contract for driving a 3D grid
 * from structural vibration (for example modal velocities × mode shapes of an FEM body).
 * All arrays are packed and owned by the producer; positions and normals have three entries per
 * sample. The consumer reads geometry once at construction and calls computeNormalVelocities
 * once per grid step.
 */
export interface SurfaceVelocitySource {
  /** Number of surface samples (patches). */
  readonly sampleCount: number;
  /** World positions of the patch centres in metres, xyz per sample. */
  readonly positions: Float32Array;
  /** Unit outward normals (from the solid into the air), xyz per sample. */
  readonly normals: Float32Array;
  /** Patch areas in square metres, one per sample. */
  readonly areas: Float32Array;
  /**
   * Writes the outward normal velocity in m/s of every sample at `time` seconds into
   * `target` (length sampleCount). Must not allocate; it is called once per grid step.
   */
  computeNormalVelocities(time: number, target: Float32Array): void;
}

/** Anything that accepts source terms on grid cells, such as the CPU 3D simulator. */
export interface WaveField3DSourceTarget {
  /**
   * Adds right-hand-side source terms S (pascals) to the newest pressure level of the listed
   * cells. Each term enters the leapfrog update of that cell, so it is applied as S / (1 + d)
   * where d is the cell's loss coefficient. Uses the first `count` entries (default all).
   */
  addCellSources(
    cellIndices: Uint32Array,
    sources: Float32Array | Float64Array,
    count?: number
  ): void;
}
