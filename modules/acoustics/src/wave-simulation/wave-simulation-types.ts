// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Treatment of waves at the grid boundary. */
export type WaveBoundaryCondition = 'fixed' | 'free' | 'absorbing';

/** Uniform one- or two-dimensional grid and its time discretization. */
export interface WaveGridDescriptor {
  /** Number of spatial dimensions. */
  dimensions: 1 | 2;
  /** Number of cells along the x axis. */
  cellCountX: number;
  /** Number of cells along the y axis, set to one for a one-dimensional grid. */
  cellCountY: number;
  /** Grid spacing in metres. */
  cellSize: number;
  /** Wave propagation speed in metres per second. */
  waveSpeed: number;
  /** Time step in seconds. It must satisfy the CFL stability condition. */
  timeStep: number;
}

/** Physical parameters and boundary treatment of the wave equation. */
export interface WaveSimulationParameters {
  /** Coefficient of the fourth-order spatial stiffness term in metres to the fourth per second squared. */
  stiffness: number;
  /** Damping rate in inverse seconds. */
  damping: number;
  /** Boundary condition applied at the edge of the grid. */
  boundary: WaveBoundaryCondition;
}

/** Dimensionless CFL limit for the 2D leapfrog wave equation on square cells. */
export const WAVE_COURANT_LIMIT_2D = Math.SQRT1_2;

/** Dimensionless CFL limit for the 1D leapfrog wave equation without stiffness. */
export const WAVE_COURANT_LIMIT_1D = 1;
