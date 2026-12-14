// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MaterialProperties} from '../materials';
import type {TetrahedralMesh} from '../mesh/tetrahedral-mesh';
import type {ModalModel} from '../modal-model';

/** Homogeneous, inviscid, linear acoustic fluid in SI units. */
export interface AcousticFluid {
  /** Equilibrium density in kg/m³. */
  density: number;
  /** Adiabatic sound speed in m/s. */
  soundSpeed: number;
}

/** Air at about 20 °C and one atmosphere. */
export const AIR_AT_20_CELSIUS: Readonly<AcousticFluid> = Object.freeze({
  density: 1.204,
  soundSpeed: 343
});

/**
 * Boundary condition on a set of fluid boundary triangles, given as indices into
 * `mesh.boundaryTriangles / 3` of the input fluid mesh. Unlisted boundary is rigid (∂p/∂n = 0).
 * - `pressure-release`: p = 0 (ideal open end with no radiation mass).
 * - `open-end`: inertive radiation boundary ∂p/∂n = −p/Δ with end correction Δ in metres (the
 *   reactive part of a piston's radiation impedance, Levine–Schwinger 0.6133 a unflanged, 0.8216 a
 *   flanged), plus a perturbative radiation resistance Re(Z)/(ρc) = F (ka)², F = 1/4 unflanged, 1/2
 *   flanged, reported as modal damping. `radius` is the equivalent circular radius (√(A/π)) in metres.
 */
export type AcousticBoundaryCondition =
  | {kind: 'pressure-release'; boundaryTriangles: Uint32Array}
  | {
      kind: 'open-end';
      boundaryTriangles: Uint32Array;
      radius: number;
      flange?: 'unflanged' | 'flanged';
      /** Overrides the Levine–Schwinger end correction, in metres. */
      endCorrection?: number;
      label?: string;
    };

/** Radiating opening of an acoustic cavity (an `open-end` boundary group). */
export interface AcousticOpening {
  label: string;
  /** Outward faces of this opening, indexed into the acoustic model's boundary triangles.
   * Older models may omit this face geometry. */
  boundaryTriangles?: Uint32Array;
  /** Area-weighted centroid xyz in metres. */
  centroid: Float64Array;
  /** Area-weighted unit outward normal (out of the fluid). */
  normal: Float64Array;
  /** Opening area in m². */
  area: number;
  /** End correction Δ in metres used by the inertive boundary. */
  endCorrection: number;
  /**
   * Per mode, ∫_opening ψ_b dS in m⁴/s per unit modal coordinate. Outward volume velocity is
   * U = −(1/Δ) Σ_b openingPotentialIntegrals[b] r_b in m³/s.
   */
  openingPotentialIntegrals: Float64Array;
}

/** Acoustic solve diagnostics; times in seconds. */
export interface AcousticModalStatistics {
  degreeCount: number;
  nodeCount: number;
  elementCount: number;
  assemblySeconds: number;
  eigenSolveSeconds: number;
  maximumResidualNorm: number;
}

/**
 * Acoustic cavity modes from the pressure (equivalently velocity-potential) Helmholtz FEM:
 * K ψ = ω² M ψ with K = ∫∇N·∇Nᵀ dV + (1/Δ)∫_open N Nᵀ dS and M = (1/c²)∫N Nᵀ dV.
 * Shapes are velocity-potential shapes normalized ψᵀ(ρ/c²)(∫N Nᵀ dV)ψ = 1, so a modal coordinate
 * r_b has unit modal mass, the acoustic energy is ½Σ(ṙ_b² + ω_b² r_b²) in joules, the potential is
 * φ = Σ ψ_b r_b (m²/s), particle velocity v = ∇φ and pressure p = −ρ Σ ψ_b ṙ_b in pascals.
 * A closed cavity includes the zero-frequency uniform-pressure (compliance) mode first.
 */
export interface AcousticModalModel {
  label?: string;
  fluid: AcousticFluid;
  /** Working mesh (T10 when the input was elevated). */
  mesh: TetrahedralMesh;
  modeCount: number;
  /** Ascending frequencies in Hz. */
  frequencies: Float64Array;
  /** Dimensionless modal damping ratios (open-end radiation plus any wall loss). */
  dampingRatios: Float64Array;
  /** Mode-major nodal velocity-potential shapes, `potentialShapes[mode * mesh.nodeCount + node]`. */
  potentialShapes: Float64Array;
  openings: AcousticOpening[];
  statistics: AcousticModalStatistics;
}

/**
 * Structural modes sampled by surface quadrature, sample-major. Normals are unit vectors pointing
 * out of the structure (into the adjacent fluid on a wetted face). `normalDisplacements` holds
 * φ_a(x)·n in m per unit (mass-normalized, kg½) structural modal coordinate.
 */
export interface StructuralSurfaceQuadrature {
  sampleCount: number;
  modeCount: number;
  /** Packed xyz in metres. */
  positions: Float64Array;
  /** Packed unit xyz normals. */
  normals: Float64Array;
  /** Quadrature areas in m². */
  areas: Float64Array;
  /** `normalDisplacements[sample * modeCount + mode]`. */
  normalDisplacements: Float64Array;
}

/** One reduced structural body (solid T10 part or prestressed membrane). */
export interface StructuralModalPart {
  label: string;
  material?: MaterialProperties;
  /** Display vertices, mode shapes, frequencies, damping (mass-normalized shapes). */
  modal: ModalModel;
  /** Full exterior surface quadrature used for coupling selection, radiation and surface velocity. */
  surface: StructuralSurfaceQuadrature;
  /** Diagnostics of the structural eigen-solve (degrees, seconds). */
  statistics: {degreeCount: number; eigenSolveSeconds: number; assemblySeconds: number};
}

/** Wetted interface between a structural part and a fluid. */
export interface StructuralAcousticInterface {
  partIndex: number;
  fluidIndex: number;
  /** Indices into the part's surface quadrature whose normals point into this fluid. */
  surfaceSampleIndices: Uint32Array;
}

/** Listener for the far-field monopole + dipole radiated-pressure estimate. */
export interface RadiationListener {
  /** Listener xyz position in metres, relative to the instrument's frame. */
  position: readonly [number, number, number];
}
