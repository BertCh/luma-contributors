// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWaveEquationNodes,
  prepareWaveContributor,
  type WaveContributorPlan
} from './wave-equation-nodes';
import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/** Caller-owned, distinct time levels advanced in place by the 2D wave contributor. */
export type GPUWaveEquation2DOutput = {
  /**
   * Newest displacement (metres) or pressure (pascals) after each submission. Packed row-major
   * cellCountX × cellCountY float32. For an r32float texture, use copyBufferToTexture with the
   * required row alignment or a shader copy from the packed buffer. A fragment shader can also
   * read the storage buffer directly.
   */
  current: GraphDataView<'float32'>;
  /** Displacement (metres) or pressure (pascals) one step earlier, with the same row-major layout. */
  previous: GraphDataView<'float32'>;
};

/** Construction fields and per-frame views for {@link GPUWaveEquation2D}. */
export type GPUWaveEquation2DProps = {
  /** Unique command and scratch ID prefix. Defaults to 'wave-equation-2d'. */
  id?: string;
  /** Two-dimensional grid in local Cartesian coordinates. Cell size is in metres. */
  grid: WaveGridDescriptor;
  /** Stiffness (m⁴/s²) and boundary condition. Upload damping through parameters, in inverse seconds. */
  simulation: WaveSimulationParameters;
  /** Even steps per submission, from 2 through WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION. */
  stepCount: number;
  /** Sponge thickness in cells, default 8. At the edge it adds 0.5 / timeStep to the damping rate. */
  absorbingLayerCells?: number;
  /**
   * At least eight packed float32 values per frame. Damping in s⁻¹ must be finite and nonnegative.
   * Pass grid.timeStep to getWaveEquationParameterValues to validate the scaled damping.
   */
  parameters: GraphDataView<'float32'>;
  /** Optional packed row-major uint32 mask. Zero denotes an obstacle, nonzero a live cell. */
  mask?: GraphDataView<'uint32'>;
  /** Optional starting levels, copied to distinct outputs at the start of every submission. */
  initialState?: GPUWaveEquation2DOutput;
  /** Caller-owned packed float32 levels. Omit initialState to continue from these levels in place. */
  output: GPUWaveEquation2DOutput;
};

/**
 * Advances a damped, optionally stiff wave on a uniform 2D Cartesian grid in float32. Fixed edges
 * and obstacles have zero displacement and zero Laplacian ghosts. Free edges and obstacles use
 * the centre value for both fields. Absorbing mode uses free ghosts with a quadratic edge sponge.
 * Centred damping allows sponge damping independently of the explicit time-step bound.
 *
 * Use for pressure-field visualisation and qualitative low-frequency behaviour. A planar slice
 * models cylindrical spreading and has the modal density of a 2D domain. To limit numerical
 * dispersion, plan for 6–10 cells per shortest wavelength, with 10 a conservative default
 * (maximum frequency ≈ wave speed / (10 × cell size)).
 *
 * A 30 × 15 m hall slice at 2 kHz and 343 m/s needs about 1.6 million cells at 1.7 cm spacing.
 * The Courant limit is about 35 µs, or about 34 µs with a 0.95 safety factor. The unmasked,
 * stiffness-free stencil moves about 43 MB of logical field data per step before cache reuse.
 * For coarser visualisations, a 512 × 256 grid updates about 0.13 million cells per step.
 * Copy the newest field from `output.current` into an `r32float` texture, observing the row
 * alignment required for buffer-to-texture copies or using a shader copy from the packed field.
 *
 * Compile-time: ID, grid, stiffness, boundary, sponge thickness, step count and all view identities
 * and optional port presence. Per-frame: buffer contents, including damping and source parameters,
 * obstacle mask and state. A strike acts once before the first update. Even steps leave the newest
 * field in current and the preceding field in previous without an additional time level.
 */
export class GPUWaveEquation2D implements GPUCommandNodeProducer {
  /** Prefix for command nodes and scratch resources. */
  readonly id: string;
  /** Exact number of command nodes declared per submission. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: WaveContributorPlan;

  /** Validates and captures grid topology and bound views. */
  constructor(props: GPUWaveEquation2DProps) {
    this.plan = prepareWaveContributor(props, 2);
    this.id = this.plan.id;
    this.estimatedCommandNodeCount = this.plan.estimatedCommandNodeCount;
  }

  /** Declares the GPU kernels on the graph that owns the supplied views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return createWaveEquationNodes(graph, this.plan);
  }
}
