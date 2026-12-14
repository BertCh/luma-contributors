// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPUWaveEquation2DOutput, GPUWaveEquation2DProps} from './gpu-wave-equation-2d';
import {
  createWaveEquationNodes,
  prepareWaveContributor,
  type WaveContributorPlan
} from './wave-equation-nodes';

/** Caller-owned float32 time levels advanced in place, with cellCountX entries per level. */
export type GPUWaveEquation1DOutput = GPUWaveEquation2DOutput;

/**
 * One-dimensional contributor props. Use dimensions = 1 and cellCountY = 1.
 * Upload finite, nonnegative damping in the parameters view.
 */
export type GPUWaveEquation1DProps = GPUWaveEquation2DProps;

/**
 * Advances a damped, optionally stiff Cartesian string with a three-point Laplacian in float32.
 * The optional sponge acts only at the x edges, and the strike's y coordinate is ignored.
 *
 * Compile-time: ID (default 'wave-equation-1d'), grid, stiffness, boundary, sponge thickness, step
 * count and view identities and presence. Per-frame: state and mask contents, damping and source.
 * A strike acts once before the first update. An even step count restores the two time levels to
 * their original buffer roles.
 */
export class GPUWaveEquation1D implements GPUCommandNodeProducer {
  /** Prefix for command nodes and scratch resources. */
  readonly id: string;
  /** Exact number of command nodes declared per submission. */
  readonly estimatedCommandNodeCount: number;
  private readonly plan: WaveContributorPlan;

  /** Validates and captures the string grid and bound views. */
  constructor(props: GPUWaveEquation1DProps) {
    this.plan = prepareWaveContributor(props, 1);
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
