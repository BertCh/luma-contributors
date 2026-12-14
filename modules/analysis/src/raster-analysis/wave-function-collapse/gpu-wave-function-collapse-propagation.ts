// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureWaveFunctionCollapseStatus,
  getWaveFunctionCollapseGrid,
  PROPAGATION_STATUS_FIELDS,
  validateWaveFunctionCollapseBindings,
  validateWaveFunctionCollapseViews,
  type WaveFunctionCollapseGridProps
} from './wave-function-collapse-configuration';
import {
  getWaveFunctionCollapseNodeCount,
  getWaveFunctionCollapseNodes,
  type WaveFunctionCollapseNodeProps
} from './wave-function-collapse-nodes';

const PROPAGATION_ID = 'wave-function-collapse-propagation';

/** Every status field is a caller-owned packed uint32 scalar. */
export type GPUWaveFunctionCollapsePropagationStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort
> & {
  /** One when the final sweep found an empty domain. */
  contradiction: GPUStatusScalar;
};

export type GPUWaveFunctionCollapsePropagationOutput = {
  /** Allowed-tile bitmasks, including empty and nonsingleton domains, in row-major order. */
  domains: GraphDataView<'uint32'>;
  /** complete and converged certify a fixed point with no empty domains. */
  status: GPUWaveFunctionCollapsePropagationStatus;
};

export type GPUWaveFunctionCollapsePropagationProps = WaveFunctionCollapseGridProps & {
  output: GPUWaveFunctionCollapsePropagationOutput;
};

/**
 * Revise both arcs of every four-neighbor edge in parallel until the domains stop changing,
 * a domain empties, or the sweep budget is exhausted. Publishes the latest bitmask for every cell
 * so the caller can choose and schedule observations. The packed rule seed has no effect.
 *
 * Grid shape, tile count, sweep budget and view layouts are compile-time. The rule and optional
 * initial masks are per-frame. Output rows follow the supplied affine and grid edges do not wrap.
 */
export class GPUWaveFunctionCollapsePropagation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly nodeProps: WaveFunctionCollapseNodeProps;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPUWaveFunctionCollapsePropagationProps) {
    validateRequirement(
      PROPAGATION_ID,
      props != null && typeof props === 'object',
      'props must supply the propagation configuration'
    );
    const grid = getWaveFunctionCollapseGrid(props, PROPAGATION_ID);
    const {id, width, height, maximumIterations} = grid;
    const {output} = captureConstructionFields(props, ['output']);
    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must supply domains and status'
    );
    const {domains, status} = captureConstructionFields(output, ['domains', 'status']);
    const capturedStatus = captureWaveFunctionCollapseStatus(id, status, PROPAGATION_STATUS_FIELDS);

    this.id = id;
    this.estimatedCommandNodeCount = getWaveFunctionCollapseNodeCount(
      width * height,
      maximumIterations,
      'propagate'
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.views = validateWaveFunctionCollapseViews(
      grid,
      'GPUWaveFunctionCollapsePropagation',
      'domains',
      domains,
      capturedStatus
    );
    this.nodeProps = {...grid, mode: 'propagate', output: {domains, status: capturedStatus}};
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateWaveFunctionCollapseBindings(graph, this.nodeProps, this.views);
    return getWaveFunctionCollapseNodes(graph, this.nodeProps);
  }
}
