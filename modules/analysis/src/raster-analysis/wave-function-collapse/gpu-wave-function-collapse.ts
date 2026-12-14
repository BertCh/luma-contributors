// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUWaveFunctionCollapsePropagationStatus} from './gpu-wave-function-collapse-propagation';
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
import {
  MAXIMUM_WAVE_FUNCTION_COLLAPSE_RESTARTS,
  WAVE_FUNCTION_COLLAPSE_ID
} from './wave-function-collapse-parameters';

/** Every status field is a caller-owned packed uint32 scalar. */
export type GPUWaveFunctionCollapseStatus = GPUWaveFunctionCollapsePropagationStatus & {
  /** Number of additional attempts actually started. The initial attempt is excluded. */
  restartCount: GPUStatusScalar;
};

export type GPUWaveFunctionCollapseOutput = {
  /** One tile ID per cell in grid order. Empty and ambiguous domains produce 0xffffffff. */
  tileIds: GraphDataView<'uint32'>;
  /** complete and converged certify a fixed point with exactly one tile in every domain. */
  status: GPUWaveFunctionCollapseStatus;
};

export type GPUWaveFunctionCollapseProps = WaveFunctionCollapseGridProps & {
  /** Additional attempts after contradiction, excluding the original attempt. Defaults to zero. */
  maximumRestarts?: number;
  output: GPUWaveFunctionCollapseOutput;
};

const STATUS_FIELDS = [...PROPAGATION_STATUS_FIELDS, 'restartCount'] as const;

/**
 * Collapse equal-weight tile domains on a finite four-neighbor grid. Uses the same Jacobi
 * propagation as GPUWaveFunctionCollapsePropagation. A deterministic minimum reduction selects
 * one observation at a fixed point. Each choice requires another propagation phase. Restarts
 * share the sweep budget. Read status before using the singleton tile IDs as a solved raster.
 *
 * Grid shape, tile count, both budgets and view layouts are compile-time. The seed, rule masks
 * and optional initial masks are per-frame view contents. Bits outside the tile universe are ignored.
 */
export class GPUWaveFunctionCollapse implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly nodeProps: WaveFunctionCollapseNodeProps;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPUWaveFunctionCollapseProps) {
    validateRequirement(
      WAVE_FUNCTION_COLLAPSE_ID,
      props != null && typeof props === 'object',
      'props must supply the wave function collapse configuration'
    );
    const grid = getWaveFunctionCollapseGrid(props, WAVE_FUNCTION_COLLAPSE_ID);
    const {id, width, height, maximumIterations} = grid;
    const {maximumRestarts = 0, output} = captureConstructionFields(props, [
      'maximumRestarts',
      'output'
    ]);
    validateCapacity(
      id,
      'maximumRestarts',
      maximumRestarts,
      0,
      MAXIMUM_WAVE_FUNCTION_COLLAPSE_RESTARTS
    );
    validateRequirement(
      id,
      output != null && typeof output === 'object',
      'output must supply tileIds and status'
    );
    const {tileIds, status} = captureConstructionFields(output, ['tileIds', 'status']);
    const capturedStatus = captureWaveFunctionCollapseStatus(id, status, STATUS_FIELDS);

    this.id = id;
    this.estimatedCommandNodeCount = getWaveFunctionCollapseNodeCount(
      width * height,
      maximumIterations,
      'collapse'
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.views = validateWaveFunctionCollapseViews(
      grid,
      'GPUWaveFunctionCollapse',
      'tileIds',
      tileIds,
      capturedStatus
    );
    this.nodeProps = {
      ...grid,
      mode: 'collapse',
      maximumRestarts,
      output: {tileIds, status: capturedStatus}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateWaveFunctionCollapseBindings(graph, this.nodeProps, this.views);
    return getWaveFunctionCollapseNodes(graph, this.nodeProps);
  }
}
