// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../raster-binding-validation';
import {
  getCurvilinearRemappingApplyNode,
  getCurvilinearRemappingAreaNode,
  getCurvilinearRemappingPrepareNodes
} from './curvilinear-remapping-nodes';
import {
  snapshotCurvilinearRemappingProps,
  validateCurvilinearRemappingProps,
  type CurvilinearRemappingPlan,
  type GPURasterCurvilinearConservativeRemappingProps
} from './curvilinear-remapping-parameters';

/**
 * First-order planar conservative remapping from curvilinear quadrilaterals to a Cartesian
 * rectilinear grid. Source cells must tile their coverage without interior overlap for the
 * covered area to represent the area of their union. Corners use destination cell coordinates.
 *
 * Compile-time: grid shapes, destination frame and spatialContext, maximumCandidates,
 * maximumNodeVisits, normalization, weightMode and view bindings. Per-frame: source corners
 * (preparation only), values, mask and the physical area in parameters. Reprepare retained
 * weights after changing geometry in destination cell coordinates.
 *
 * Every destination publishes 0 for success, 1 for no valid overlap, 2 for nonfinite or
 * unrepresentable arithmetic, 3 for candidateOverflow or 4 for invalid source geometry.
 * A bad source quad withholds the whole preparation because its affected destination cells
 * are unknown. Codes 3 and 4 publish NaN for both value and covered area. Code 1 publishes
 * a NaN value and zero covered area. Code 2 publishes a NaN value, retaining the covered area
 * when it can be computed safely. Products that might be subnormal or overflow are refused.
 */
export class GPURasterCurvilinearConservativeRemapping implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotCurvilinearRemappingProps>;
  readonly maximumCandidates: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: CurvilinearRemappingPlan;

  constructor(input: GPURasterCurvilinearConservativeRemappingProps) {
    this.props = snapshotCurvilinearRemappingProps(input);
    this.id = this.props.id ?? 'raster-curvilinear-conservative-remapping';
    this.plan = validateCurvilinearRemappingProps(this.id, this.props);
    this.maximumCandidates = this.plan.maximumCandidates;
    // The published BVH uses at most one pass per level with identity source IDs.
    this.estimatedCommandNodeCount = this.plan.corners ? this.plan.levelCount + 5 : 2;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, plan} = this;
    validateGraphViewsBelongToGraph(id, graph, plan.views);
    validateRasterStorageBindings(graph, id, plan.views, {
      ...(!props.preparedWeights && {
        'weight index scratch': plan.weightCount * 4,
        'weight area scratch': plan.weightCount * 8,
        'weight status scratch': plan.destinationCount * 8
      }),
      ...(plan.corners && {
        'source minima and maxima (each)': plan.sourceCount * 8,
        'BVH node minima, maxima and children (each)': plan.nodeCount * 8,
        'BVH leaf IDs': plan.leafCapacity * 4
      })
    });
    const weights = props.preparedWeights ?? {
      indices: createTransientView(graph, `${id}-indices`, 'uint32', plan.weightCount),
      areas: createTransientView(graph, `${id}-areas`, 'float32x2', plan.weightCount),
      status: createTransientView(graph, `${id}-geometry-status`, 'uint32x2', plan.destinationCount)
    };
    const prepare = plan.corners
      ? getCurvilinearRemappingPrepareNodes(
          graph,
          id,
          props.destination.width,
          plan,
          plan.corners,
          weights
        )
      : [];
    return [
      ...prepare,
      getCurvilinearRemappingApplyNode(graph, id, props, plan, weights),
      getCurvilinearRemappingAreaNode(graph, id, props, plan.destinationCount)
    ];
  }
}
