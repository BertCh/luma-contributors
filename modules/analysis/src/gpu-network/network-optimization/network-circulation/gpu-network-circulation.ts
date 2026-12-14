// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkOptimizationBindings} from '../network-optimization-bindings';
import {getNetworkCirculationNodes} from './network-circulation-kernels';
import {
  NETWORK_CIRCULATION_DEFAULT_ITERATIONS,
  NETWORK_CIRCULATION_ID,
  NETWORK_CIRCULATION_STATUS_FIELDS,
  validateNetworkCirculationShape,
  type GPUNetworkCirculationProps
} from './network-circulation-parameters';

/**
 * Reference-tier minimum-cost integral circulation on a directed edge list. Each reference
 * search is serial and bounded at construction to 128 nodes, 1,024 edges and 256 iterations
 * (64 by default). Per-frame input rows require in-range endpoints, unsigned bounds with
 * lower <= upper, a total upper capacity <= 16,777,215, and signed unit costs in [-32767, 32767].
 * Prefer the CPU twin when these inputs already reside on the CPU.
 *
 * Compile-time: id, nodeCount, view identities and shapes, presence of lowerBounds and optional
 * status destinations, and maximumIterations. Per-frame: all input view contents.
 *
 * Every replay rewrites all outputs. Invalid input produces zero flow and objective,
 * validity=0, complete=0 and invalidCount=1 (whole problem rejected). Valid input publishes
 * the latest bound-respecting flow and its exact objective. Until feasibility is established,
 * that flow can be imbalanced (validity=0). complete=1 certifies either optimality when
 * validity=1 or infeasibility when validity=0. converged mirrors complete. A budget exit sets
 * iterationLimitReached=1 and complete=0. iterationCount counts committed feasibility paths
 * and cancelled cycles, excluding the final read-only search.
 */
export class GPUNetworkCirculation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUNetworkCirculationProps>;
  private readonly maximumIterations: number;

  constructor(originalProps: GPUNetworkCirculationProps) {
    const props = captureConstructionFields(originalProps, [
      'id',
      'nodeCount',
      'edges',
      'capacities',
      'costs',
      'lowerBounds',
      'maximumIterations',
      'output'
    ]);
    const id = props.id ?? NETWORK_CIRCULATION_ID;
    validateRequirement(
      id,
      Boolean(props.output),
      'output must include flow, exactCost, validity and status'
    );
    const output = captureConstructionFields(props.output, [
      'flow',
      'exactCost',
      'validity',
      'status'
    ]);
    validateRequirement(id, Boolean(output.status), 'output.status must include complete');
    const status = captureWritableStatusFields(
      id,
      output.status,
      NETWORK_CIRCULATION_STATUS_FIELDS
    );
    validateRequirement(
      id,
      status.complete !== undefined,
      'output.status.complete must be one uint32 row'
    );
    this.id = id;
    this.props = Object.freeze({...props, output: Object.freeze({...output, status})});
    this.maximumIterations = props.maximumIterations ?? NETWORK_CIRCULATION_DEFAULT_ITERATIONS;

    const inputs = {
      edges: props.edges,
      capacities: props.capacities,
      costs: props.costs,
      lowerBounds: props.lowerBounds
    };
    for (const [name, view, format] of [
      ['edges', props.edges, 'uint32x2'],
      ['capacities', props.capacities, 'uint32'],
      ['costs', props.costs, 'sint32'],
      ...(props.lowerBounds === undefined
        ? []
        : ([['lowerBounds', props.lowerBounds, 'uint32']] as const)),
      ['output.flow', output.flow, 'uint32'],
      ['output.exactCost', output.exactCost, 'uint32x2'],
      ['output.validity', output.validity, 'uint32']
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
    }
    const edgeCount = props.edges.length;
    validateNetworkCirculationShape(
      id,
      props.nodeCount,
      edgeCount,
      this.maximumIterations,
      'edges rows',
      true
    );
    for (const [name, view] of Object.entries(inputs)) {
      if (name !== 'edges' && view !== undefined) {
        validateRequirement(id, view.length === edgeCount, `${name} must hold one row per edge`);
      }
    }
    validateRequirement(
      id,
      output.flow.length === edgeCount,
      'output.flow must hold one row per edge'
    );
    validateRequirement(id, output.exactCost.length === 1, 'output.exactCost must hold one row');
    validateRequirement(id, output.validity.length === 1, 'output.validity must hold one row');

    const outputs = {
      'output.flow': output.flow,
      'output.exactCost': output.exactCost,
      'output.validity': output.validity,
      ...getCirculationStatusViews(status)
    };
    for (const name of NETWORK_CIRCULATION_STATUS_FIELDS) {
      const view = status[name];
      if (view === undefined) continue;
      const path = `output.status.${name}`;
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`, id);
      validateRequirement(id, view.length === 1, `${path} must hold one row`);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const portByBuffer = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [name, view] of Object.entries(outputs)) {
      if (view === undefined) continue;
      const buffer = getGraphViewBufferIdentity(view);
      const previousPort = portByBuffer.get(buffer);
      validateRequirement(
        id,
        previousPort === undefined,
        `${name} must use a distinct buffer from ${previousPort}`
      );
      portByBuffer.set(buffer, name);
    }

    // Nonempty graphs use init, one search per iteration plus a final probe, a gate update
    // after every mutable search, and two publication nodes.
    this.estimatedCommandNodeCount = edgeCount === 0 ? 1 : 2 * this.maximumIterations + 4;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {edges, capacities, costs, lowerBounds, output} = props;
    // Empty edge columns have no kernel bindings, but still belong to the caller's graph.
    if (edges.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, [
        edges,
        capacities,
        costs,
        lowerBounds,
        output.flow
      ]);
    }
    validateNetworkOptimizationBindings(graph, id, {
      ...(edges.length > 0
        ? {edges, capacities, costs, lowerBounds, 'output.flow': output.flow}
        : {}),
      'output.exactCost': output.exactCost,
      'output.validity': output.validity,
      ...getCirculationStatusViews(output.status)
    });
    return getNetworkCirculationNodes(graph, id, props, this.maximumIterations);
  }
}

function getCirculationStatusViews(status: GPUNetworkCirculationProps['output']['status']) {
  return Object.fromEntries(
    NETWORK_CIRCULATION_STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]])
  );
}
