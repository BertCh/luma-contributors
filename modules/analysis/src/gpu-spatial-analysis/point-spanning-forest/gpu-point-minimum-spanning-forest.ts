// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {
  GPUCompactOutput,
  GPUStatusScalar
} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getBoundedMergeTreeSpliceRoundCount} from '../../analysis-core/kernels/parallel-merge-tree';
import {GPU_NEIGHBOR_SEARCH_MAXIMUM_K} from '../neighbor-search/neighbor-search-limits';
import {getGPUNeighborSearchExecutionPlan} from '../neighbor-search/neighbor-search-planning';
import {getForestSearchGridSize} from './point-spanning-forest-coordinates';
import {getForestSearchNeighborCount} from './point-spanning-forest-neighbor-boundary';
import {getPointSpanningForestNodes} from './point-spanning-forest-nodes';
import {
  GPU_POINT_SPANNING_FOREST_MAXIMUM_EDGE_COUNT,
  GPU_POINT_SPANNING_FOREST_MAXIMUM_VERIFICATION_POINT_COUNT,
  GPU_POINT_SPANNING_FOREST_MAXIMUM_VERTEX_COUNT,
  GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH,
  POINT_SPANNING_FOREST_OPERATION
} from './point-spanning-forest-parameters';

type PointInput = {
  kind: 'points';
  /**
   * Packed float32x2 planar positions in native linear units. Each finite coordinate must
   * be within ±GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE.
   */
  positions: GraphDataView<'float32x2'>;
  spatialContext?: GPUSpatialContext;
  /** The undirected union of up to this many other neighbors selected per point. */
  neighborCount: number;
  /** Opt in to checking every Euclidean pair within the per-frame verificationRadius. */
  verification?: 'radius-cut';
};

type EdgeInput = {
  kind: 'edges';
  vertexCount: number;
  /** Unoriented endpoints, numbered from zero. Parallel edges are allowed. */
  endpoints: GraphDataView<'uint32x2'>;
  /** Nonnegative finite costs in the units of distanceThreshold. */
  weights: GraphDataView<'float32'>;
};

export type GPUPointMinimumSpanningForestInput = PointInput | EdgeInput;

export type GPUPointMinimumSpanningForestStatus = Required<
  GPUCompactOutput['status'] &
    GPUApproximationStatusPort &
    GPUCompletenessStatusPort &
    GPUInvalidStatusPort &
    GPUIterationStatusPort
> & {
  /** Components in the whole incumbent forest, including isolates and before any output truncation. */
  componentCount: GPUStatusScalar;
  /** Required with radius-cut. One when every pair within the radius passes the cut check. */
  cutPropertyVerified?: GPUStatusScalar;
  /** Required with radius-cut. One when the probe certifies a full Euclidean MST. */
  euclideanMinimumSpanningTreeVerified?: GPUStatusScalar;
};

export type GPUPointMinimumSpanningForestOutput = GPUCompactOutput & {
  /**
   * ids identify input edge rows or, on the point route, directed CSR candidate slots.
   * Rows are in (weight, lower endpoint, higher endpoint, source slot) order.
   */
  ids: GraphDataView<'uint32'>;
  /** Canonical lower/higher vertex indices, one pair per edge slot. */
  endpoints: GraphDataView<'uint32x2'>;
  weights: GraphDataView<'float32'>;
  /** One finite H0 pair per emitted edge: (0, weight). Essential classes have no finite pair. */
  persistencePairs: GraphDataView<'float32x2'>;
  /**
   * Smallest vertex in the inclusive threshold component of each vertex, using the full incumbent.
   * An inadmissible raw distanceThreshold parameter publishes 0xffffffff for each row.
   */
  clusterLabels: GraphDataView<'uint32'>;
  status: GPUPointMinimumSpanningForestStatus;
};

export type GPUPointMinimumSpanningForestProps = {
  id?: string;
  input: GPUPointMinimumSpanningForestInput;
  /** Packed float32 words from getGPUPointMinimumSpanningForestParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Boruvka merge rounds, from zero to ceil(log2(vertexCount)) + 1. Defaults to that bound. */
  maximumIterations?: number;
  output: GPUPointMinimumSpanningForestOutput;
};

const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'componentCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'complete',
  'cutPropertyVerified',
  'euclideanMinimumSpanningTreeVerified'
] as const;
/** Two stable radix sorts, compaction, and the fixed input and publication nodes. */
const FOREST_FIXED_NODE_ALLOWANCE = 320;
/** Indexed kNN includes grid build, sort, and scans. */
const NEIGHBOR_SEARCH_NODE_ALLOWANCE = 256;
/** Gates, initialization, selection, hooks, relabeling and the next crossing-edge test. */
const BORUVKA_ROUND_FIXED_NODE_COUNT = 6;
/** Bounded merge-tree splice dispatches, plus threshold labeling and optional verification. */
const MERGE_TREE_FIXED_NODE_ALLOWANCE = 32;

/**
 * Deterministic Boruvka forest of a caller edge list or the undirected planar kNN graph.
 * It is an exact MSF of the available graph after convergence. It equals a full Euclidean MST
 * when the kNN graph contains one, which the optional radius-cut check can certify. Point
 * weights are rounded to float32 after comparing the exact squared norm to float32 midpoints.
 * The kNN search uses one power-of-two scale. Sparse searches clear status.complete when
 * the scale cannot keep squared differences normal or the exact boundary check finds a closer
 * omitted neighbor (including the ID tie break). A close boundary may require scanning all points
 * for that row. The radius certificate uses exact squared
 * distances on a common dyadic lattice with 30-bit coordinate magnitudes, and is withheld if the
 * lattice or the forest's exact weight order is unsuitable. Invalid point rows stay isolated,
 * malformed edge rows are omitted, and self loops are ignored.
 *
 * Compile-time: input route, neighbor count, visibility of verification outputs, vertex count,
 * edge and output capacities, spatial context and maximumIterations.
 * Per-frame: point or edge contents and both parameter words.
 */
export class GPUPointMinimumSpanningForest implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUPointMinimumSpanningForestProps;
  private readonly vertexCount: number;
  private readonly edgeCount: number;
  private readonly maximumIterations: number;

  constructor(props: GPUPointMinimumSpanningForestProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'input',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? POINT_SPANNING_FOREST_OPERATION;
    const inputFields = captured.input;
    const inputKind = inputFields?.kind;
    validateRequirement(
      id,
      inputKind === 'points' || inputKind === 'edges',
      "input.kind must be 'points' or 'edges'"
    );
    const input =
      inputKind === 'points'
        ? {
            kind: 'points' as const,
            ...captureConstructionFields(inputFields, [
              'positions',
              'spatialContext',
              'neighborCount',
              'verification'
            ])
          }
        : {
            kind: 'edges' as const,
            ...captureConstructionFields(inputFields, ['vertexCount', 'endpoints', 'weights'])
          };
    validateRequirement(
      id,
      Boolean(captured.output),
      'output must contain the caller-owned result views'
    );
    const outputFields = captureConstructionFields(captured.output, [
      'ids',
      'endpoints',
      'weights',
      'persistencePairs',
      'clusterLabels',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.status),
      'output.status must contain the named uint32 scalars'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS)
    });
    validateSinglePackedView(captured.parameters, ['float32'], `${id} parameters`);
    validateViewLength(
      id,
      'parameters',
      captured.parameters,
      GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH
    );

    let vertexCount: number;
    let edgeCount: number;
    const verifies = input.kind === 'points' && input.verification === 'radius-cut';
    if (input.kind === 'points') {
      validateSinglePackedView(input.positions, ['float32x2'], `${id} input.positions`);
      vertexCount = input.positions.length;
      validateCapacity(
        id,
        'input.positions length',
        vertexCount,
        1,
        GPU_POINT_SPANNING_FOREST_MAXIMUM_VERTEX_COUNT
      );
      validateCapacity(
        id,
        'input.neighborCount',
        input.neighborCount,
        1,
        GPU_NEIGHBOR_SEARCH_MAXIMUM_K
      );
      validateRequirement(
        id,
        input.verification === undefined || verifies,
        "input.verification must be omitted or 'radius-cut'"
      );
      if (verifies) {
        validateCapacity(
          id,
          'input.positions length with radius-cut verification',
          vertexCount,
          1,
          GPU_POINT_SPANNING_FOREST_MAXIMUM_VERIFICATION_POINT_COUNT
        );
      }
      validateRequirement(
        id,
        input.spatialContext === undefined || input.spatialContext?.coordinateSpace === 'planar',
        "input.spatialContext.coordinateSpace must be 'planar'"
      );
      input.spatialContext = resolveGPUSpatialContext(id, input.spatialContext, {
        coordinateSpaces: ['planar'],
        measure: 'distance'
      });
      input.neighborCount = Math.min(input.neighborCount, Math.max(1, vertexCount - 1));
      edgeCount = vertexCount * input.neighborCount;
    } else {
      vertexCount = input.vertexCount;
      validateCapacity(
        id,
        'input.vertexCount',
        vertexCount,
        1,
        GPU_POINT_SPANNING_FOREST_MAXIMUM_VERTEX_COUNT
      );
      validateSinglePackedView(input.endpoints, ['uint32x2'], `${id} input.endpoints`);
      validateSinglePackedView(input.weights, ['float32'], `${id} input.weights`);
      edgeCount = input.endpoints.length;
      validateViewLength(id, 'input.weights', input.weights, edgeCount);
    }
    validateCapacity(
      id,
      'input edge capacity',
      edgeCount,
      0,
      GPU_POINT_SPANNING_FOREST_MAXIMUM_EDGE_COUNT
    );
    const roundBound = Math.ceil(Math.log2(vertexCount)) + 1;
    const maximumIterations = captured.maximumIterations ?? roundBound;
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, roundBound);

    validateCompactOutput(id, output);
    for (const field of ['endpoints', 'persistencePairs', 'weights', 'clusterLabels'] as const) {
      const format = {
        endpoints: 'uint32x2',
        persistencePairs: 'float32x2',
        weights: 'float32',
        clusterLabels: 'uint32'
      } as const;
      validateSinglePackedView(output[field], [format[field]], `${id} output.${field}`);
      validateViewLength(
        id,
        `output.${field}`,
        output[field],
        field === 'clusterLabels' ? vertexCount : output.ids.length
      );
    }
    for (const name of STATUS_FIELDS) {
      const verificationField =
        name === 'cutPropertyVerified' || name === 'euclideanMinimumSpanningTreeVerified';
      const status = output.status[name];
      if (verificationField && !verifies) {
        validateRequirement(
          id,
          status === undefined,
          `output.status.${name} requires input.verification 'radius-cut'`
        );
      } else {
        validateViewLength(id, `output.status.${name}`, status!, 1);
        validateSinglePackedView(status!, ['uint32'], `${id} output.status.${name}`);
      }
    }

    const capturedProps = Object.freeze({...captured, input: Object.freeze(input), output});
    const {inputs, outputs} = getViewPorts(capturedProps);
    validateDisjointWritableViews(id, outputs);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.id = id;
    this.props = capturedProps;
    this.vertexCount = vertexCount;
    this.edgeCount = edgeCount;
    this.maximumIterations = maximumIterations;
    this.estimatedCommandNodeCount =
      FOREST_FIXED_NODE_ALLOWANCE +
      (input.kind === 'points' ? NEIGHBOR_SEARCH_NODE_ALLOWANCE : 0) +
      maximumIterations * (BORUVKA_ROUND_FIXED_NODE_COUNT + roundBound) +
      MERGE_TREE_FIXED_NODE_ALLOWANCE +
      2 * getBoundedMergeTreeSpliceRoundCount(2 * vertexCount) +
      4 * roundBound;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, vertexCount, edgeCount, maximumIterations} = this;
    const {inputs, outputs} = getViewPorts(props);
    const ports = {...inputs, ...outputs};
    validateGraphViewsBelongToGraph(id, graph, Object.values(ports));
    validateGraphChunkBindingRanges(graph, id, ports);
    if (props.input.kind === 'points') {
      const searchNeighborCount = getForestSearchNeighborCount(
        vertexCount,
        props.input.neighborCount
      );
      const plan = getGPUNeighborSearchExecutionPlan(
        {
          mode: 'knn',
          searchStructure: 'grid',
          targetRowCount: vertexCount,
          gridSize: getForestSearchGridSize(vertexCount),
          neighborCount: searchNeighborCount,
          includeInvalidCount: true,
          distanceCapacity: vertexCount * searchNeighborCount
        },
        graph.device.limits
      );
      for (const constraint of plan.constraints) {
        validateRequirement(
          id,
          constraint.satisfied,
          `input.positions kNN ${constraint.name} needs ${constraint.received} bytes; device limit ${constraint.maximum}`
        );
      }
    }
    for (const [name, bytes] of [
      ['edge scratch', Math.max(1, edgeCount) * 4],
      ['merge tree child table', (vertexCount + Math.min(vertexCount - 1, edgeCount)) * 8],
      [
        'verification ancestor table',
        props.input.kind === 'points' && props.input.verification
          ? 2 * vertexCount * (Math.ceil(Math.log2(2 * vertexCount)) + 1) * 4
          : 0
      ]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        bytes,
        'reduce the input size or neighborCount'
      );
      validateRequirement(
        id,
        bytes <= graph.device.limits.maxBufferSize,
        `${name} needs ${bytes} bytes; device maxBufferSize is ${graph.device.limits.maxBufferSize}`
      );
    }
    return getPointSpanningForestNodes(graph, {
      ...props,
      id,
      vertexCount,
      edgeCount,
      maximumIterations
    });
  }
}

function getViewPorts(props: GPUPointMinimumSpanningForestProps) {
  const {input, output, parameters} = props;
  const inputs = {
    parameters,
    ...(input.kind === 'points'
      ? {'input.positions': input.positions}
      : {'input.endpoints': input.endpoints, 'input.weights': input.weights})
  };
  const outputs = {
    'output.ids': output.ids,
    'output.endpoints': output.endpoints,
    'output.weights': output.weights,
    'output.persistencePairs': output.persistencePairs,
    'output.clusterLabels': output.clusterLabels,
    ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]]))
  };
  return {inputs, outputs};
}
