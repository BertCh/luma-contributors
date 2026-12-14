// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompactPairPort} from '../../../analysis-core/contracts/ports';
import type {
  GPUBoundedResultStatusPort,
  GPUCompletenessStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCompactOutput} from '../../../analysis-core/kernels/gpu-contributor-types';
import {getWeakComponentForestNodeCount} from '../../../analysis-core/kernels/weak-component-forest';
import {
  validateTrajectoryBindings,
  validateTrajectoryWritableDispatches
} from '../../trajectory-analysis/trajectory-binding-validation';
import {
  CONVOY_DEFAULT_ID,
  CONVOY_MAXIMUM_BUCKET_COUNT,
  CONVOY_MAXIMUM_EDGE_CAPACITY,
  CONVOY_MAXIMUM_ITERATIONS,
  CONVOY_MAXIMUM_TRACK_COUNT,
  CONVOY_PARAMETER_WORD_COUNT
} from './convoy-parameters';
import {createTrajectoryConvoyNodes} from './convoy-kernels';

type WordView = GraphDataView<'uint32'>;

/** Unordered, undirected encounter observations on a shared bucket clock. */
export type GPUTrajectoryConvoyEdges = Omit<GPUCompactPairPort, 'status'> & {
  /** One bucket index per pair, with the same capacity as both endpoint columns. */
  buckets: WordView;
  /** Active prefix and source loss evidence. Omitted `complete` leaves source coverage unknown. */
  status: GPUCompactPairPort['status'] & GPUCompletenessStatusPort;
};

const OUTPUT_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'inputIncomplete'
] as const;

/** Caller-owned compact convoy rows in ascending `(firstBucket, lastBucket, lowest track row)`. */
export type GPUTrajectoryConvoyOutput = GPUCompactOutput & {
  /** Lowest original track row of each group. A track may identify more than one interval. */
  ids: WordView;
  /** First observed bucket, inclusive. */
  firstBuckets: WordView;
  /** Last observed bucket, inclusive. */
  lastBuckets: WordView;
  /** Bit `trackRow` is set for every original track in the convoy, including track row 31. */
  memberMasks: WordView;
  status: Required<
    Pick<
      GPUBoundedResultStatusPort,
      Exclude<(typeof OUTPUT_STATUS_FIELDS)[number], 'inputIncomplete'>
    >
  > & {
    /** One on source loss, malformed active edges, inconsistent cardinality or unusable parameters. */
    inputIncomplete: WordView;
  };
};

/** Properties for {@link GPUTrajectoryConvoys}. All views are single, packed uint32. */
export type GPUTrajectoryConvoysProps = {
  /** Unique graph prefix. Defaults to `'trajectory-convoys'`. */
  id?: string;
  /** Pair endpoints are stable original track row indices in `[0, trackCount)`. */
  edges: GPUTrajectoryConvoyEdges;
  /** Original track count, from 2 to 32. */
  trackCount: number;
  /** Number of buckets, from 1 to 64. Missing buckets must keep their indices. */
  bucketCount: number;
  /** Two per-frame words from `getGPUTrajectoryConvoyParameterValues`. */
  parameters: WordView;
  /** Weak-component budget, default `min(trackCount + 1, 32)`. */
  maximumIterations?: number;
  /** Caller-owned result columns with a common capacity, and one-row status views. */
  output: GPUTrajectoryConvoyOutput;
};

// Keep slack over the installed packed compaction's scan hierarchy, normalization and scatter.
const COMPACTION_NODE_ALLOWANCE = 16;
const MAXIMUM_FIXED_NODE_COUNT = 16;

/**
 * Finds spatially and temporally maximal consecutive-bucket convoys. A core track in a bucket
 * has at least `minimumGroupSize` distinct neighbors including itself. Core encounters connect
 * the core tracks into components. A non-core track joins the adjacent core component with the
 * lowest original core track row, or is excluded when it has no core neighbor. Border tracks
 * never connect core components.
 *
 * For each interval, the eligible groups are intersections of these bucket clusters. An
 * intersection is reported when it meets both thresholds and the same membership cannot extend
 * one bucket in either direction. An empty bucket breaks all groups.
 *
 * This operates on encounter observations: it measures no positions or elapsed timestamps.
 * The duration is a count of consecutive bucket indices. `firstBuckets` and `bucketCounts` from
 * all-time trajectory encounters cannot be used to reconstruct these observations.
 * Duplicate/reversed pairs are idempotent and self edges are ignored. Only the active prefix of
 * input and output columns is live. `status.candidateOverflow` includes capacity loss in the
 * input producer. `status.invalidCount` counts active rows with out-of-range endpoints or bucket
 * indices. `status.inputIncomplete = 1` suppresses all groups. On solver budget exhaustion the
 * result can contain provisional runs from the current forest. `status.complete = 1` certifies
 * the full discrete result under the documented border rule and requires `edges.status.complete = 1`.
 * Omitting that input view still allows results over the observed edges.
 *
 * Compile-time: counts, capacities, solver budget, and view layouts/presence. Per-frame: all
 * input view contents, including the minimum size and duration in `parameters`.
 */
export class GPUTrajectoryConvoys implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUTrajectoryConvoysProps>;
  private readonly maximumIterations: number;

  constructor(input: GPUTrajectoryConvoysProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'edges',
      'trackCount',
      'bucketCount',
      'maximumIterations',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? CONVOY_DEFAULT_ID;
    this.id = id;
    const {trackCount, bucketCount} = captured;
    validateCapacity(id, 'trackCount', trackCount, 2, CONVOY_MAXIMUM_TRACK_COUNT);
    validateCapacity(id, 'bucketCount', bucketCount, 1, CONVOY_MAXIMUM_BUCKET_COUNT);
    this.maximumIterations = captured.maximumIterations ?? Math.min(trackCount + 1, 32);
    validateCapacity(id, 'maximumIterations', this.maximumIterations, 1, CONVOY_MAXIMUM_ITERATIONS);

    validateRequirement(
      id,
      captured.edges != null && typeof captured.edges === 'object',
      'edges.status must supply count and overflow views'
    );
    validateRequirement(
      id,
      captured.output != null && typeof captured.output === 'object',
      'output.status must supply the convoy status views'
    );
    const edgeFields = captureConstructionFields(captured.edges, [
      'leftRows',
      'rightRows',
      'buckets',
      'status'
    ]);
    validateRequirement(
      id,
      edgeFields.status != null && typeof edgeFields.status === 'object',
      'edges.status must supply count and overflow views'
    );
    const edgeStatus = captureConstructionFields(edgeFields.status, [
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'complete'
    ]);
    const edges = Object.freeze({...edgeFields, status: edgeStatus});
    const outputFields = captureConstructionFields(captured.output, [
      'ids',
      'firstBuckets',
      'lastBuckets',
      'memberMasks',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null && typeof outputFields.status === 'object',
      'output.status must supply the convoy status views'
    );
    const output = Object.freeze({
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, OUTPUT_STATUS_FIELDS)
    });
    this.props = Object.freeze({...captured, edges, output});

    const inputViews = {
      'edges.leftRows': edges.leftRows,
      'edges.rightRows': edges.rightRows,
      'edges.buckets': edges.buckets,
      'edges.status.count': edgeStatus.count,
      'edges.status.overflow': edgeStatus.overflow,
      'edges.status.requiredCount': edgeStatus.requiredCount,
      'edges.status.candidateOverflow': edgeStatus.candidateOverflow,
      'edges.status.complete': edgeStatus.complete,
      parameters: captured.parameters
    };
    const outputViews: Record<string, WordView> = {
      'output.ids': output.ids,
      'output.firstBuckets': output.firstBuckets,
      'output.lastBuckets': output.lastBuckets,
      'output.memberMasks': output.memberMasks,
      ...Object.fromEntries(
        OUTPUT_STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]] as const)
      )
    };
    const identity = {id, contributor: 'GPUTrajectoryConvoys'};
    for (const [name, view] of Object.entries(inputViews)) {
      const optional =
        name === 'edges.status.requiredCount' ||
        name === 'edges.status.candidateOverflow' ||
        name === 'edges.status.complete';
      if (optional && view === undefined) continue;
      validateRequirement(id, view != null, `${name} must be one packed uint32 view`);
      validateSinglePackedView(view, ['uint32'], identity, name);
      if (name.startsWith('edges.status.')) validateViewLength(id, name, view, 1);
    }
    for (const [name, view] of Object.entries(outputViews)) {
      validateSinglePackedView(view, ['uint32'], identity, name);
      if (name.startsWith('output.status.')) validateViewLength(id, name, view, 1);
    }
    validateCapacity(
      id,
      'edges.leftRows.length',
      edges.leftRows.length,
      0,
      CONVOY_MAXIMUM_EDGE_CAPACITY
    );
    validateViewLength(id, 'edges.rightRows', edges.rightRows, edges.leftRows.length);
    validateViewLength(id, 'edges.buckets', edges.buckets, edges.leftRows.length);
    validateViewLength(id, 'parameters', captured.parameters, CONVOY_PARAMETER_WORD_COUNT);
    const maximumConvoyRows = bucketCount ** 2 * trackCount;
    validateCapacity(id, 'output.ids.length', output.ids.length, 0, maximumConvoyRows);
    validateViewLength(id, 'output.firstBuckets', output.firstBuckets, output.ids.length);
    validateViewLength(id, 'output.lastBuckets', output.lastBuckets, output.ids.length);
    validateViewLength(id, 'output.memberMasks', output.memberMasks, output.ids.length);
    const {status} = output;
    validateTrajectoryWritableDispatches(id, [
      {
        'output.ids': output.ids,
        'output.firstBuckets': output.firstBuckets,
        'output.lastBuckets': output.lastBuckets,
        'output.memberMasks': output.memberMasks
      },
      {
        'output.status.count': status.count,
        'output.status.overflow': status.overflow,
        'output.status.requiredCount': status.requiredCount
      },
      {
        'output.status.candidateOverflow': status.candidateOverflow,
        'output.status.inputIncomplete': status.inputIncomplete,
        'output.status.invalidCount': status.invalidCount
      },
      {
        'output.status.converged': status.converged,
        'output.status.iterationCount': status.iterationCount,
        'output.status.iterationLimitReached': status.iterationLimitReached,
        'output.status.complete': status.complete
      }
    ]);
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);

    this.estimatedCommandNodeCount =
      MAXIMUM_FIXED_NODE_COUNT +
      COMPACTION_NODE_ALLOWANCE +
      Math.floor(Math.log2(bucketCount)) +
      getWeakComponentForestNodeCount(bucketCount * trackCount, this.maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares topology, gated components, interval intersections and bounded publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTrajectoryBindings(graph, this.id, this.props);
    return createTrajectoryConvoyNodes(graph, this.id, this.props, this.maximumIterations);
  }
}
