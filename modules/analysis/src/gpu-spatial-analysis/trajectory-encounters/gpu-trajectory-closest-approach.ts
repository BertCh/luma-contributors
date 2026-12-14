// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TRAJECTORY_MAXIMUM_CANDIDATE_CAPACITY} from '../trajectory-analysis/trajectory-counts-wgsl';
import {
  validateTrajectoryBindings,
  validateTrajectoryOutputRanges,
  validateTrajectoryWritableDispatches
} from '../trajectory-analysis/trajectory-binding-validation';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {createFillNode, createPublishNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createSaturatedCountScanNodes} from '../../analysis-core/kernels/scan-total';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUTrajectoryGeometryFields} from '../../analysis-core/contracts/index';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  CLOSEST_APPROACH_ENTRY_WORDS,
  CLOSEST_APPROACH_HIT_VALUE_WORDS,
  CLOSEST_APPROACH_HIT_WORDS,
  CLOSEST_APPROACH_SEGMENT_WORDS,
  CLOSEST_APPROACH_STATE_WORDS,
  createClosestApproachEntriesNode,
  createClosestApproachEntryClearNode,
  createClosestApproachPairsNode,
  createClosestApproachReduceNodes,
  createClosestApproachRowSkipNode,
  createClosestApproachSegmentsNode,
  createClosestApproachSortedHitsNode,
  createClosestApproachSortKeyNode,
  createClosestApproachStatusNode,
  type ClosestApproachShape
} from './closest-approach-kernels';
import {
  getKeyBitCount,
  resolveGPUTrajectoryTemporalContext,
  snapshotTrajectoryTemporalContext
} from '../trajectory-analysis/trajectory-common';

/** Spatial contexts supported by this distance-measuring operation. */
const SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
} as const);

const OPERATION = 'GPUTrajectoryClosestApproach';

/**
 * Capacity-bounded pair list of {@link GPUTrajectoryClosestApproach}: a {@link GPUCompactOutput}
 * (`ids` holds the lower track index of each pair) with optional per-pair columns, each with
 * exactly `ids.length` rows. Pairs are ordered by `(track, partner)` with `track < partner`. Rows at
 * and after `count` hold `0xffffffff` for IDs and 0 for values. Times use the declared timestamp unit relative to the
 * first sample of the lower track (`ids`), like the event times of `GPUZoneEvents`.
 */
export type GPUTrajectoryClosestApproachPairs = GPUCompactOutput & {
  /** Optional higher track index of each pair. */
  partners?: GraphDataView<'uint32'>;
  /** Optional smallest distance between the two tracks over their common time, at most `distance`. */
  minimumDistances?: GraphDataView<'float32'>;
  /** Optional time of the smallest distance (the earliest when tied). */
  closestTimes?: GraphDataView<'float32'>;
  /** Optional first time at which the tracks are within `distance` of each other. */
  firstTimes?: GraphDataView<'float32'>;
  /** Optional total time during which the tracks are within `distance`. */
  durations?: GraphDataView<'float32'>;
};

/** Caller-owned outputs of {@link GPUTrajectoryClosestApproach}. */
export type GPUTrajectoryClosestApproachOutput = {
  /** Bounded pair list. `pairs.status.overflow` is 1 only when the pair capacity is too small. */
  pairs: GPUTrajectoryClosestApproachPairs;
  /** One-row status words. After either overflow, pairs may be missing or incomplete. */
  status: {
    /**
     * 1 when the space-time cell entries exceeded `entryCapacity`, or a segment covers more than
     * 4096 cells (raise `cellSize` or `timeCellSize`).
     */
    entryOverflow: GraphDataView<'uint32'>;
    /** 1 when the segment-pair hits exceeded `hitCapacity`. */
    hitOverflow: GraphDataView<'uint32'>;
    /**
     * Optional one row, the status vocabulary of `GPUCandidateStatusPort` and of
     * `GPUTrajectoryEncounters`: 1 when `entryOverflow` or `hitOverflow` is 1 (candidate-stage
     * incompleteness), else 0.
     */
    candidateOverflow?: GraphDataView<'uint32'>;
  };
};

/**
 * Properties for {@link GPUTrajectoryClosestApproach}.
 *
 * Per-frame (no recompile): the contents of every input buffer, including `distance`.
 * Compile-time: view lengths, `cellSize`, `timeCellSize`, `entryCapacity`, `hitCapacity`, the pair
 * capacity, the timestamp format and which optional views are present.
 */
export type GPUTrajectoryClosestApproachProps = GPUTrajectoryGeometryFields & {
  /** Prefix for generated node and transient IDs. Defaults to `'trajectory-closest-approach'`. */
  id?: string;
  /**
   * Planar only (the default). A longitude-latitude context throws: project positions first, for
   * example with `createGPULocalFrame` and `GPULocalFrameProjection`, and pass the frame's context.
   */
  spatialContext?: GPUSpatialContext;
  /** Optional per-track flags, `trackCount` rows. Zero ignores the track. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Per-frame distance in position units, one float32 row. Two tracks are an encounter while
   * their linearly interpolated positions are at most this far apart. Negative, NaN or infinite
   * matches nothing.
   */
  distance: GraphDataView<'float32'>;
  /**
   * Optional per-frame gap limit, read from the first float32 row in the timestamps' unit. A segment whose
   * duration is longer than the limit is not linear motion and is skipped (it adds no hits and no
   * cell entries, so a long gap cannot raise `entryOverflow`); a duration equal to the limit is
   * still bridged. Int64 durations are compared exactly with the represented float32 limit.
   * Omission or a finite nonpositive value disables the cutoff. For Int64 timestamps, NaN and
   * negative infinity also disable the cutoff, and positive infinity admits every duration.
   * Supply a finite limit for float32 timestamps.
   */
  maximumGap?: GraphDataView<'float32'>;
  /**
   * Compile-time spatial cell width of the space-time grid, in position units. Cells of about the
   * typical `distance` plus segment length keep the per-cell candidate lists short. A segment may
   * cover at most 4096 cells (counting time cells); more raises `entryOverflow`.
   */
  cellSize: number;
  /** Compile-time time cell length of the space-time grid, in the declared timestamp unit. */
  timeCellSize: number;
  /**
   * Maximum `(cell, segment)` entries per encoding; also the sorted entry scratch length. Its
   * 16-byte records must fit one storage binding of the device (8388608 entries on a default
   * device, checked when the nodes are declared).
   */
  entryCapacity: number;
  /**
   * Maximum `(segment, segment)` hits per encoding. The hit table stores 28 bytes per hit,
   * allowing at most 4,793,490 hits with a 128 MiB storage binding. A separate sorted value
   * table stores 20 bytes per hit and must also fit a storage binding.
   */
  hitCapacity: number;
  /** Caller-owned pair list and status. */
  output: GPUTrajectoryClosestApproachOutput;
};

/**
 * Finds continuous-time encounters between linearly moving planar tracks with float32 or signed
 * Int64 timestamps, using exact Int64 duration comparisons against the stored float32 gap limit.
 *
 * This answers the MobilityDB `tdwithin` / `nearestApproachDistance` question on the raw samples.
 * Two tracks are an encounter while their positions at the same instant are at most `distance` apart.
 *
 * Unlike the clock (bucket) mode of `GPUTrajectoryEncounters` and `addClockEncounters`, which
 * compares positions only at shared bucket instants and misses tracks that pass each other between
 * buckets, this solves the closest point of approach of every pair of overlapping segments.
 * Use the clock mode as a fast preview over resampled tables, and this contributor to test the
 * motion between samples.
 *
 * Composition: one kernel turns every sample row into a segment to the next sample of its track
 * with a space-time box (`x`, `y` padded by half the distance, time measured from row 0), counts
 * the cells of a hashed space-time grid (`cellSize` by `cellSize` by `timeCellSize`) that the box
 * covers, a saturated count scan gives the entry offsets and total, and one kernel writes a
 * `(cell hash, segment, cell)` entry per covered cell up to capacity. `GPUSort` sorts those entries.
 * Each entry tests the later entries of its cell
 * that belong to other tracks; a segment pair is tested once, in the cell that holds the minimum
 * corner of its box intersection. The test solves the separation `D + V tau` over the common time
 * interval: closest approach at `tau = -(D . V) / |V|^2` and time within the distance between the
 * roots of `|D + V tau|^2 = distance^2`. Hits are sorted by `(track, partner, enter time)`, runs
 * are compacted with `GPUCompaction`, and reduction kernels write the per-pair minimum distance,
 * its time, the first enter time and the total time within the distance. Segment overlap is
 * decided in the timestamp encoding. The candidate boxes use padded float32 times relative to row
 * 0. Ill-scaled intervals use a local clock and scaled line-circle projections. Their durations
 * are accumulated independently of the float32 first and closest times relative to the lower
 * track's first sample.
 * A recovered local root is rounded before adding the track-relative base, so event times
 * within the root's rounding error of a float32 midpoint can round to the adjacent word.
 * Duration uses float32 summation in published entry-time order. Hits sharing an entry-time
 * word can sum in reservation order and lose small contributions beside much longer hits.
 * The chord calculation retains at most 512 significant bits in its integer intermediates.
 * Endpoint membership can lose a residual beyond that span, including for finite inputs.
 * Maximum-gap admission compares the exact Int64 duration with the supplied float32 limit in
 * timestamp units. The float32 timestamp route compares the existing float32 difference.
 *
 * Bounds: `entryCapacity` (cell entries) and `hitCapacity` (segment-pair hits) are scratch
 * capacities reported in `output.status`; `output.pairs.status.overflow` reports the pair capacity.
 */
export class GPUTrajectoryClosestApproach implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUTrajectoryClosestApproachProps;
  /** Resolved coordinate context; always planar. */
  readonly spatialContext: GPUSpatialContext;
  /** Number of tracks. */
  readonly trackCount: number;

  constructor(input: GPUTrajectoryClosestApproachProps) {
    const fields = captureConstructionFields(input, [
      'id',
      'positions',
      'timestamps',
      'trackOffsets',
      'spatialContext',
      'temporalContext',
      'mask',
      'distance',
      'maximumGap',
      'cellSize',
      'timeCellSize',
      'entryCapacity',
      'hitCapacity',
      'output'
    ]);
    const id = fields.id ?? 'trajectory-closest-approach';
    const {pairs: declaredPairs, status: declaredStatus} = captureConstructionFields(
      fields.output,
      ['pairs', 'status']
    );
    validateRequirement(id, Boolean(declaredPairs), 'output.pairs is required');
    const {status: declaredPairStatus, ...columns} = captureConstructionFields(declaredPairs, [
      'ids',
      'partners',
      'minimumDistances',
      'closestTimes',
      'firstTimes',
      'durations',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(declaredPairStatus) && typeof declaredPairStatus === 'object',
      'output.pairs.status must contain count and overflow uint32 views',
      {
        code: 'MISSING_PROP',
        path: 'output.pairs.status',
        received: declaredPairStatus,
        expected: {required: ['count', 'overflow']}
      }
    );
    validateRequirement(id, Boolean(declaredStatus), 'output.status is required');
    const props = {
      ...fields,
      spatialContext:
        fields.spatialContext && snapshotConstructionSpatialContext(fields.spatialContext),
      temporalContext: snapshotTrajectoryTemporalContext(fields.temporalContext),
      output: {
        pairs: {
          ...columns,
          status: captureWritableStatusFields(
            id,
            declaredPairStatus,
            ['count', 'overflow', 'candidateOverflow', 'requiredCount'],
            'output.pairs.status'
          )
        },
        status: captureWritableStatusFields(id, declaredStatus, [
          'entryOverflow',
          'hitOverflow',
          'candidateOverflow'
        ])
      }
    };
    this.id = id;
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.timestamps, ['float32', 'uint32x2'], `${id} timestamps`);
    validateSinglePackedView(props.trackOffsets, ['uint32'], `${id} trackOffsets`);
    if (props.timestamps.length !== props.positions.length) {
      throw new Error(`${id} timestamps length must equal positions length`);
    }
    if (props.trackOffsets.length < 2) {
      throw new Error(`${id} trackOffsets must contain at least two rows`);
    }
    this.trackCount = props.trackOffsets.length - 1;
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      if (props.mask.length !== this.trackCount) {
        throw new Error(`${id} mask length must equal the track count`);
      }
    }
    validateSinglePackedView(props.distance, ['float32'], `${id} distance`);
    if (props.distance.length < 1) {
      throw new Error(`${id} distance must contain one float32 row`);
    }
    if (props.maximumGap) {
      validateSinglePackedView(props.maximumGap, ['float32'], `${id} maximumGap`, id);
      validateRequirement(
        id,
        props.maximumGap.length >= 1,
        'maximumGap must contain at least one row'
      );
    }
    resolveGPUTrajectoryTemporalContext(id, props.timestamps, props.temporalContext);
    for (const [name, value] of [
      ['cellSize', props.cellSize],
      ['timeCellSize', props.timeCellSize]
    ] as const) {
      if (!(Number.isFinite(Math.fround(value)) && Math.fround(value) > 0)) {
        throw new Error(`${id} ${name} must be a positive finite number`);
      }
    }
    validateCapacity(
      id,
      'entryCapacity',
      props.entryCapacity,
      1,
      TRAJECTORY_MAXIMUM_CANDIDATE_CAPACITY
    );
    validateCapacity(
      id,
      'hitCapacity',
      props.hitCapacity,
      1,
      TRAJECTORY_MAXIMUM_CANDIDATE_CAPACITY
    );
    const {pairs, status} = props.output;
    for (const [path, view, required] of [
      ['output.status.entryOverflow', status.entryOverflow, true],
      ['output.status.hitOverflow', status.hitOverflow, true],
      ['output.status.candidateOverflow', status.candidateOverflow, false],
      ['output.pairs.status.count', pairs.status.count, true],
      ['output.pairs.status.overflow', pairs.status.overflow, true],
      ['output.pairs.status.candidateOverflow', pairs.status.candidateOverflow, false],
      ['output.pairs.status.requiredCount', pairs.status.requiredCount, false]
    ] as const) {
      if (!required && view === undefined) continue;
      validateRequirement(
        id,
        view?.format === 'uint32' && view.length === 1,
        `${path} must contain exactly one uint32 row`
      );
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
    }
    validateSinglePackedView(pairs.ids, ['uint32'], {id, contributor: id}, 'output.pairs.ids');
    const capacity = pairs.ids.length;
    for (const [name, view, format] of [
      ['partners', pairs.partners, 'uint32'],
      ['minimumDistances', pairs.minimumDistances, 'float32'],
      ['closestTimes', pairs.closestTimes, 'float32'],
      ['firstTimes', pairs.firstTimes, 'float32'],
      ['durations', pairs.durations, 'float32']
    ] as const) {
      if (view) {
        validateSinglePackedView(view, [format], `${id} pairs.${name}`);
        if (view.length !== capacity) {
          throw new Error(`${id} pairs.${name} length must equal the capacity`);
        }
      }
    }
    const publishWrites = {
      'output.pairs.status.count': pairs.status.count,
      'output.pairs.status.overflow': pairs.status.overflow,
      'output.pairs.status.candidateOverflow': pairs.status.candidateOverflow,
      'output.pairs.status.requiredCount': pairs.status.requiredCount
    };
    // Only publication reads a caller output. The other kernels that write outputs read scratch.
    validateWritableBuffersDisjointFromReadOnly(id, publishWrites, {
      'output.status.candidateOverflow': pairs.status.candidateOverflow
        ? status.candidateOverflow
        : undefined
    });
    validateTrajectoryOutputRanges(this.id, this.props.output);
    validateTrajectoryWritableDispatches(id, [
      {ids: pairs.ids, partners: pairs.partners},
      {
        minimumDistances: pairs.minimumDistances,
        closestTimes: pairs.closestTimes,
        firstTimes: pairs.firstTimes,
        durations: pairs.durations
      },
      {...props.output.status},
      publishWrites
    ]);
    validateGraphOutputsDisjointFromInputs(id, this.getOutputs(), this.getInputs());
  }

  private getInputs(): (GraphDataView | undefined)[] {
    const {props} = this;
    return [
      props.positions,
      props.timestamps,
      props.trackOffsets,
      props.mask,
      props.distance,
      props.maximumGap
    ];
  }

  private getOutputs(): (GraphDataView | undefined)[] {
    const {pairs, status} = this.props.output;
    return [
      pairs.ids,
      pairs.status.count,
      pairs.status.overflow,
      pairs.status.candidateOverflow,
      pairs.status.requiredCount,
      pairs.partners,
      pairs.minimumDistances,
      pairs.closestTimes,
      pairs.firstTimes,
      pairs.durations,
      status.entryOverflow,
      status.hitOverflow,
      status.candidateOverflow
    ];
  }

  /** Returns the segment, grid, entry sort, pair test, hit sort, run and reduction nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTrajectoryBindings(graph, this.id, this.props);
    const {id, props, trackCount} = this;
    const {pairs, status} = props.output;
    validateGraphViewsBelongToGraph(id, graph, [...this.getInputs(), ...this.getOutputs()]);
    const rowCount = props.positions.length;
    // Each scratch table is one storage binding on this device.
    for (const [name, byteLength, hint] of [
      ['segment records', rowCount * CLOSEST_APPROACH_SEGMENT_WORDS * 4, 'split the tracks'],
      [
        'cell entries',
        props.entryCapacity * CLOSEST_APPROACH_ENTRY_WORDS * 4,
        'lower entryCapacity'
      ],
      ['segment-pair hits', props.hitCapacity * CLOSEST_APPROACH_HIT_WORDS * 4, 'lower hitCapacity']
    ] as const) {
      validateGPUStorageBindingByteLength(graph.device, id, name, byteLength, hint);
    }
    const shape: ClosestApproachShape = {
      rowCount,
      trackCount,
      cellSize: props.cellSize,
      timeCellSize: props.timeCellSize,
      entryCapacity: props.entryCapacity,
      hitCapacity: props.hitCapacity,
      pairCapacity: pairs.ids.length,
      isWordMode: props.timestamps.format === 'uint32x2'
    };
    const u32 = (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', Math.max(length, 1));
    const f32 = (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'float32', Math.max(length, 1));
    const state = u32('state', CLOSEST_APPROACH_STATE_WORDS);
    const candidateOverflow = status.candidateOverflow ?? u32('candidate-overflow', 1);
    const segmentRecords = u32('segment-records', rowCount * CLOSEST_APPROACH_SEGMENT_WORDS);
    const segmentCounts = u32('segment-counts', rowCount);
    const segmentStarts = u32('segment-starts', rowCount);
    const entryKeys = u32('entry-keys', props.entryCapacity);
    const entryIdentity = u32('entry-identity', props.entryCapacity);
    const entryRecords = u32('entry-records', props.entryCapacity * CLOSEST_APPROACH_ENTRY_WORDS);
    const sortedEntryKeys = u32('sorted-entry-keys', props.entryCapacity);
    const sortedEntries = u32('sorted-entries', props.entryCapacity);
    const hits = u32('hits', props.hitCapacity * CLOSEST_APPROACH_HIT_WORDS);
    const rowSkip = props.maximumGap ? u32('row-skip', rowCount) : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [
      ...(props.maximumGap && rowSkip
        ? [
            createClosestApproachRowSkipNode<Parameters>(graph, {
              id: `${id}-row-skip`,
              shape,
              timestamps: props.timestamps,
              trackOffsets: props.trackOffsets,
              trackValid: props.mask,
              maximumGap: props.maximumGap,
              rowSkip
            })
          ]
        : []),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear`,
        operation: OPERATION,
        view: state,
        type: 'u32',
        value: '0u'
      }),
      createClosestApproachSegmentsNode<Parameters>(graph, {
        id: `${id}-segments`,
        shape,
        positions: props.positions,
        timestamps: props.timestamps,
        trackOffsets: props.trackOffsets,
        trackValid: props.mask,
        distance: props.distance,
        rowSkip,
        segmentRecords,
        segmentCounts,
        state
      }),
      ...createSaturatedCountScanNodes<Parameters>(graph, {
        id: `${id}-entry`,
        operation: OPERATION,
        counts: segmentCounts,
        offsets: segmentStarts,
        rowCount,
        total: state,
        totalRow: 1
      }),
      createClosestApproachEntryClearNode<Parameters>(graph, {
        id: `${id}-entry-clear`,
        entryKeys,
        entryIdentity
      }),
      createClosestApproachEntriesNode<Parameters>(graph, {
        id: `${id}-entries`,
        shape,
        segmentRecords,
        segmentCounts,
        segmentStarts,
        entryKeys,
        entryRecords
      }),
      ...new GPUSort({
        id: `${id}-entry-sort`,
        keys: entryKeys,
        values: entryIdentity,
        outputKeys: sortedEntryKeys,
        outputValues: sortedEntries
      }).getCommandNodes(graph),
      createClosestApproachPairsNode<Parameters>(graph, {
        id: `${id}-pairs`,
        shape,
        sortedEntries,
        entryRecords,
        segmentRecords,
        positions: props.positions,
        timestamps: props.timestamps,
        distance: props.distance,
        state,
        hits
      })
    ];

    // Stable LSD chain: enter time, then partner, then track gives (track, partner, enter) order.
    const capacity = props.hitCapacity;
    const identity = u32('hit-identity', capacity);
    const trackBits = getKeyBitCount(trackCount);
    let order: GraphDataView<'uint32'> | undefined;
    let sortedLow: GraphDataView<'uint32'> | undefined;
    for (const [variant, keyBits] of [
      ['enter', 32],
      ['high', trackBits],
      ['low', trackBits]
    ] as const) {
      const keys = u32(`${variant}-keys`, capacity);
      const sortedKeys = u32(`${variant}-sorted-keys`, capacity);
      const nextOrder = u32(`${variant}-order`, capacity);
      nodes.push(
        createClosestApproachSortKeyNode<Parameters>(graph, {
          id: `${id}-${variant}-keys`,
          shape,
          variant,
          state,
          hits,
          order,
          identity: order ? undefined : identity,
          keys
        }),
        ...new GPUSort({
          id: `${id}-${variant}-sort`,
          keys,
          values: order ?? identity,
          outputKeys: sortedKeys,
          outputValues: nextOrder,
          keyBits
        }).getCommandNodes(graph)
      );
      order = nextOrder;
      sortedLow = sortedKeys;
    }
    // The loop always runs: the last pass sorts by the low track.
    const finalOrder = order as GraphDataView<'uint32'>;
    const finalLow = sortedLow as GraphDataView<'uint32'>;
    const sortedHigh = u32('sorted-high', capacity);
    const sortedValues = f32('sorted-values', capacity * CLOSEST_APPROACH_HIT_VALUE_WORDS);
    const runFlags = u32('run-flags', capacity);
    const rowIds = u32('row-ids', capacity);
    const runStarts = u32('run-starts', capacity);
    const runCount = u32('run-count', 1);
    nodes.push(
      createClosestApproachSortedHitsNode<Parameters>(graph, {
        id: `${id}-sorted-hits`,
        shape,
        state,
        order: finalOrder,
        hits,
        sortedLow: finalLow,
        sortedHigh,
        sortedValues,
        flags: runFlags,
        rowIds
      }),
      ...new GPUCompaction({
        id: `${id}-runs`,
        input: rowIds,
        flags: runFlags,
        output: runStarts,
        count: runCount
      }).getCommandNodes(graph),
      ...createClosestApproachReduceNodes<Parameters>(graph, {
        id: `${id}-reduce`,
        shape,
        state,
        runStarts,
        runCount,
        sortedLow: finalLow,
        sortedHigh,
        sortedValues,
        columns: {
          ids: pairs.ids,
          partners: pairs.partners,
          minimumDistances: pairs.minimumDistances,
          closestTimes: pairs.closestTimes,
          firstTimes: pairs.firstTimes,
          durations: pairs.durations
        }
      }),
      createClosestApproachStatusNode<Parameters>(graph, {
        id: `${id}-status`,
        shape,
        state,
        entryOverflow: status.entryOverflow,
        hitOverflow: status.hitOverflow,
        candidateOverflow
      }),
      createPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount: runCount,
        output: pairs,
        candidateOverflowSources: pairs.status.candidateOverflow ? [candidateOverflow] : []
      })
    );
    return nodes;
  }
}

/** Bits needed to sort keys in `[0, maximumKey]`. */
