// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {addPreparedRecipe, scheduleRecipeStage} from '../recipes/prepared-recipe';
import {getTrajectoryBindingViews} from '../trajectory-analysis/trajectory-binding-validation';
import {snapshotTrajectoryTemporalContext} from '../trajectory-analysis/trajectory-common';
import {GPUTrajectoryResample} from '../trajectory-interpolation/gpu-trajectory-resample';
import {createClockBucketTimesNode} from './encounter-kernels';
import {captureTrajectoryEncounterHits} from './convoys/encounter-hit-output';
import {
  GPUTrajectoryEncounters,
  type GPUTrajectoryEncounterOutput,
  type GPUTrajectoryEncountersProps
} from './gpu-trajectory-encounters';
import type {GPUTrajectoryGeometryFields} from '../../analysis-core/contracts/index';

/**
 * Properties for {@link addClockEncounters}.
 *
 * The encounter options (`distance`, `cellSize`, `bounds`, `hitCapacity`, `output`) are those of
 * {@link GPUTrajectoryEncountersProps}. The recipe manages `samples`, `trackCount` and `mask`.
 * Per-frame (no recompile): every input buffer, `clock` (start and step) and
 * `distance`. Compile-time: view lengths, `bucketCount`, `cellSize`, `bounds`, `hitCapacity`, the
 * output capacity, and the time format.
 */
export type AddClockEncountersProps = GPUTrajectoryGeometryFields &
  Omit<
    GPUTrajectoryEncountersProps,
    'samples' | 'trackCount' | 'bucketCount' | 'mask' | 'bucketTimes' | 'output'
  > & {
    /** Prefix for generated node and transient IDs. Defaults to `'clock-encounters'`. */
    id?: string;
    /**
     * Per-frame shared clock: float32 from `getGPUTrajectoryClockParameterValues` for float32
     * timestamps, or uint32 from `getGPUTrajectoryClockWordParameterValues` for word timestamps.
     */
    clock: GraphDataView<'float32'> | GraphDataView<'uint32'>;
    /**
     * Optional per-frame gap limit (one float32 row, timestamps' unit) forwarded to the clock
     * resample: a bucket strictly inside a track interval longer than the limit reads the track as
     * absent. With Int64 timestamps the duration is compared exactly against the stored limit.
     * Omitted or 0 means no limit.
     */
    maximumGap?: GraphDataView<'float32'>;
    /** Number of clock buckets, the dense table width. Bucket `k` is `start + k * step`. */
    bucketCount: number;
    /**
     * Caller-owned outputs: the pair list and status of {@link GPUTrajectoryEncounterOutput}, plus
     * two optional dense views that are created internally when omitted.
     */
    output: GPUTrajectoryEncounterOutput & {
      /**
       * Optional, `bucketCount` rows, receiving the time of each bucket relative to the clock start
       * (`k * step`). Created internally when omitted and `pairs.firstTimes` needs it.
       */
      bucketTimes?: GraphDataView<'float32'>;
      /**
       * Optional, `trackCount * bucketCount` rows, receiving the shared-clock positions (NaN while a
       * track is absent). Created internally when omitted.
       */
      samples?: GraphDataView<'float32x2'>;
    };
  };

/** Result of {@link addClockEncounters}. */
export type ClockEncounters = {
  /** The shared-clock resample contributor that was added to the graph. */
  resample: GPUTrajectoryResample;
  /** The encounter contributor that was added to the graph. */
  encounters: GPUTrajectoryEncounters;
  /** Dense `[trackCount * bucketCount]` positions the encounters read. */
  samples: GraphDataView<'float32x2'>;
  /** Time of each bucket relative to the clock start, when it was requested or needed. */
  bucketTimes?: GraphDataView<'float32'>;
};

/**
 * Resamples every track onto one shared clock and finds encounters on it, in one call.
 *
 * Adds a `GPUTrajectoryResample` with `spacing: 'clock'` (every track is evaluated at the instants
 * `start + k * step`, NaN outside its own time range) and a `GPUTrajectoryEncounters` that reads
 * the result directly, so callers do not wire the dense table by hand. Changing the clock start
 * or step, or `distance`, only rewrites parameter buffers. The nodes are added to `graph` in
 * order. The recipe forwards `props.output.pairs` and optional per-bucket `props.output.hits`.
 *
 * Because absent samples are NaN, a pair only encounters while both tracks exist; `maximumGap`
 * extends "absent" to the interior of over-long data gaps. The same
 * discrete-approximation caveat as `GPUTrajectoryEncounters` applies: pick a clock step small
 * compared with the distance a track travels.
 *
 * @param graph Graph that receives the nodes.
 * @param props Inputs, clock and encounter options.
 * @returns The added contributors and the intermediate views.
 */
export function addClockEncounters<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: AddClockEncountersProps
): ClockEncounters {
  return addPreparedRecipe(graph, props, declareClockEncounters);
}

function declareClockEncounters<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: AddClockEncountersProps
): ClockEncounters {
  const id = props.id ?? 'clock-encounters';
  const {
    positions,
    timestamps,
    trackOffsets,
    clock,
    maximumGap,
    spatialContext: declaredSpatialContext,
    temporalContext: declaredTemporalContext,
    bucketCount,
    output,
    distance,
    cellSize,
    hitCapacity,
    bounds
  } = props;
  const spatialContext =
    declaredSpatialContext && snapshotConstructionSpatialContext(declaredSpatialContext);
  const temporalContext = snapshotTrajectoryTemporalContext(declaredTemporalContext);
  const {
    samples: outputSamples,
    bucketTimes: outputBucketTimes,
    pairs: outputPairs,
    hits: outputHits,
    status: outputStatus
  } = output;
  const pairs = {
    ...captureConstructionFields(outputPairs, [
      'ids',
      'partners',
      'firstBuckets',
      'minimumDistances',
      'bucketCounts',
      'firstTimes'
    ]),
    status: captureWritableStatusFields(
      id,
      outputPairs.status,
      ['count', 'overflow', 'candidateOverflow', 'requiredCount'],
      'output.pairs.status'
    )
  };
  const hits =
    outputHits === undefined ? undefined : captureTrajectoryEncounterHits(id, outputHits);
  const status = captureWritableStatusFields(id, outputStatus ?? {}, ['candidateOverflow']);
  const destinations = getTrajectoryBindingViews({
    output: {samples: outputSamples, bucketTimes: outputBucketTimes, pairs, hits, status}
  });
  const inputs = {positions, timestamps, trackOffsets, clock, maximumGap, distance};
  // Inputs can share storage with each other. Only compare an input to the recipe's destinations.
  validateDisjointWritableViews(id, destinations, {separateDispatches: true});
  for (const [name, view] of Object.entries(inputs)) {
    if (view) {
      validateDisjointWritableViews(
        id,
        {...destinations, [name]: view},
        {separateDispatches: true}
      );
    }
  }

  if (outputBucketTimes) {
    validateDisjointWritableViews(id, {clock, 'output.bucketTimes': outputBucketTimes});
    // The bucket-time dispatch binds clock read-only and bucketTimes writable: WebGPU rejects
    // one physical buffer in both usages even at disjoint byte ranges.
    validateGraphOutputsDisjointFromInputs(id, {'output.bucketTimes': outputBucketTimes}, {clock});
  }

  const trackCount = trackOffsets.length - 1;
  validateRequirement(id, trackCount >= 1, 'trackOffsets must contain at least two rows');
  const sampleCount = trackCount * bucketCount;
  const samples =
    outputSamples ??
    createTransientView(graph, `${id}-samples`, 'float32x2', Math.max(sampleCount, 1));
  const needsBucketTimes = Boolean(outputBucketTimes || pairs.firstTimes);
  const bucketTimes = needsBucketTimes
    ? (outputBucketTimes ??
      createTransientView(graph, `${id}-bucket-times`, 'float32', Math.max(bucketCount, 1)))
    : undefined;
  const resample = new GPUTrajectoryResample({
    id: `${id}-resample`,
    spatialContext,
    positions,
    timestamps,
    trackOffsets,
    temporalContext,
    sampleCount: bucketCount,
    spacing: 'clock',
    clock,
    maximumGap,
    output: {samples}
  });
  const encounters = new GPUTrajectoryEncounters({
    id: `${id}-encounters`,
    spatialContext,
    distance,
    cellSize,
    bounds: [...bounds],
    hitCapacity,
    samples,
    trackCount,
    bucketCount,
    bucketTimes,
    output: {pairs, hits, status}
  });
  scheduleRecipeStage(graph, () => {
    graph.add(resample);
    if (bucketTimes) {
      graph.add(
        createClockBucketTimesNode<Parameters>(graph, {
          id: `${id}-bucket-times`,
          isWordMode: timestamps.format === 'uint32x2',
          bucketCount,
          clock,
          bucketTimes
        })
      );
    }
    graph.add(encounters);
  });
  return {resample, encounters, samples, bucketTimes};
}
