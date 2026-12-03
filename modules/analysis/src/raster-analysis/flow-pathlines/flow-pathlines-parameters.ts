// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const FLOW_PATHLINES_OPERATION = 'GPUFlowPathlines';

/** One cooperative workgroup validates all snapshot times. */
export const GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT = 64;
/** Bounds serial midpoint integration work per path, ribbon edge pair or release. */
export const GPU_FLOW_PATHLINES_MAXIMUM_ITERATIONS = 2048;
/** Bounds the number of independent release times per streakline. */
export const GPU_FLOW_PATHLINES_MAXIMUM_RELEASE_COUNT = 2048;
/** Each prepared velocity row has two float32 components. */
export const GPU_FLOW_PATHLINES_MAXIMUM_STACKED_CELL_COUNT = getCoreBindingElementLimit(8);
/** The largest output row contains four float32 or uint32 components. */
export const GPU_FLOW_PATHLINES_MAXIMUM_VERTEX_COUNT = getCoreBindingElementLimit(16);

export const FLOW_PATHLINES_MINIMUM_NORMAL = 2 ** -126;
export const FLOW_PATHLINES_START_TIME = 0;
export const FLOW_PATHLINES_END_TIME = 1;
export const FLOW_PATHLINES_TIME_STEP = 2;
export const FLOW_PATHLINES_RELEASE_END_TIME = 3;
export const FLOW_PATHLINES_TIMES_START = 4;
/** After the caller's record, the kernel appends four inverse coefficients, two origins and validity. */
export const FLOW_PATHLINES_GRID_WORD_COUNT = 6;

/** Replayable times in float32 ticks relative to the declared temporal epoch. */
export type GPUFlowPathlinesSettings = {
  /** Timestamp of each velocity snapshot, in velocity stack order. Strictly increasing. */
  snapshotTimes: readonly number[];
  /** Initial path/ribbon release time, or first streakline release time. */
  startTime: number;
  /** Common end of the observation. Must be within the snapshot times. */
  endTime: number;
  /** Positive maximum RK2 step. Steps are shortened at snapshot times and at endTime. */
  timeStep: number;
  /**
   * Last streakline release time, inclusive. Defaults to endTime.
   * Streaklines require a positive finite float32 release span.
   */
  releaseEndTime?: number;
};

/**
 * Packs a record for a float32 GPUParameterBuffer with exactly 4 + snapshotTimes.length rows.
 * Call again with the same snapshot count to replay with new timing.
 */
export function getGPUFlowPathlinesParameterValues(
  settings: GPUFlowPathlinesSettings,
  destination = new Float32Array(FLOW_PATHLINES_TIMES_START + settings.snapshotTimes.length)
): Float32Array {
  const {snapshotTimes, startTime, endTime, timeStep, releaseEndTime = endTime} = settings;
  const operation = FLOW_PATHLINES_OPERATION;
  validateCapacity(
    operation,
    'snapshotTimes.length',
    snapshotTimes.length,
    2,
    GPU_FLOW_PATHLINES_MAXIMUM_SNAPSHOT_COUNT
  );
  validateRequirement(
    operation,
    destination.length === FLOW_PATHLINES_TIMES_START + snapshotTimes.length,
    `destination must have exactly ${FLOW_PATHLINES_TIMES_START + snapshotTimes.length} rows`
  );
  validateFiniteNumber(operation, 'timeStep', timeStep, FLOW_PATHLINES_MINIMUM_NORMAL);
  validateFiniteNumber(operation, 'startTime', startTime);
  validateFiniteNumber(operation, 'endTime', endTime);
  validateFiniteNumber(operation, 'releaseEndTime', releaseEndTime);
  const timestamps = snapshotTimes.map((time, snapshot) => {
    validateFiniteNumber(operation, `snapshotTimes[${snapshot}]`, time);
    return Math.fround(time) || 0;
  });
  for (let snapshot = 1; snapshot < timestamps.length; snapshot++) {
    const span = Math.fround(timestamps[snapshot] - timestamps[snapshot - 1]);
    validateFiniteNumber(
      operation,
      `snapshotTimes[${snapshot}] minus snapshotTimes[${snapshot - 1}]`,
      span,
      FLOW_PATHLINES_MINIMUM_NORMAL
    );
  }
  const first = Math.fround(startTime) || 0;
  const last = Math.fround(endTime) || 0;
  const lastRelease = Math.fround(releaseEndTime) || 0;
  validateRequirement(
    operation,
    timestamps[0] <= first && first <= last && last <= timestamps[timestamps.length - 1],
    'startTime and endTime must be ordered and within snapshotTimes after float32 packing'
  );
  validateRequirement(
    operation,
    first <= lastRelease && lastRelease <= last,
    'releaseEndTime must be within startTime and endTime'
  );
  destination[FLOW_PATHLINES_START_TIME] = first;
  destination[FLOW_PATHLINES_END_TIME] = last;
  destination[FLOW_PATHLINES_TIME_STEP] = timeStep;
  destination[FLOW_PATHLINES_RELEASE_END_TIME] = lastRelease;
  destination.set(timestamps, FLOW_PATHLINES_TIMES_START);
  return destination;
}
