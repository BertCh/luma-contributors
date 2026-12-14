// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import type {GPURasterFrontierTable} from './gpu-raster-occupancy-frontiers';

/** At most four rays per lane in one 64-thread workgroup per representative. */
export const MAXIMUM_FRONTIER_RAY_COUNT = 256;

/** Bounds visits per ray and the workgroup bitset for the (2 × radius + 1)² local window. */
export const MAXIMUM_FRONTIER_RAY_OFFSET = 64;

export const FRONTIER_GAIN_WORKGROUP_SIZE = 64;

/** One complete workgroup per row must fit the kernel builder's uint32 invocation count. */
export const MAXIMUM_FRONTIER_GAIN_CAPACITY = Math.floor(0xffffffff / FRONTIER_GAIN_WORKGROUP_SIZE);

// At most four 256-to-one levels and one scalar publication for each packed reduction.
const FRONTIER_GAIN_REDUCTION_NODE_ALLOWANCE = 5;

export const FRONTIER_OCCUPANCY_FREE = 1;
export const FRONTIER_OCCUPANCY_UNKNOWN = 2;

export type GPURasterFrontierInformationGainOptions = {
  /** Packed relative [column, row] endpoint offsets, one sint32x2 row per ray. */
  rayOffsets: GraphDataView<'sint32x2'>;
  /** Maximum absolute component of each offset in raster cells, from 1 through 64. */
  maximumRayOffset: number;
  /** Unknown cells either pass a ray through or end it after counting the first unknown. */
  sensorRule: 'through-unknown' | 'first-unknown';
};

export type GPURasterFrontierInformationGainOutput = {
  /** Distinct visible unknown cells per live compact frontier row. Unused rows are untouched. */
  visibleUnknownCellCount: GraphDataView<'uint32'>;
  /** One row-major representative index, lowest on ties, or 0xffffffff for no live rows. */
  bestRepresentative: GraphDataView<'uint32'>;
  /** `complete` requires a whole frontier table and zero skipped out-of-range rays (`invalidCount`). */
  status: Required<GPUCompletenessStatusPort & GPUInvalidStatusPort>;
};

export type FrontierInformationGain = GPURasterFrontierInformationGainOptions & {
  output: GPURasterFrontierInformationGainOutput;
};

export function captureFrontierInformationGain(
  id: string,
  options: GPURasterFrontierInformationGainOptions | undefined,
  output: GPURasterFrontierInformationGainOutput | undefined,
  frontiers: GPURasterFrontierTable
): FrontierInformationGain | undefined {
  if (options === undefined && output === undefined) return undefined;
  validateRequirement(
    id,
    options !== undefined && output !== undefined,
    'informationGain and output.informationGain must both be supplied to score frontiers'
  );
  validateRequirement(
    id,
    typeof options === 'object' && options !== null,
    'informationGain must be an object with rayOffsets, maximumRayOffset and sensorRule'
  );
  validateRequirement(
    id,
    typeof output === 'object' && output !== null,
    'output.informationGain must be an object with score destinations and status'
  );
  const captured = captureConstructionFields(options, [
    'rayOffsets',
    'maximumRayOffset',
    'sensorRule'
  ]);
  const {rayOffsets, maximumRayOffset, sensorRule} = captured;
  const identity = {id, contributor: 'GPURasterOccupancyFrontiers'};
  validateSinglePackedView(rayOffsets, ['sint32x2'], identity, 'informationGain.rayOffsets');
  validateCapacity(
    id,
    'informationGain.rayOffsets.length',
    rayOffsets.length,
    1,
    MAXIMUM_FRONTIER_RAY_COUNT
  );
  validateCapacity(
    id,
    'informationGain.maximumRayOffset',
    maximumRayOffset,
    1,
    MAXIMUM_FRONTIER_RAY_OFFSET
  );
  validateRequirement(
    id,
    sensorRule === 'through-unknown' || sensorRule === 'first-unknown',
    "informationGain.sensorRule must be 'through-unknown' or 'first-unknown'"
  );

  const capacity = frontiers.ids.length;
  validateMaximumCount(
    id,
    'output.frontiers capacity with informationGain',
    capacity,
    MAXIMUM_FRONTIER_GAIN_CAPACITY
  );
  const {
    visibleUnknownCellCount,
    bestRepresentative,
    status: suppliedStatus
  } = captureConstructionFields(output, [
    'visibleUnknownCellCount',
    'bestRepresentative',
    'status'
  ]);
  const statusPath = 'output.informationGain.status';
  validateRequirement(
    id,
    typeof suppliedStatus === 'object' && suppliedStatus !== null,
    `${statusPath} must be an object containing one-row uint32 views`
  );
  const status = captureWritableStatusFields(
    id,
    suppliedStatus,
    ['complete', 'invalidCount'],
    statusPath
  );
  const statusViews = {
    [`${statusPath}.complete`]: status.complete,
    [`${statusPath}.invalidCount`]: status.invalidCount
  };
  const scorePath = 'output.informationGain.visibleUnknownCellCount';
  validateSinglePackedView(visibleUnknownCellCount, ['uint32'], identity, scorePath);
  validateViewLength(id, scorePath, visibleUnknownCellCount, capacity);
  for (const [path, view] of Object.entries({
    'output.informationGain.bestRepresentative': bestRepresentative,
    ...statusViews
  })) {
    validateSinglePackedView(view, ['uint32'], identity, path);
    validateViewLength(id, path, view, 1);
  }
  validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
  validateWritableBuffersDisjointFromReadOnly(id, statusViews, {
    'output.frontiers.status.complete': frontiers.status.complete
  });
  if (capacity > 0) {
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {[scorePath]: visibleUnknownCellCount},
      {
        'output.frontiers.ids': frontiers.ids,
        'output.frontiers.status.count': frontiers.status.count
      }
    );
  }
  return {...captured, output: {visibleUnknownCellCount, bestRepresentative, status}};
}

export function getFrontierGainBitsetWordCount(maximumRayOffset: number): number {
  const sideLength = maximumRayOffset * 2 + 1;
  return Math.ceil((sideLength * sideLength) / 32);
}

export function getFrontierGainCommandNodeEstimate(capacity: number): number {
  return capacity === 0 ? 2 : 3 + 2 * FRONTIER_GAIN_REDUCTION_NODE_ALLOWANCE;
}
