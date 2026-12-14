// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import type {AnalysisValidationIdentity} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Categorical attribution inputs on the footprint grid. */
export type GPUParticleFootprintOriginAttribution = {
  /** Raw region IDs, shared by the release and origin endpoints. Scale and offset are 1 and 0. */
  regionLabels: GPURasterBufferBand<'uint32'>;
  /** IDs in [0, regionCount) are eligible. Missing values and invalid cells are excluded. */
  regionCount: number;
};

/** Caller-owned one-row uint32 attribution status views. */
export type GPUParticleFootprintOriginStatus = Required<GPUCompletenessStatusPort> & {
  /** In-grid releases with no resolved exit and no usable release-to-origin label pair. */
  unknownCount: GPUStatusScalar;
  /** In-grid releases with a resolved raster exit, regardless of their release label. */
  outOfDomainCount: GPUStatusScalar;
};

/** Caller-owned destinations for the optional backward attribution stage. */
export type GPUParticleFootprintOriginOutput = {
  /** Dense uint32 matrix of length regionCount squared, indexed by release * regionCount + origin. */
  transitionCounts: GraphDataView<'uint32'>;
  /**
   * Optional uint32 label per requested particle, in release order. 0xffffffff denotes a missing
   * origin, an exit or an unused slot. A usable origin may be reported even if its release label
   * is missing and the pair is counted as unknown.
   */
  originRegionId?: GraphDataView<'uint32'>;
  /** complete is one when footprint status is complete and unknownCount is zero. */
  status: GPUParticleFootprintOriginStatus;
};

// Leave two words after the dense matrix for the unknown and out-of-domain counters.
const ORIGIN_COUNTER_COUNT = 2;

/** Maximum region count whose dense matrix and two counters fit in one core storage binding. */
export const GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT = Math.floor(
  Math.sqrt(getCoreBindingElementLimit(4, ORIGIN_COUNTER_COUNT))
);

const ORIGIN_STATUS_FIELDS = ['unknownCount', 'outOfDomainCount', 'complete'] as const;
type ParticleFootprintValidationIdentity = Exclude<AnalysisValidationIdentity, string>;

/** @internal */
export function getParticleFootprintOriginAccumulatorLength(regionCount: number): number {
  return regionCount ** 2 + ORIGIN_COUNTER_COUNT;
}

/** @internal */
export function captureParticleFootprintOriginAttribution(
  identity: ParticleFootprintValidationIdentity,
  input: GPUParticleFootprintOriginAttribution,
  cellCount: number
): Readonly<GPUParticleFootprintOriginAttribution> {
  validateRequirement(
    identity,
    input && typeof input === 'object',
    'originAttribution must contain regionLabels and regionCount'
  );
  const {regionLabels, regionCount} = captureConstructionFields(input, [
    'regionLabels',
    'regionCount'
  ]);
  validateCapacity(
    identity,
    'originAttribution.regionCount',
    regionCount,
    1,
    GPU_PARTICLE_FOOTPRINT_MAXIMUM_REGION_COUNT
  );
  validateRequirement(
    identity,
    regionLabels && typeof regionLabels === 'object',
    'originAttribution.regionLabels must be a named uint32 buffer raster band'
  );
  const band = captureConstructionFields(regionLabels, [
    'id',
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(
    identity,
    typeof band.id === 'string' &&
      band.id.length > 0 &&
      band.format === 'uint32' &&
      band.storage &&
      typeof band.storage === 'object',
    'originAttribution.regionLabels must be a named uint32 buffer raster band'
  );
  const storage = captureConstructionFields(band.storage, ['kind', 'values']);
  validateRequirement(
    identity,
    storage.kind === 'buffer',
    'originAttribution.regionLabels.storage.kind must be buffer'
  );
  validateRequirement(
    identity,
    (band.scale === undefined || band.scale === 1) &&
      (band.offset === undefined || band.offset === 0),
    'originAttribution.regionLabels.scale and offset must be 1 and 0'
  );
  if (band.noDataValue !== undefined) {
    validateCapacity(identity, 'originAttribution.regionLabels.noDataValue', band.noDataValue, 0);
  }
  validateOriginView(
    identity,
    'originAttribution.regionLabels.storage.values',
    storage.values,
    cellCount
  );
  if (band.validity !== undefined) {
    validateOriginView(
      identity,
      'originAttribution.regionLabels.validity',
      band.validity,
      cellCount
    );
  }
  return Object.freeze({regionCount, regionLabels: Object.freeze({...band, storage})});
}

/** @internal */
export function captureParticleFootprintOriginOutput(
  identity: ParticleFootprintValidationIdentity,
  output: GPUParticleFootprintOriginOutput,
  regionCount: number,
  particleCount: number
): {
  output: Readonly<GPUParticleFootprintOriginOutput>;
  publishOutputs: Record<string, GraphDataView<'uint32'>>;
} {
  const path = 'output.originAttribution';
  validateRequirement(
    identity,
    output && typeof output === 'object',
    `${path} must contain caller-owned attribution destinations`
  );
  const captured = captureConstructionFields(output, [
    'transitionCounts',
    'originRegionId',
    'status'
  ]);
  validateRequirement(
    identity,
    captured.status && typeof captured.status === 'object',
    `${path}.status must contain the named one-row uint32 destinations`
  );
  const status = captureWritableStatusFields(
    identity,
    captured.status,
    ORIGIN_STATUS_FIELDS,
    `${path}.status`
  );
  validateOriginView(
    identity,
    `${path}.transitionCounts`,
    captured.transitionCounts,
    regionCount ** 2
  );
  if (captured.originRegionId !== undefined) {
    validateOriginView(identity, `${path}.originRegionId`, captured.originRegionId, particleCount);
  }
  const publishOutputs: Record<string, GraphDataView<'uint32'>> = {
    [`${path}.transitionCounts`]: captured.transitionCounts
  };
  for (const field of ORIGIN_STATUS_FIELDS) {
    const name = `${path}.status.${field}`;
    validateOriginView(identity, name, status[field], 1);
    publishOutputs[name] = status[field];
  }
  return {output: Object.freeze({...captured, status}), publishOutputs};
}

function validateOriginView(
  identity: ParticleFootprintValidationIdentity,
  name: string,
  view: GraphDataView<'uint32'>,
  length: number
): void {
  validateSinglePackedView(view, ['uint32'], identity, name);
  validateViewLength(identity, name, view, length);
}
