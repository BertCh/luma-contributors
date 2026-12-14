// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {
  type GPUCompletenessStatusPort,
  type GPUInvalidStatusPort,
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';

/** Bounds the dense pair tally and the number of comparisons in one selection invocation. */
export const MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT = 256;

/** Per-instance association codes in dictionary order. */
export const RASTER_MASK_ASSOCIATION_STATUS = Object.freeze({
  unmatched: 0,
  matched: 1,
  ambiguous: 2,
  unavailable: 3,
  unused: 4
} as const);

/** Interprets a word from `output.association.previous/current.associationStatus`. */
export function decodeRasterMaskAssociationStatus(
  word: number
): keyof typeof RASTER_MASK_ASSOCIATION_STATUS | undefined {
  return ASSOCIATION_STATUS_NAMES[word];
}

const ASSOCIATION_STATUS_NAMES = Object.freeze([
  'unmatched',
  'matched',
  'ambiguous',
  'unavailable',
  'unused'
] as const);

type RasterMaskAssociationInputs<Band, IdView> = {
  previousInstanceCapacity: number;
  currentInstanceCapacity: number;
  /** Positive IDs in strictly ascending order, padded with 0xffffffff. */
  previousInstanceIds: IdView;
  /** Positive IDs in strictly ascending order, padded with 0xffffffff. */
  currentInstanceIds: IdView;
  /** Categorical band on the warp target grid. Zero is observed background. */
  currentInstances: Band;
  /** If supplied, one is required to publish association results. */
  currentComplete?: IdView;
};

/**
 * Resident inputs for the optional association stage of `GPURasterMaskWarp`.
 * For `addInstanceSegmentationRecipe` labels, encode each live root as `root + 1` in both
 * rasters and both ID tables. Convert observed segmentation background (0xffffffff) to zero
 * in the rasters. Carry unobserved pixels in the per-frame band validity masks, and keep
 * 0xffffffff as padding in the ID tables.
 */
export type GPURasterMaskWarpAssociation = RasterMaskAssociationInputs<
  GPURasterBufferBand<'uint32'>,
  GraphDataView<'uint32'>
>;

/** Named input values for the same association stage in a `GPUGraph`. */
export type RasterMaskWarpOperationAssociation = RasterMaskAssociationInputs<
  {values: string; validity?: string},
  string
>;

type RasterMaskAssociationRows<IdView, ScoreView> = {
  /** Opposite dictionary's application ID for a match. Otherwise 0xffffffff. */
  matchedInstanceIds: IdView;
  /** Jointly observed intersection over union for a match. Otherwise NaN. */
  intersectionOverUnion: ScoreView;
  /** Matched, ambiguous (overlap but no unique reciprocal choice), unmatched (no overlap),
   * unavailable (association input failed validation), or unused (dictionary padding). */
  associationStatus: IdView;
};

type RasterMaskAssociationStatus<IdView> = {
  [Field in keyof (GPUCompletenessStatusPort & GPUInvalidStatusPort)]-?: IdView;
};

type RasterMaskAssociationOutput<IdView, ScoreView> = {
  /** Exactly `previousInstanceCapacity` rows, in previous dictionary order. */
  previous: RasterMaskAssociationRows<IdView, ScoreView>;
  /** Exactly `currentInstanceCapacity` rows, in current dictionary order. */
  current: RasterMaskAssociationRows<IdView, ScoreView>;
  /** `complete` certifies association on the jointly observed domain, including an empty domain.
   * `invalidCount` counts each malformed dictionary row once. Zero IDs, IDs after padding and
   * non-padding IDs that do not exceed their predecessor are malformed. With valid dictionaries
   * and certificates it counts jointly observed pixels with an undeclared nonzero ID. */
  status: RasterMaskAssociationStatus<IdView>;
};

/** Caller-owned physical views for both directions of association and two uint32 scalars. */
export type GPURasterMaskWarpAssociationOutput = RasterMaskAssociationOutput<
  GraphDataView<'uint32'>,
  GraphDataView<'float32'>
>;

/** Named output values for both directions of association and two uint32 scalars. */
export type RasterMaskWarpOperationAssociationOutput = RasterMaskAssociationOutput<string, string>;

export const RASTER_MASK_ASSOCIATION_NODE_COUNT = 7;
export const RASTER_MASK_ASSOCIATION_TALLY_HEADER_LENGTH = 3;
export const RASTER_MASK_ASSOCIATION_CHOICE_STRIDE = 3;

export function captureRasterMaskAssociation<Band, IdView, ScoreView>(
  id: string,
  format: 'uint32' | 'float32',
  association: RasterMaskAssociationInputs<Band, IdView> | undefined,
  output: RasterMaskAssociationOutput<IdView, ScoreView> | undefined,
  destinations: 'views' | 'resource-names'
) {
  validateRequirement(
    id,
    (association === undefined) === (output === undefined),
    'association and output.association must be supplied together'
  );
  if (association === undefined || output === undefined) return undefined;
  validateRequirement(id, format === 'uint32', 'association requires uint32 instance input');
  validateRequirement(
    id,
    association !== null && typeof association === 'object',
    'association must supply instance capacities, ID tables and currentInstances'
  );
  const inputs = captureConstructionFields(association, [
    'previousInstanceCapacity',
    'currentInstanceCapacity',
    'previousInstanceIds',
    'currentInstanceIds',
    'currentInstances',
    'currentComplete'
  ]);
  for (const field of ['previousInstanceCapacity', 'currentInstanceCapacity'] as const) {
    validateCapacity(
      id,
      `association.${field}`,
      inputs[field],
      1,
      MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT
    );
  }
  validateRequirement(
    id,
    inputs.currentInstances !== null && typeof inputs.currentInstances === 'object',
    'association.currentInstances must supply a uint32 raster band'
  );
  validateRequirement(
    id,
    output !== null && typeof output === 'object',
    'output.association must supply previous, current and status'
  );
  const outputFields = captureConstructionFields(output, ['previous', 'current', 'status']);
  const {status} = outputFields;
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.association.status must supply complete and invalidCount'
  );
  function captureRows(side: 'previous' | 'current') {
    const rows = outputFields[side];
    validateRequirement(
      id,
      rows !== null && typeof rows === 'object',
      `output.association.${side} must supply matchedInstanceIds, intersectionOverUnion and associationStatus`
    );
    return captureConstructionFields(rows, [
      'matchedInstanceIds',
      'intersectionOverUnion',
      'associationStatus'
    ]);
  }
  return {
    ...inputs,
    output: {
      previous: captureRows('previous'),
      current: captureRows('current'),
      status: captureWritableStatusFields(
        id,
        status,
        ['complete', 'invalidCount'],
        'output.association.status',
        destinations
      )
    }
  };
}
