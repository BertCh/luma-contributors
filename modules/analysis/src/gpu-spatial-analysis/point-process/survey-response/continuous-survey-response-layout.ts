// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Bounds the reference GPU's ordered identity comparisons to about one million. */
const MAXIMUM_POOL_ROW_COUNT = 1024;
/** Bounds the two private uint32 quota tables per GPU invocation. */
const MAXIMUM_STRATUM_COUNT = 64;
export const CONTINUOUS_SURVEY_RESPONSE_ID = 'continuous-survey-response';
export const MISSING_SURVEY_ROW = 0xffffffff;
export const MINIMUM_NORMAL_SURVEY_PROBABILITY = 2 ** -126;

export const SURVEY_RESPONSE_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'unresolvedCount',
  'inputIncomplete'
] as const;

export type SurveyResponseStatusField = (typeof SURVEY_RESPONSE_STATUS_FIELDS)[number];

export function validateSurveyResponseShape(
  id: string,
  shape: {waves: number; capacity: number; stratumCount: number; outputCapacity: number},
  hasFrameIds: boolean,
  hasProbabilities: boolean,
  backend: 'gpu' | 'cpu'
): void {
  const maximumPoolRowCount = backend === 'gpu' ? MAXIMUM_POOL_ROW_COUNT : MISSING_SURVEY_ROW;
  const maximumStratumCount = backend === 'gpu' ? MAXIMUM_STRATUM_COUNT : MISSING_SURVEY_ROW;
  validateCapacity(id, 'waves', shape.waves, 1, maximumPoolRowCount);
  validateCapacity(id, 'capacity', shape.capacity, 1, maximumPoolRowCount);
  validateCapacity(
    id,
    'waves times capacity',
    shape.waves * shape.capacity,
    1,
    maximumPoolRowCount
  );
  validateCapacity(id, 'stratumCount', shape.stratumCount, 1, maximumStratumCount);
  validateCapacity(id, 'output capacity', shape.outputCapacity, 1, shape.capacity);
  validateRequirement(
    id,
    !hasProbabilities || hasFrameIds,
    'frameIds must be supplied with inclusionProbabilities to identify distinct finite units'
  );
}
