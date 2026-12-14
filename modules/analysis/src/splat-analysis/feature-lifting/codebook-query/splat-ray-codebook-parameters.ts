// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {GPU_SPLAT_MAXIMUM_RAY_COUNT} from '../../operations/splat-ray-walk-nodes';
import {
  snapshotSplatCodebookStatus,
  snapshotSplatCodebookStatusViews,
  validateSplatCodebookRecord,
  validateSplatCodebookView,
  type GPUSplatCodebookStatus
} from './splat-codebook-parameters';

const RAY_INPUT_STATUS_FIELDS = ['complete', 'inputIncomplete', 'candidateOverflow'] as const;

/** Selected Gaussian rows for the same scene and in ray batch order. */
export type GPUSplatCodebookRayHits = {
  /** One scene row per ray, or 0xffffffff for a miss. The view length defines the ray count. */
  hitRows: GraphDataView<'uint32'>;
  /** Optional GPUSplatRaycast per-ray status. The TRUNCATED bit signals producer loss. */
  rowStatus?: GraphDataView<'uint32'>;
  /** Optional ray certificate and loss diagnostics, including GPUSplatRaycast's aggregate flag. */
  status?: GPUCompletenessStatusPort & GPUCandidateStatusPort & {inputIncomplete?: GPUStatusScalar};
};

/** Caller-owned scores and identities in ray order. The Gaussian rows remain in `rayHits.hitRows`. */
export type GPUSplatCodebookRayOutput = {
  /** The selected Gaussian's scene score, or NaN for a miss or an unavailable score. */
  scores: GraphDataView<'float32'>;
  /** One when the selected Gaussian has a usable score. See status for producer loss. */
  validity: GraphDataView<'uint32'>;
  /** The selected Gaussian's opaque ID, even if uncoded, or 0xffffffff for a missing Gaussian. */
  sourceIds: GraphDataView<'uint32'>;
  /**
   * Complete requires a complete scene query, a positive ray certificate and no observed loss.
   * InputIncomplete reports scene or ray producer loss, including malformed hit rows.
   * Approximation carries the scene query flag. Misses and missing codes are ordinary no-data.
   */
  status: GPUSplatCodebookStatus;
};

type SplatCodebookViews = Readonly<Record<string, GraphDataView | undefined>>;

export function snapshotSplatCodebookRayHits(id: string, source: GPUSplatCodebookRayHits) {
  validateSplatCodebookRecord(id, 'rayHits', source);
  const {hitRows, rowStatus, status} = captureConstructionFields(source, [
    'hitRows',
    'rowStatus',
    'status'
  ]);
  validateSinglePackedView(hitRows, ['uint32'], `${id} rayHits.hitRows`, id);
  validateCapacity(
    id,
    'rayHits.hitRows.length',
    hitRows.length,
    0,
    GPU_SPLAT_MAXIMUM_RAY_COUNT,
    'GPU_SPLAT_MAXIMUM_RAY_COUNT'
  );
  if (rowStatus !== undefined) {
    validateSplatCodebookView(id, 'rayHits.rowStatus', rowStatus, 'uint32', hitRows.length);
  }
  return {
    hitRows,
    rowStatus,
    status:
      status === undefined
        ? undefined
        : snapshotSplatCodebookStatusViews(id, 'rayHits.status', status, RAY_INPUT_STATUS_FIELDS)
  };
}

export function getSplatCodebookRayInputs(rayHits: GPUSplatCodebookRayHits): SplatCodebookViews {
  return {
    'rayHits.hitRows': rayHits.hitRows,
    'rayHits.rowStatus': rayHits.rowStatus,
    'rayHits.status.complete': rayHits.status?.complete,
    'rayHits.status.inputIncomplete': rayHits.status?.inputIncomplete,
    'rayHits.status.candidateOverflow': rayHits.status?.candidateOverflow
  };
}

export function snapshotSplatCodebookRayOutput(
  id: string,
  source: GPUSplatCodebookRayOutput,
  rayCount: number,
  sceneAndInputViews: SplatCodebookViews
) {
  validateSplatCodebookRecord(id, 'output.rayHits', source);
  const {
    scores,
    validity,
    sourceIds,
    status: sourceStatus
  } = captureConstructionFields(source, ['scores', 'validity', 'sourceIds', 'status']);
  const status = snapshotSplatCodebookStatus(id, sourceStatus, 'output.rayHits.status');
  validateSplatCodebookView(id, 'output.rayHits.scores', scores, 'float32', rayCount);
  validateSplatCodebookView(id, 'output.rayHits.validity', validity, 'uint32', rayCount);
  validateSplatCodebookView(id, 'output.rayHits.sourceIds', sourceIds, 'uint32', rayCount);
  const statusViews = {
    'output.rayHits.status.complete': status.complete,
    'output.rayHits.status.inputIncomplete': status.inputIncomplete,
    'output.rayHits.status.approximation': status.approximation
  };
  const views = {
    'output.rayHits.scores': scores,
    'output.rayHits.validity': validity,
    'output.rayHits.sourceIds': sourceIds,
    ...statusViews
  };
  validateGraphOutputsDisjointFromInputs(id, views, sceneAndInputViews);
  validateDisjointWritableViews(id, views, {separateDispatches: true});
  validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
  return {output: {scores, validity, sourceIds, status}, views};
}
