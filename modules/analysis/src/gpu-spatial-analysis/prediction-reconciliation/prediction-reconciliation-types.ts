// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUBoundedResultStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';

/** Bit flags. Shift and shape change can occur together. Zero denotes an unchanged match. */
export const GPU_PREDICTION_RECONCILIATION_CHANGE = Object.freeze({
  missing: 1,
  extra: 2,
  shifted: 4,
  reshaped: 8
} as const);

/** Missing counterpart, zone, or withheld change flags. */
export const GPU_PREDICTION_RECONCILIATION_NO_ROW = 0xffffffff;

export type GPUPredictionReconciliationFeatureOutput = {
  /** Opposite-side row of a mutual-best match, or the missing key. */
  matchRows: GraphDataView<'uint32'>;
  /** Reconciliation change bits, or the missing key when validity is zero. */
  changeFlags: GraphDataView<'uint32'>;
  /** (Completeness, correctness, quality), measured by footprint overlap.
   * A matched area ratio below the normal float32 range leaves the smaller-side coverage undefined.
   * This condition contributes one pair to status.unresolvedCount and clears status.complete.
   */
  metrics: GraphDataView<'float32x3'>;
  /** (Centroid displacement, centroid-aligned discrete boundary Hausdorff) in planar units. */
  distances: GraphDataView<'float32x2'>;
  /** Zone row of the comparison event, or the missing key. A match uses the reference centroid. */
  zoneRows: GraphDataView<'uint32'>;
  /** One when correspondence and classification were certified for this submission. */
  validity: GraphDataView<'uint32'>;
};

export type GPUPredictionReconciliationSummaryOutput = {
  /** Object counts in order (matched, missing, extra). Each match contributes once. */
  counts: GraphDataView<'uint32x3'>;
  /** Change counts in order (shifted, reshaped). Both can include the same match. */
  changeCounts: GraphDataView<'uint32x2'>;
  /** Object-level (completeness, correctness, quality). An empty denominator yields NaN. */
  metrics: GraphDataView<'float32x3'>;
  /** One for an available summary, including empty groups. */
  validity: GraphDataView<'uint32'>;
};

/**
 * Completeness covers all requested outputs. Unresolved work includes conflation pairs, zoning
 * failures and matched area ratios outside the supported footprint coverage range. Iteration
 * diagnostics describe overlap component labelling separately from mutual-best correspondence.
 * With competing overlap edges and a finite budget, the component solver's update order can
 * change its iteration and stopping words across otherwise identical submissions.
 */
export type GPUPredictionReconciliationStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    | 'complete'
    | 'candidateOverflow'
    | 'invalidCount'
    | 'unresolvedCount'
    | 'approximation'
    | 'iterationCount'
    | 'converged'
    | 'iterationLimitReached'
  >
> & {
  /** One if input status reports loss, withholds certification, or predictionCount exceeds capacity. */
  inputIncomplete: GPUStatusScalar;
};

export type GPUPredictionReconciliationOutput = {
  prediction: GPUPredictionReconciliationFeatureOutput;
  reference: GPUPredictionReconciliationFeatureOutput;
  summary: GPUPredictionReconciliationSummaryOutput;
  /** Required when zones are supplied. Rows are indexed by dense raster labels or polygon rows. */
  zones?: GPUPredictionReconciliationSummaryOutput;
  status: GPUPredictionReconciliationStatus;
};

export type GPUPredictionReconciliationZones =
  | {
      kind: 'raster';
      /** Shape and pixel convention. Pack the authoritative affine using the raster parameter packer. */
      grid: Pick<GPURasterMetadata, 'width' | 'height' | 'pixelInterpretation'>;
      /** Row-major dense labels. Missing, out-of-range and invalid cells have no assignment. */
      band: GPURasterBufferBand<'uint32'>;
      zoneCount: number;
      /** Per-frame split forward affine from getGPUPredictionReconciliationRasterParameterValues. */
      parameters: GraphDataView<'float32'>;
    }
  | {
      kind: 'polygons';
      geometry: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
      /** Bounding-box candidate capacity for centroid-to-zone containment. */
      candidateCapacity: number;
    };

export const RECONCILIATION_INPUT_STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'overflow',
  'invalidCount',
  'unresolvedCount',
  'iterationLimitReached',
  'converged'
] as const satisfies readonly (keyof GPUBoundedResultStatusPort)[];

type ReconciliationInputStatus = Partial<
  Pick<GPUBoundedResultStatusPort, (typeof RECONCILIATION_INPUT_STATUS_FIELDS)[number]>
>;

export type GPUPredictionReconciliationProps = {
  id?: string;
  /** The same native planar frame and coordinate units apply to both inputs and to zoning. */
  spatialContext?: GPUSpatialContext;
  /** Packed geometry with one row per adjacent feature offset pair. */
  prediction: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  /**
   * Optional live prediction prefix, read on each submission from one packed uint32 row.
   * With this view, prediction.featureOffsets and output.prediction are capacity sized.
   * The inactive output rows have validity zero, missing keys and NaN metrics and distances.
   * A count greater than capacity sets output.status.inputIncomplete and withholds results.
   */
  predictionCount?: GPUStatusScalar;
  reference: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  /** Optional supplied upstream loss flags and certificates. */
  predictionStatus?: ReconciliationInputStatus;
  referenceStatus?: ReconciliationInputStatus;
  /** Per-frame matching and change settings from getGPUPredictionReconciliationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Candidate slots for the underlying feature conflation stage. */
  candidateCapacity: number;
  maximumVerticesPerFeature?: number;
  maximumIterations?: number;
  zones?: GPUPredictionReconciliationZones;
  output: GPUPredictionReconciliationOutput;
};
