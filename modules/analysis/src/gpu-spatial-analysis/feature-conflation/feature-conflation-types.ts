// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCompactPairPort,
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';

/** Codes written to the per-feature change class views. */
export const GPU_FEATURE_CONFLATION_CHANGE = {
  unchanged: 0,
  moved: 1,
  reshaped: 2,
  added: 3,
  removed: 4,
  split: 5,
  merged: 6
} as const;
Object.freeze(GPU_FEATURE_CONFLATION_CHANGE);

/** Missing counterpart, component, or change class. */
export const GPU_FEATURE_CONFLATION_NO_ROW = 0xffffffff;

/** One result row for every feature on its side. */
export type GPUFeatureConflationFeatureOutput = {
  /** Index on the opposite side of the mutual-best match, or the missing key. */
  matchRows: GraphDataView<'uint32'>;
  /** Smallest node index in the overlap component, or the missing key for isolated rows.
   * Node indices are left rows followed by right rows. Budget exhaustion can leave partial labels.
   */
  componentRows: GraphDataView<'uint32'>;
  /** A GPU_FEATURE_CONFLATION_CHANGE code, or the missing key when validity is zero. */
  changeClasses: GraphDataView<'uint32'>;
  /** One for usable feature rows. Check complete for a certificate of the full result. */
  validity: GraphDataView<'uint32'>;
};

/** Cardinality is for candidate pairs. Convergence is for overlap component labelling. */
export type GPUFeatureConflationStatus = Required<
  Pick<
    GPUBoundedResultStatusPort,
    | 'count'
    | 'requiredCount'
    | 'overflow'
    | 'invalidCount'
    | 'unresolvedCount'
    | 'complete'
    | 'approximation'
    | 'iterationCount'
    | 'converged'
    | 'iterationLimitReached'
  >
>;

/** Caller-owned output views. The four pair columns have equal capacity. */
export type GPUFeatureConflationOutput = Pick<GPUCompactPairPort, 'leftRows' | 'rightRows'> & {
  /** (Boundary Hausdorff, centroid offset, axial angle difference in radians, centroid-aligned Hausdorff). */
  distances: GraphDataView<'float32x4'>;
  /** (Intersection over union, smaller/larger area, combined similarity). */
  scores: GraphDataView<'float32x3'>;
  left: GPUFeatureConflationFeatureOutput;
  right: GPUFeatureConflationFeatureOutput;
  status: GPUFeatureConflationStatus;
};

/** Construction props for GPUFeatureConflation. */
export type GPUFeatureConflationProps = {
  id?: string;
  /** Both inputs use this native planar context. */
  spatialContext?: GPUSpatialContext;
  rightSpatialContext?: GPUSpatialContext;
  left: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  right: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  /** Float32 rows from getGPUFeatureConflationParameterValues. Per-frame contents. */
  parameters: GraphDataView<'float32'>;
  /** Bound on the total stored vertices in a feature, across all polygons and rings. Default 64. */
  maximumVerticesPerFeature?: number;
  /** Overlap labelling rounds, including a possible final no-change round. Default 32. */
  maximumIterations?: number;
  output: GPUFeatureConflationOutput;
};
