// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort
} from '../../analysis-core/contracts/ports';
import type {
  GPUCompletenessStatusPort,
  GPUGeneratedGeometryStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const BLOCK_POLYGON_VERTEX_COUNT = 5;
/** Keep flat float32x2 coordinate word counts in uint32 on either execution route. */
const MAXIMUM_BLOCK_POLYGON_CAPACITY = Math.floor(0xffffffff / (2 * BLOCK_POLYGON_VERTEX_COUNT));

export const BLOCK_POLYGON_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'complete',
  'unresolvedCount'
] as const satisfies readonly (keyof GPUGeneratedGeometryStatusPort)[];
export const BLOCK_POLYGON_OFFSET_FIELDS = [
  'featureOffsets',
  'polygonOffsets',
  'ringOffsets'
] as const;
export const BLOCK_POLYGON_LINEAGE_FIELDS = ['sourceFeatureRows', 'foldIds'] as const;

export type GPUSpatialBlockPolygonStatus = Required<
  Pick<
    GPUCompactOutput['status'] & GPUCompletenessStatusPort & GPUUncertaintyStatusPort,
    (typeof BLOCK_POLYGON_STATUS_FIELDS)[number]
  >
>;

/** Compact polygon features in ascending order of their first sample row. */
export type GPUSpatialBlockPolygonOutput = {
  /** Maximum number of whole rings to write, at most the number of samples. */
  capacity: number;
  /** One polygon and closed counterclockwise shell per live feature. Offset tails repeat the live terminals. */
  geometry: Pick<
    GPUPackedGeometryPort<GPUPolygonGeometryPort>,
    'kind' | 'positions' | (typeof BLOCK_POLYGON_OFFSET_FIELDS)[number]
  >;
  /** The first sample row in the cell, which also identifies the block within the frame. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /** Selected zero-based test fold, one per ring. Both lineage views use 0xffffffff in unused slots. */
  foldIds: GraphDataView<'uint32'>;
  /**
   * Counts are in whole rings. requiredCount counts representable shells before truncation.
   * unresolvedCount counts occupied cells whose float32 shell collapses, is non-finite, or
   * excludes any assigned member under the half-open boundary rule.
   * complete certifies the geometry of this selected design, including an empty random fallback.
   */
  status: GPUSpatialBlockPolygonStatus;
};

/** The same polygon destinations as named graph values. */
export type SpatialBlockPolygonOperationOutput = {
  capacity: number;
  geometry: {kind: 'polygons'} & Record<
    'positions' | (typeof BLOCK_POLYGON_OFFSET_FIELDS)[number],
    string
  >;
  sourceFeatureRows: string;
  foldIds: string;
  status: Record<keyof GPUSpatialBlockPolygonStatus, string>;
};

export function validateSpatialBlockPolygonCapacity(
  id: string,
  capacity: number,
  rowCount: number
) {
  validateCapacity(
    id,
    'design.polygons.capacity',
    capacity,
    1,
    Math.min(rowCount, MAXIMUM_BLOCK_POLYGON_CAPACITY)
  );
}

export function validateSpatialBlockPolygonOutput(
  id: string,
  output: GPUSpatialBlockPolygonOutput,
  rowCount: number
): void {
  validateSpatialBlockPolygonCapacity(id, output.capacity, rowCount);
  const identity = {id, contributor: 'GPUSpatialCrossValidation'};
  validateRequirement(
    identity,
    typeof output.status === 'object' && output.status !== null,
    'design.polygons.status must supply five uint32 scalars'
  );
  validateRequirement(
    identity,
    output.geometry?.kind === 'polygons',
    'design.polygons.geometry.kind must be polygons'
  );
  const {geometry, capacity} = output;
  for (const [name, view, format, length] of [
    ['geometry.positions', geometry.positions, 'float32x2', BLOCK_POLYGON_VERTEX_COUNT * capacity],
    ...BLOCK_POLYGON_OFFSET_FIELDS.map(
      field => [`geometry.${field}`, geometry[field], 'uint32', capacity + 1] as const
    ),
    ['sourceFeatureRows', output.sourceFeatureRows, 'uint32', capacity],
    ['foldIds', output.foldIds, 'uint32', capacity],
    ...BLOCK_POLYGON_STATUS_FIELDS.map(
      field => [`status.${field}`, output.status[field], 'uint32', 1] as const
    )
  ] as const) {
    const path = `design.polygons.${name}`;
    validateRequirement(
      identity,
      view !== undefined,
      `${path} must supply a packed ${format} view`
    );
    validateSinglePackedView(view, [format], identity, path);
    validateViewLength(identity, path, view, length);
  }
}

/** Status occupies the first five scratch words, then origin x/y and (column, row, fold, owner) per sample. */
export const BLOCK_POLYGON_ORIGIN_OFFSET = BLOCK_POLYGON_STATUS_FIELDS.length;
export const BLOCK_POLYGON_CELL_OFFSET = BLOCK_POLYGON_ORIGIN_OFFSET + 2;
export const BLOCK_POLYGON_CELL_STRIDE = 4;
export const MISSING_BLOCK_POLYGON_FOLD = 0xffffffff;

export function getSpatialBlockPolygonScratchLength(rowCount: number): number {
  return BLOCK_POLYGON_CELL_OFFSET + BLOCK_POLYGON_CELL_STRIDE * rowCount;
}
