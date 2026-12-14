// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUPolygonGeometryPort} from '../../analysis-core/contracts/ports';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Bounds the per-site WGSL neighbor walk and private ring arrays. */
export const VORONOI_POLYGON_MAXIMUM_NEIGHBOR_COUNT = 64;
/** Four rectangle sides, at most one new side per neighbor, plus explicit closure. */
export const VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT = 5 + VORONOI_POLYGON_MAXIMUM_NEIGHBOR_COUNT;
/** Two float32 words per reserved scratch vertex are addressed with uint32. */
const VORONOI_POLYGON_MAXIMUM_SITE_COUNT = Math.floor(
  0xffffffff / (2 * VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT)
);
/** Two float32 words per published vertex are addressed with uint32. */
const VORONOI_POLYGON_MAXIMUM_OUTPUT_VERTEX_COUNT = Math.floor(0xffffffff / 2);

/** Caller-owned scalar status for the polygon result. */
export type GPUVoronoiPolygonStatus = {
  count: GraphDataView<'uint32'>;
  requiredCount: GraphDataView<'uint32'>;
  vertexCount: GraphDataView<'uint32'>;
  requiredVertexCount: GraphDataView<'uint32'>;
  /** One when caller feature or vertex capacity dropped a whole ring. */
  overflow: GraphDataView<'uint32'>;
  /** One when the polygon result accounts for the entire supplied site set and clip window. */
  complete: GraphDataView<'uint32'>;
  /** Invalid site rows, invalid input triangles, and one for an invalid clip window. */
  invalidCount?: GraphDataView<'uint32'>;
  /** One for upstream triangle capacity loss or a site exceeding the neighbor cap. */
  candidateOverflow?: GraphDataView<'uint32'>;
  /** Sites whose neighborhood or numeric cell construction could not be resolved. */
  unresolvedCount?: GraphDataView<'uint32'>;
};

/** Compact, explicitly closed, counterclockwise polygons in ascending source-site row order. */
export type GPUVoronoiPolygonOutput = {
  /**
   * Each offset table repeats its live terminal through its allocated tail. Unused capacity
   * therefore describes empty ranges when the full views are passed to a geometry consumer.
   */
  geometry: Pick<
    GPUPolygonGeometryPort,
    'kind' | 'featureOffsets' | 'polygonOffsets' | 'ringOffsets'
  > & {
    positions: GraphDataView<'float32x2'>;
  };
  /** Input row that owns the cell. Exact duplicates use the lowest input row. Unused slots are 0xffffffff. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  status: GPUVoronoiPolygonStatus;
};

const VORONOI_POLYGON_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete',
  'invalidCount',
  'candidateOverflow',
  'unresolvedCount'
] as const;

export const VORONOI_POLYGON_STATUS_WORD_COUNT = VORONOI_POLYGON_STATUS_FIELDS.length;

export function getVoronoiPolygonStatusFields(output: GPUVoronoiPolygonOutput) {
  return VORONOI_POLYGON_STATUS_FIELDS.map((field, word) => ({
    field,
    word,
    view: output.status[field]
  }));
}

export function getVoronoiPolygonOutputViews(output: GPUVoronoiPolygonOutput) {
  const {geometry, sourceFeatureRows} = output;
  return {
    'output.polygons.geometry.positions': geometry.positions,
    'output.polygons.geometry.featureOffsets': geometry.featureOffsets,
    'output.polygons.geometry.polygonOffsets': geometry.polygonOffsets,
    'output.polygons.geometry.ringOffsets': geometry.ringOffsets,
    'output.polygons.sourceFeatureRows': sourceFeatureRows,
    ...Object.fromEntries(
      getVoronoiPolygonStatusFields(output).map(
        ({field, view}) => [`output.polygons.status.${field}`, view] as const
      )
    )
  };
}

export function captureVoronoiPolygonOutput(
  id: string,
  output: GPUVoronoiPolygonOutput
): GPUVoronoiPolygonOutput {
  const {geometry, sourceFeatureRows, status} = output;
  validateRequirement(
    id,
    geometry !== null && typeof geometry === 'object' && !Array.isArray(geometry),
    'output.polygons.geometry must be a polygon geometry object'
  );
  validateRequirement(
    id,
    status !== null && typeof status === 'object' && !Array.isArray(status),
    'output.polygons.status must be a status object'
  );
  return {
    geometry: captureConstructionFields(geometry, [
      'kind',
      'positions',
      'featureOffsets',
      'polygonOffsets',
      'ringOffsets'
    ]),
    sourceFeatureRows,
    status: captureWritableStatusFields(
      id,
      status,
      VORONOI_POLYGON_STATUS_FIELDS,
      'output.polygons.status'
    )
  };
}

export function validateVoronoiPolygonOutput(
  id: string,
  siteCount: number,
  output: GPUVoronoiPolygonOutput
): void {
  const {geometry, sourceFeatureRows} = output;
  validateCapacity(
    id,
    'positions rows with output.polygons',
    siteCount,
    0,
    VORONOI_POLYGON_MAXIMUM_SITE_COUNT
  );
  validateRequirement(
    id,
    geometry.kind === 'polygons',
    'output.polygons.geometry.kind must be polygons'
  );
  validateSinglePackedView(
    geometry.positions,
    ['float32x2'],
    `${id} output.polygons.geometry.positions`
  );
  validateCapacity(
    id,
    'output.polygons.geometry.positions rows',
    geometry.positions.length,
    0,
    VORONOI_POLYGON_MAXIMUM_OUTPUT_VERTEX_COUNT
  );
  validateSinglePackedView(
    sourceFeatureRows,
    ['uint32'],
    `${id} output.polygons.sourceFeatureRows`
  );
  const featureCapacity = sourceFeatureRows.length;
  validateCapacity(id, 'output.polygons.sourceFeatureRows rows', featureCapacity, 0, 0xfffffffe);
  for (const field of ['featureOffsets', 'polygonOffsets', 'ringOffsets'] as const) {
    const path = `output.polygons.geometry.${field}`;
    const view = geometry[field];
    validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
    validateRequirement(
      id,
      view.length === featureCapacity + 1,
      `${path} must contain sourceFeatureRows.length + 1 rows (${featureCapacity + 1})`
    );
  }
  for (const {field, word, view} of getVoronoiPolygonStatusFields(output)) {
    const path = `output.polygons.status.${field}`;
    // The first six words in the publication layout are required.
    if (view === undefined) {
      validateRequirement(id, word >= 6, `${path} is required`);
      continue;
    }
    validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
    validateRequirement(id, view.length === 1, `${path} must contain one uint32 row`);
  }
  validateDisjointWritableViews(id, getVoronoiPolygonOutputViews(output), {
    separateDispatches: true
  });
  if (siteCount > 0 && featureCapacity > 0 && geometry.positions.length > 0) {
    validateDisjointWritableViews(id, {
      'output.polygons.geometry.positions': geometry.positions,
      'output.polygons.sourceFeatureRows': sourceFeatureRows,
      'output.polygons.geometry.ringOffsets': geometry.ringOffsets
    });
  }
  validateDisjointWritableViews(id, {
    'output.polygons.geometry.featureOffsets': geometry.featureOffsets,
    'output.polygons.geometry.polygonOffsets': geometry.polygonOffsets,
    'output.polygons.geometry.ringOffsets': geometry.ringOffsets
  });
}

/** Check the largest bindings before declaring any Voronoi nodes. */
export function getVoronoiPolygonScratchSizes(siteCount: number, edgeCount: number) {
  return {
    vertexWords: 2 * VORONOI_POLYGON_MAXIMUM_VERTEX_COUNT * siteCount,
    // Two directed links per edge, each holding the neighbor row and previous link.
    linkWords: 4 * Math.max(siteCount, edgeCount)
  };
}
