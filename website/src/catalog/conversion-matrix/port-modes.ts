// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialAnalysisDataKind} from '../../../../modules/analysis/src/gpu-spatial-analysis/ontology/index';

export type CatalogPortMode = Readonly<{
  inputs: readonly GPUSpatialAnalysisDataKind[];
  outputs: readonly GPUSpatialAnalysisDataKind[];
}>;

// Each row describes the data roles that coexist in one source-backed route. The catalog still
// has to match these roles to the operator descriptor and to the authored website facets.
export const CATALOG_PORT_MODES: ReadonlyMap<string, readonly CatalogPortMode[]> = new Map<
  string,
  readonly CatalogPortMode[]
>([
  [
    '@luma-contributors/analysis/gpu-spatial-analysis:GPUAffineTransform',
    // geometry-edit/gpu-affine-transform.ts — each geometryType preserves the input layout.
    [
      {inputs: ['points'], outputs: ['points']},
      {inputs: ['lines'], outputs: ['lines']},
      {inputs: ['polygons'], outputs: ['polygons']}
    ]
  ],
  [
    '@luma-contributors/analysis/raster-analysis:GPURasterBlockCompressedStatistics',
    // block-compressed-statistics/gpu-raster-block-compressed-statistics.ts — output lengths
    // are the raster cell count for focal, the CSR zone count for zonal, and query count for bilinear.
    [
      {inputs: ['compressed-raster'], outputs: ['surface']},
      {inputs: ['compressed-raster', 'attributes'], outputs: ['attributes']},
      {inputs: ['compressed-raster', 'points'], outputs: ['attributes']}
    ]
  ],
  [
    '@luma-contributors/analysis/gpu-spatial-analysis:GPUTrajectoryMetrics',
    // trajectory-analysis/gpu-trajectory-metrics.ts — trackLengths and stops can be requested separately.
    [
      {inputs: ['trajectories'], outputs: ['attributes']},
      {inputs: ['trajectories'], outputs: ['points']}
    ]
  ],
  [
    '@luma-contributors/analysis/gpu-network:GPUFlowAggregation',
    // flow-aggregation/gpu-flow-aggregation.ts — ids takes two zone columns; grid and hexagon
    // take positions. Both publish flow pairs and zone totals.
    [
      {inputs: ['attributes'], outputs: ['pairs', 'attributes']},
      {inputs: ['points'], outputs: ['pairs', 'attributes']}
    ]
  ],
  [
    '@luma-contributors/analysis/geospatial-analysis:GPUGeoParquetTable',
    // geoparquet-table/gpu-geoparquet-table.ts — the caller selects one geometry family and
    // can request row-aligned scalar columns with their own validity and completeness.
    [
      {inputs: ['attributes'], outputs: ['points']},
      {inputs: ['attributes'], outputs: ['lines']},
      {inputs: ['attributes'], outputs: ['polygons']},
      {inputs: ['attributes'], outputs: ['attributes']}
    ]
  ],
  [
    '@luma-contributors/analysis/geospatial-analysis:uploadGeoArrowGeometryPort',
    // geoarrow-ports/resident-geoarrow-geometry-port.ts — upload preserves the selected encoding.
    [
      {inputs: ['points'], outputs: ['points']},
      {inputs: ['lines'], outputs: ['lines']},
      {inputs: ['polygons'], outputs: ['polygons']}
    ]
  ],
  [
    '@luma-contributors/analysis/gpu-spatial-analysis:addShorelineChangeRecipe',
    // shoreline-change/shoreline-change-recipe.ts — one route publishes transects and rate rows.
    [{inputs: ['lines', 'points', 'time-series'], outputs: ['lines', 'attributes']}]
  ],
  [
    '@luma-contributors/analysis/gpu-network:GPUTerrainEdgeCosts',
    // terrain-edge-costs/gpu-terrain-edge-costs.ts — draping writes profiles and per-part costs.
    [{inputs: ['lines', 'surface'], outputs: ['lines', 'attributes']}]
  ],
  [
    '@luma-contributors/analysis/raster-analysis:addRasterObjectClassificationRecipe',
    // object-classification/object-classification-recipe.ts — the bands yield segment predictions,
    // a class raster and its polygonized regions. The forest is a parameter, not a table input.
    [{inputs: ['surface'], outputs: ['surface', 'polygons', 'attributes']}]
  ]
]);
