// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CatalogMatrixEntry,
  CatalogMatrixOperator
} from '../../../../website/src/catalog/conversion-matrix/index';

export const SPATIAL_PACKAGE = '@luma-contributors/analysis/gpu-spatial-analysis';
export const RASTER_PACKAGE = '@luma-contributors/analysis/raster-analysis';

export const MATRIX_ENTRIES: readonly CatalogMatrixEntry[] = [
  {
    id: 'fixture-point-raster',
    title: 'Fixture point raster',
    symbol: 'GPUFixtureRasterize',
    importPath: SPATIAL_PACKAGE,
    authoredDataTypes: {input: ['points', 'table'], output: ['raster', 'table', 'cells']}
  },
  {
    id: 'fixture-line-raster',
    title: 'Fixture line raster',
    symbol: 'GPUFixtureRasterize',
    importPath: RASTER_PACKAGE,
    authoredDataTypes: {input: ['points', 'lines'], output: ['raster']}
  },
  {
    id: 'fixture-polygonize',
    title: 'Fixture polygonize',
    symbol: 'GPUFixturePolygonize',
    importPath: RASTER_PACKAGE,
    authoredDataTypes: {input: ['raster'], output: ['polygons', 'polygons', 'table']}
  },
  {
    id: 'fixture-join',
    title: 'Fixture join',
    symbol: 'GPUFixtureJoin',
    importPath: SPATIAL_PACKAGE,
    authoredDataTypes: {input: ['points', 'polygons', 'table'], output: ['table']}
  }
];

export const MATRIX_OPERATORS: readonly CatalogMatrixOperator[] = [
  {
    package: SPATIAL_PACKAGE,
    exportName: 'GPUFixtureRasterize',
    inputs: ['points', 'attributes', 'parameters'],
    outputs: ['surface', 'summary', 'voxel-grid']
  },
  {
    package: RASTER_PACKAGE,
    exportName: 'GPUFixtureRasterize',
    inputs: ['lines', 'points'],
    outputs: ['surface']
  },
  {
    package: RASTER_PACKAGE,
    exportName: 'GPUFixturePolygonize',
    inputs: ['surface', 'parameters'],
    outputs: ['polygons', 'attributes', 'render-geometry']
  },
  {
    package: SPATIAL_PACKAGE,
    exportName: 'GPUFixtureJoin',
    inputs: ['points', 'polygons', 'attributes'],
    outputs: ['pairs']
  }
];

// The public products are two surfaces, one polygon set and the pair table from the join.
export const EXPECTED_CELLS = [
  {from: 'points', to: 'raster', ids: ['fixture-line-raster', 'fixture-point-raster']},
  {from: 'points', to: 'table', ids: ['fixture-join']},
  {from: 'lines', to: 'raster', ids: ['fixture-line-raster']},
  {from: 'polygons', to: 'table', ids: ['fixture-join']},
  {from: 'raster', to: 'polygons', ids: ['fixture-polygonize']}
];
