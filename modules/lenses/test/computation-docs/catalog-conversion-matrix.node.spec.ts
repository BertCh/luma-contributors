// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getGPUAnalysisOperatorCatalog} from '../../../analysis/src/gpu-spatial-analysis/ontology/index';
import {CATALOG_PORT_MODES} from '../../../../website/src/catalog/conversion-matrix/port-modes';
import {
  buildCatalogConversionMatrix,
  getCatalogConversions,
  type CatalogMatrixEntry,
  type CatalogMatrixOperator
} from '../../../../website/src/catalog/conversion-matrix/index';
import type {CatalogEntry} from '../../../../website/src/catalog/schema';
import type {DataTypeId} from '../../../../website/src/catalog/taxonomy';
import {
  EXPECTED_CELLS,
  MATRIX_ENTRIES,
  MATRIX_OPERATORS,
  RASTER_PACKAGE,
  SPATIAL_PACKAGE
} from './catalog-conversion-matrix-reference';

test('generates all directed cells and admits only the fixture products', () => {
  const forward = buildCatalogConversionMatrix(MATRIX_ENTRIES, MATRIX_OPERATORS);
  const reversed = buildCatalogConversionMatrix(
    [...MATRIX_ENTRIES].reverse(),
    [...MATRIX_OPERATORS].reverse()
  );
  expect(reversed.rows).toEqual(forward.rows);
  expect(forward.rows).toHaveLength(13);
  expect(forward.rows.every(({cells}) => cells.length === 13)).toBe(true);
  expect(
    forward.rows.flatMap(({from, cells}) =>
      cells.flatMap(({to, witnesses}) =>
        witnesses.length ? [{from, to, ids: witnesses.map(({id}) => id)}] : []
      )
    )
  ).toEqual(EXPECTED_CELLS);
  const pointsToRaster = getCatalogConversions(forward, 'points', 'raster');
  expect(pointsToRaster.map(({symbol, importPath}) => [symbol, importPath])).toEqual([
    ['GPUFixtureRasterize', RASTER_PACKAGE],
    ['GPUFixtureRasterize', SPATIAL_PACKAGE]
  ]);
  expect(getCatalogConversions(forward, 'raster', 'points')).toEqual([]);
  expect(getCatalogConversions(forward, 'points', 'polygons')).toEqual([]);
  expect(getCatalogConversions(forward, 'points', 'table')[0]).toMatchObject({
    inputKinds: ['points'],
    outputKinds: ['pairs']
  });
  expect(forward.issues).toEqual([
    {
      id: 'fixture-point-raster',
      symbol: 'GPUFixtureRasterize',
      importPath: SPATIAL_PACKAGE,
      side: 'output',
      dataType: 'cells',
      reason: 'unmatched-data-type'
    }
  ]);
});

test('reports a missing package, duplicate qualified descriptor, and missing port evidence', () => {
  const identity = {title: 'Synthetic entry', importPath: RASTER_PACKAGE};
  const pointsToRaster = {input: ['points'], output: ['raster']} as const;
  const entries: readonly CatalogMatrixEntry[] = [
    {
      ...identity,
      id: 'wrong-package',
      symbol: 'GPUFixtureRasterize',
      importPath: '@luma-contributors/analysis/pointcloud-analysis',
      authoredDataTypes: pointsToRaster
    },
    {
      ...identity,
      id: 'ambiguous',
      symbol: 'GPUFixtureRasterize',
      authoredDataTypes: pointsToRaster
    },
    {
      ...identity,
      id: 'unknown-output',
      // GPUPointDensity has real spatial-analysis kinds. This descriptor is in a different package.
      symbol: 'GPUPointDensity',
      authoredDataTypes: pointsToRaster
    },
    {
      ...identity,
      id: 'settings-only',
      symbol: 'GPUFixtureSettings',
      authoredDataTypes: {input: ['table'], output: ['raster']}
    },
    {
      ...identity,
      id: 'helper',
      symbol: 'GPUFixtureHelper',
      authoredDataTypes: pointsToRaster
    }
  ];
  const operators: readonly CatalogMatrixOperator[] = [
    ...MATRIX_OPERATORS,
    {
      package: RASTER_PACKAGE,
      exportName: 'GPUFixtureRasterize',
      inputs: ['points'],
      outputs: ['surface']
    },
    {package: RASTER_PACKAGE, exportName: 'GPUPointDensity', inputs: ['points'], outputs: []},
    {
      package: RASTER_PACKAGE,
      exportName: 'GPUFixtureSettings',
      inputs: ['parameters'],
      outputs: ['surface']
    },
    {
      package: RASTER_PACKAGE,
      exportName: 'GPUFixtureHelper',
      inputs: ['points'],
      outputs: ['surface'],
      role: 'helper'
    }
  ];

  const matrix = buildCatalogConversionMatrix(entries, operators);
  expect(matrix.rows.every(({cells}) => cells.every(({witnesses}) => witnesses.length === 0))).toBe(
    true
  );
  expect(matrix.issues).toMatchObject([
    {id: 'wrong-package', reason: 'unmatched-operator'},
    {id: 'ambiguous', reason: 'ambiguous-operator'},
    {id: 'unknown-output', side: 'output', reason: 'unknown-port-kinds'},
    {id: 'settings-only', side: 'input', dataType: 'table', reason: 'unmatched-data-type'}
  ]);
});

test('keeps supported same-type work and distinguishes alternate labels from a declared direction', () => {
  const entries: readonly CatalogMatrixEntry[] = [
    {
      id: 'surface-smoother',
      title: 'Surface smoother',
      symbol: 'GPUFixtureSurfaceSmoother',
      importPath: RASTER_PACKAGE,
      authoredDataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain']}
    },
    {
      id: 'terrain-to-raster',
      title: 'Terrain product as raster',
      symbol: 'GPUFixtureTerrainToRaster',
      importPath: RASTER_PACKAGE,
      authoredDataTypes: {input: ['terrain'], output: ['raster']}
    }
  ];
  const operators: CatalogMatrixOperator[] = entries.map(({symbol}) => ({
    package: RASTER_PACKAGE,
    exportName: symbol,
    inputs: ['surface'],
    outputs: ['surface']
  }));
  const matrix = buildCatalogConversionMatrix(entries, operators);

  expect(getCatalogConversions(matrix, 'raster', 'raster').map(({id}) => id)).toEqual([
    'surface-smoother'
  ]);
  expect(getCatalogConversions(matrix, 'terrain', 'terrain').map(({id}) => id)).toEqual([
    'surface-smoother'
  ]);
  expect(getCatalogConversions(matrix, 'terrain', 'raster').map(({id}) => id)).toEqual([
    'terrain-to-raster'
  ]);
  expect(getCatalogConversions(matrix, 'raster', 'terrain')).toEqual([]);
});

test('keeps a pair relation beside geometry and accepts a tabular analysis with weights', () => {
  const matrix = buildCatalogConversionMatrix(
    [
      {
        id: 'geometry-with-matches',
        title: 'Geometry with matches',
        symbol: 'GPUFixtureGeometryWithMatches',
        importPath: SPATIAL_PACKAGE,
        authoredDataTypes: {input: ['points'], output: ['polygons', 'table']}
      },
      {
        id: 'weighted-table',
        title: 'Weighted table',
        symbol: 'GPUFixtureWeightedTable',
        importPath: SPATIAL_PACKAGE,
        authoredDataTypes: {input: ['table', 'spatial-weights'], output: ['table']}
      }
    ],
    [
      {
        package: SPATIAL_PACKAGE,
        exportName: 'GPUFixtureGeometryWithMatches',
        inputs: ['points'],
        outputs: ['polygons', 'pairs', 'summary']
      },
      {
        package: SPATIAL_PACKAGE,
        exportName: 'GPUFixtureWeightedTable',
        inputs: ['attributes', 'spatial-weights'],
        outputs: ['attributes']
      }
    ]
  );
  expect(getCatalogConversions(matrix, 'points', 'table')).toMatchObject([
    {id: 'geometry-with-matches', outputKinds: ['pairs']}
  ]);
  expect(getCatalogConversions(matrix, 'table', 'table')).toMatchObject([{id: 'weighted-table'}]);
  expect(getCatalogConversions(matrix, 'spatial-weights', 'table')).toMatchObject([
    {id: 'weighted-table'}
  ]);
});

test('withholds ambiguous paired kinds and reports summaries missing authored facets', () => {
  const entries: readonly CatalogMatrixEntry[] = [
    {
      id: 'unresolved-mode',
      title: 'Unresolved mode',
      symbol: 'GPUFixtureUnresolvedMode',
      importPath: SPATIAL_PACKAGE,
      authoredDataTypes: {input: ['points', 'lines'], output: ['points', 'polygons']}
    },
    {
      id: 'unresolved-table-product',
      title: 'Unresolved table product',
      symbol: 'GPUFixtureUnresolvedTableProduct',
      importPath: RASTER_PACKAGE,
      authoredDataTypes: {input: ['raster', 'points'], output: ['raster', 'table']}
    },
    {
      id: 'missing-authored-facets',
      title: 'Missing authored facets',
      symbol: 'GPUFixtureLegacySummary',
      importPath: SPATIAL_PACKAGE
    } as CatalogMatrixEntry // Model a stale virtual summary from an untyped module.
  ];
  const matrix = buildCatalogConversionMatrix(entries, [
    {
      package: SPATIAL_PACKAGE,
      exportName: 'GPUFixtureUnresolvedMode',
      inputs: ['points', 'lines'],
      outputs: ['points', 'polygons']
    },
    {
      package: RASTER_PACKAGE,
      exportName: 'GPUFixtureUnresolvedTableProduct',
      inputs: ['compressed-raster', 'points'],
      outputs: ['surface', 'attributes']
    },
    {
      package: SPATIAL_PACKAGE,
      exportName: 'GPUFixtureLegacySummary',
      inputs: ['points'],
      outputs: ['surface']
    }
  ]);
  expect(matrix.issues).toMatchObject([
    {id: 'unresolved-mode', reason: 'unresolved-port-pairs'},
    {id: 'unresolved-table-product', reason: 'unresolved-port-pairs'},
    {id: 'missing-authored-facets', reason: 'missing-authored-data-types'}
  ]);
  expect(getCatalogConversions(matrix, 'points', 'polygons')).toEqual([]);
  expect(getCatalogConversions(matrix, 'lines', 'points')).toEqual([]);
  expect(getCatalogConversions(matrix, 'points', 'raster')).toEqual([]);
});

const websiteGroups = import.meta.glob<{entries: CatalogEntry[]}>(
  '../../../../website/src/catalog/entries/*.ts',
  {eager: true}
);

const websiteEntries: CatalogMatrixEntry[] = Object.values(websiteGroups).flatMap(({entries}) =>
  entries.map(({id, title, symbol, importPath, dataTypes}) => ({
    id,
    title,
    symbol,
    importPath,
    authoredDataTypes: dataTypes
  }))
);

test('resolves every explicit port mode against an authored entry and its operator ports', () => {
  const operators = getGPUAnalysisOperatorCatalog();
  for (const [identity, modes] of CATALOG_PORT_MODES) {
    expect(
      websiteEntries.some(entry => `${entry.importPath}:${entry.symbol}` === identity),
      identity
    ).toBe(true);
    const matches = operators.filter(
      operator => `${operator.package}:${operator.exportName}` === identity
    );
    expect(matches, identity).toHaveLength(1);
    for (const mode of modes) {
      expect(matches[0].inputs, identity).toEqual(expect.arrayContaining([...mode.inputs]));
      expect(matches[0].outputs, identity).toEqual(expect.arrayContaining([...mode.outputs]));
    }
  }
});

test('matches named website entries to the current published analysis descriptors', () => {
  const matrix = buildCatalogConversionMatrix(websiteEntries);

  expect(matrix.dataTypes.map(({id}) => id)).toEqual([
    'points',
    'lines',
    'polygons',
    'raster',
    'terrain',
    'network',
    'table',
    'time-series',
    'trajectories',
    'point-cloud',
    'splats',
    'cells',
    'spatial-weights'
  ]);
  const getIds = (from: DataTypeId, to: DataTypeId) =>
    getCatalogConversions(matrix, from, to).map(({id}) => id);
  expect(getIds('points', 'raster')).toContain('point-density');
  expect(getIds('point-cloud', 'raster')).toContain('pointcloud-rasterize');
  expect(getCatalogConversions(matrix, 'raster', 'polygons')).toContainEqual(
    expect.objectContaining({
      id: 'raster-mask-polygons',
      inputKinds: ['surface'],
      outputKinds: ['polygons']
    })
  );
  expect(getIds('polygons', 'raster')).toContain('polygon-rasterization');
  expect(getIds('polygons', 'raster')).not.toContain('raster-mask-polygons');
  expect(getIds('raster', 'points')).not.toContain('point-density');
  expect(getIds('table', 'raster')).not.toContain('pointcloud-rasterize');
  expect(getIds('raster', 'raster')).toContain('raster-cellular-automaton');
  expect(getIds('raster', 'table')).not.toContain('raster-cellular-automaton');
  expect(getIds('polygons', 'table')).toContain('point-in-polygon-join');

  const geometryTypes = ['points', 'lines', 'polygons'] as const;
  for (const from of geometryTypes) {
    for (const to of geometryTypes) {
      expect(getIds(from, to).includes('affine-transform'), `${from} to ${to}`).toBe(from === to);
    }
  }

  expect(getIds('cells', 'raster')).toContain('h3-to-raster');
  expect(getIds('polygons', 'lines')).toContain('tile-feature-merge');
  expect(getIds('table', 'lines')).not.toContain('tile-feature-merge');
  expect(getIds('points', 'raster')).toContain('tin-grid');
  expect(getIds('terrain', 'table')).toContain('terrain-edge-costs');
  expect(getIds('time-series', 'table')).toContain('shoreline-change');
  expect(getIds('raster', 'polygons')).toContain('raster-object-classification');

  // Upload transfers the prepared geometry to graph buffers and is classified as an I/O helper.
  for (const {id: from} of matrix.dataTypes) {
    for (const {id: to} of matrix.dataTypes) {
      expect(getIds(from, to), `${from} to ${to}`).not.toContain('upload-geoarrow-geometry-port');
    }
  }

  expect(
    matrix.issues.filter(({id}) =>
      [
        'forcing-schedule',
        'geoarrow-result-export',
        'h3-to-raster',
        'mesh-sampling',
        'mesh-simplification',
        'overture-transportation-extract',
        'overture-transportation-routing',
        'raster-object-classification',
        'raster-window-planning',
        'shoreline-change',
        'terrain-edge-costs',
        'tessera-radar-pack',
        'tile-feature-merge',
        'tin-grid',
        'upload-geoarrow-geometry-port',
        'watershed-seam-evidence'
      ].includes(id)
    )
  ).toEqual([]);

  const compressedStatistics = 'raster-block-compressed-statistics';
  expect(getIds('raster', 'raster')).toContain(compressedStatistics);
  expect(getIds('raster', 'table')).toContain(compressedStatistics);
  expect(getIds('points', 'table')).toContain(compressedStatistics);
  expect(getIds('table', 'table')).toContain(compressedStatistics);
  expect(getIds('points', 'raster')).not.toContain(compressedStatistics);
  expect(getIds('table', 'raster')).not.toContain(compressedStatistics);

  expect(getIds('spatial-weights', 'table')).toContain('hot-spot-analysis-gi-star');
  expect(getIds('table', 'table')).toContain('hot-spot-analysis-gi-star');
  expect(getIds('spatial-weights', 'polygons')).not.toContain('hot-spot-analysis-gi-star');
  expect(getIds('trajectories', 'table')).toContain('trajectory-metrics');
  expect(getIds('trajectories', 'points')).toContain('trajectory-metrics');
  expect(getCatalogConversions(matrix, 'table', 'table')).toContainEqual(
    expect.objectContaining({
      id: 'flow-aggregation',
      inputKinds: ['attributes'],
      outputKinds: expect.arrayContaining(['pairs'])
    })
  );
  expect(getIds('points', 'table')).toContain('flow-aggregation');
  expect(getIds('table', 'network')).not.toContain('flow-aggregation');

  for (const [to, outputKind] of [
    ['table', 'attributes'],
    ['points', 'points'],
    ['lines', 'lines'],
    ['polygons', 'polygons']
  ] as const) {
    expect(getCatalogConversions(matrix, 'table', to), `GeoParquet table to ${to}`).toContainEqual(
      expect.objectContaining({
        id: 'geoparquet-table',
        inputKinds: ['attributes'],
        outputKinds: [outputKind]
      })
    );
  }
});
