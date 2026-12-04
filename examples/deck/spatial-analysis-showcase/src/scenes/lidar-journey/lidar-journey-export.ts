// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {ArrowWriter} from '@loaders.gl/tables/arrow/bundled';
import {
  exportGeoArrowResult,
  type GeoArrowResultExportOptions
} from '@luma-contributors/analysis/geospatial-analysis';
import type {LidarJourneyResult} from './lidar-journey.compute';

/** Write the roof attribute table with a polygon column, in native Arrow IPC or GeoParquet. */
export function exportLidarJourneyRoofs(
  result: LidarJourneyResult,
  options: Pick<GeoArrowResultExportOptions, 'format' | 'computationRecord'>
): Promise<ArrayBuffer> {
  const {roofs, sourceId, geometryCRS} = result;
  const pair = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
  const polygon = new arrow.List(
    new arrow.Field('rings', new arrow.List(new arrow.Field('vertices', pair, false)), false)
  );
  const coordinates = roofs.map(roof => [roof.exportRing]);
  const table = new arrow.Table({
    footprint: arrow.vectorFromArray(coordinates, polygon),
    windowId: arrow.vectorFromArray(
      roofs.map(roof => roof.windowId),
      new arrow.Utf8()
    ),
    pointCount: arrow.makeVector(Uint32Array.from(roofs, roof => roof.sourceRows.length)),
    firstSourceRow: arrow.makeVector(Uint32Array.from(roofs, roof => roof.sourceRows[0])),
    areaSquareMetres: arrow.makeVector(Float64Array.from(roofs, roof => roof.areaSquareMetres)),
    normalEast: arrow.makeVector(Float32Array.from(roofs, roof => roof.coefficients[0])),
    normalNorth: arrow.makeVector(Float32Array.from(roofs, roof => roof.coefficients[1])),
    normalUp: arrow.makeVector(Float32Array.from(roofs, roof => roof.coefficients[2])),
    offsetMetres: arrow.makeVector(Float32Array.from(roofs, roof => roof.coefficients[3])),
    rootMeanSquareError: arrow.makeVector(
      Float32Array.from(roofs, roof => roof.rootMeanSquareError)
    )
  });
  const fields = table.schema.fields.slice();
  fields[0] = fields[0].clone({
    metadata: new Map([
      ['ARROW:extension:name', 'geoarrow.polygon'],
      [
        'ARROW:extension:metadata',
        JSON.stringify(geometryCRS ? {crs: geometryCRS, crs_type: 'authority_code'} : {})
      ]
    ])
  });
  const schema = new arrow.Schema(
    fields,
    new Map([
      ['luma-contributors:lidar-grid', JSON.stringify(result.grid)],
      ['luma-contributors:lidar-source-frame', JSON.stringify(result.sourceFrame)],
      [
        'luma-contributors:lidar-plane-frame',
        'Local plot XYZ in metres, before polygon reprojection'
      ],
      [
        'luma-contributors:lidar-roof-lineage',
        JSON.stringify(
          roofs.map(roof => ({
            windowId: roof.windowId,
            sourceRows: Array.from(roof.sourceRows),
            vertexSourceRows: Array.from(roof.vertexSourceRows)
          }))
        )
      ],
      [
        'luma-contributors:lidar-roof-status',
        JSON.stringify(
          result.roofWindows.map(window => ({
            windowId: window.windowId,
            outcome: window.outcome,
            candidatePointCount: window.candidatePointCount,
            candidateOverflow: window.candidateOverflow,
            planeStatus: window.planeStatus,
            footprintStatus: window.footprintStatus
          }))
        )
      ]
    ])
  );
  const polygons = new arrow.Table(
    schema,
    table.batches
      .filter(batch => batch.numRows > 0)
      .map(batch => new arrow.RecordBatch(schema, batch.data))
  );
  return exportGeoArrowResult(polygons, {...options, sourceDatasetIds: [sourceId]});
}

/** Three bounded IPC tables for comparing the shipped King County sample with lidR. */
export async function exportLidarJourneyAudit(result: LidarJourneyResult) {
  const {positions, returnNumber, sourceRows} = result.points;
  const pointColumn = (component: number) =>
    Float32Array.from(sourceRows, (_, row) => positions[row * 3 + component]);
  const points = arrow.tableFromArrays({
    sourceRow: sourceRows,
    east: pointColumn(0),
    north: pointColumn(1),
    elevation: pointColumn(2),
    sourceClass: result.points.sourceClassifications,
    groundClass: result.points.classifications,
    groundStatus: result.points.groundStatus,
    height: result.points.heights,
    heightStatus: result.points.heightStatus,
    cell: result.points.cellRows,
    metricCell: result.points.metricCellRows,
    crown: result.points.crownLabels,
    ...(returnNumber && {returnNumber})
  });
  const cells = arrow.tableFromArrays({
    cell: Uint32Array.from(result.raster.coverage, (_, cell) => cell),
    terrain: result.raster.terrain,
    surface: result.raster.surface,
    canopy: result.raster.canopy,
    coverage: result.raster.coverage,
    crown: result.crowns.labels,
    pointCount: result.metrics.pointCount,
    pointDensity: result.metrics.pointDensity,
    canopyCover: result.metrics.canopyCover,
    median: Float32Array.from(
      result.metrics.pointCount,
      (_, cell) => result.metrics.heightPercentile[cell * 2]
    ),
    percentile95: Float32Array.from(
      result.metrics.pointCount,
      (_, cell) => result.metrics.heightPercentile[cell * 2 + 1]
    )
  });
  const {trees} = result.crowns;
  const treeTable = arrow.tableFromArrays({
    marker: trees.ids,
    maximum: trees.maximum,
    cellCount: trees.cellCount,
    pointCount: trees.pointCount,
    east: Float32Array.from(trees.ids, (_, tree) => trees.positions[tree * 3]),
    north: Float32Array.from(trees.ids, (_, tree) => trees.positions[tree * 3 + 1])
  });
  const encode = (table: arrow.Table) => {
    table.schema.metadata.set('luma-contributors:lidar-source-id', result.sourceId);
    table.schema.metadata.set('luma-contributors:lidar-grid', JSON.stringify(result.grid));
    table.schema.metadata.set(
      'luma-contributors:lidar-source-frame',
      JSON.stringify(result.sourceFrame)
    );
    table.schema.metadata.set(
      'luma-contributors:lidar-status',
      JSON.stringify({
        metrics: result.metrics.status,
        crowns: result.crowns.status
      })
    );
    return ArrowWriter.encode(table, {arrow: {container: 'file'}});
  };
  const [pointFile, cellFile, treeFile] = await Promise.all([
    encode(points),
    encode(cells),
    encode(treeTable)
  ]);
  return {points: pointFile, cells: cellFile, trees: treeFile};
}
