// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {convertGeoArrowVectorCellToGeoJSON} from '@loaders.gl/core/geoarrow';
import {GeoParquetLoader} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {
  exportLidarJourneyAudit,
  exportLidarJourneyRoofs
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey-export';
import {prepareLidarJourneyInput} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey-input';
import {loadTinyLidarJourneyTile} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey-tile';
import {runLidarJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/lidar-journey/lidar-journey.compute';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {getBoundaryCrownPlot, getTinyLidarJourneyReference} from './lidar-journey-reference';

it('takes an original LAS tile from known ground to crowns, roof footprints and vector export', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  let longitudeOrigin = -120;
  const input = {
    ...(await loadTinyLidarJourneyTile()),
    projectToLongitudeLatitude: (east: number, north: number): [number, number] => [
      longitudeOrigin + east / 1024,
      45 + north / 2048
    ]
  };
  const pendingResult = runLidarJourney(device, input);
  // A same-tile reorder or edit during asynchronous execution cannot replace run lineage or XYZ.
  input.sourceRows.reverse();
  input.positions.fill(-99);
  input.classifications.fill(2);
  input.returnNumber!.fill(15);
  input.cellRows.fill(0);
  const result = await pendingResult;
  longitudeOrigin = -110;
  const expected = getTinyLidarJourneyReference();
  const {points, raster, metrics, crowns, roofs} = result;
  const indexFor = (sourceRow: number) => points.sourceRows.indexOf(sourceRow);
  expect(points.classifications.filter(value => value === 2)).toHaveLength(
    expected.supportedGroundCount
  );
  expect(points.classifications[indexFor(113)]).toBe(2);
  expect(points.groundStatus[indexFor(112)]).toBe(2);
  expect(points.heightStatus[indexFor(112)]).toBe(2);
  expect(points.metricCellRows[indexFor(112)]).toBe(0xffffffff);
  expect(indexFor(111)).toBe(-1);
  expect(
    Array.from(raster.coverage.keys()).filter(cell => (raster.coverage[cell] & 2) !== 0)
  ).toEqual(expected.supportedCells);
  const {cell, marker} = expected.tree;
  expect(raster.terrain[cell]).toBe(0);
  expect(raster.surface[cell]).toBe(8);
  expect(raster.canopy[cell]).toBe(8);
  expect(raster.canopy[2 * 12 + 2]).toBe(0); // Class-6 roof was reserved for plane fitting.
  expect(metrics.status.complete).toBe(1);
  expect(metrics.validity[0]).toBe(0);
  expect(metrics.validity[cell]).toBe(1);
  expect(metrics.pointCount[cell]).toBe(expected.tree.pointCount);
  expect(metrics.canopyCover[cell]).toBe(expected.tree.canopyCover);
  expect(metrics.pointDensity[cell]).toBe(expected.tree.pointDensity);
  expect(metrics.heightPercentile[cell * 2]).toBe(expected.tree.heightPercentile[0]);
  // Type-7 interpolation rounds stored heights and the probability in float32.
  expect(metrics.heightPercentile[cell * 2 + 1]).toBeCloseTo(expected.tree.heightPercentile[1], 5);
  expect(Array.from(metrics.returnRatio.slice(cell * 15, (cell + 1) * 15))).toEqual(
    expected.tree.returnRatio
  );

  expect(crowns.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
  expect(crowns.labels[cell]).toBe(marker);
  expect(crowns.trees.status).toEqual({count: 1, requiredCount: 1, overflow: 0});
  expect(Array.from(crowns.trees.ids)).toEqual([marker]);
  expect(Array.from(crowns.trees.positions)).toEqual(expected.tree.position);
  expect(Array.from(crowns.trees.cellCount)).toEqual([1]);
  expect(Array.from(crowns.trees.pointCount)).toEqual([3]);
  expect(
    Array.from(points.sourceRows).filter((_, row) => points.crownLabels[row] === marker)
  ).toEqual(expected.tree.pointSourceRows);

  expect(result.roofWindows.map(window => window.candidatePointCount)).toEqual([10, 9, 0]);
  expect(result.roofWindows[2]).toEqual({
    windowId: 'empty-window',
    candidatePointCount: 0,
    candidateOverflow: 0,
    outcome: 'insufficient-candidates'
  });
  expect(roofs).toHaveLength(2);
  for (const [index, oracle] of expected.roofs.entries()) {
    const roof = roofs[index];
    expect(result.roofWindows[index]).toMatchObject({
      outcome: 'roof',
      candidateOverflow: 0,
      planeStatus: {count: 9, requiredCount: 9, overflow: 0, approximation: 1, iterationCount: 128},
      footprintStatus: {count: 4, requiredCount: 4, overflow: 0}
    });
    expect(roof.windowId).toBe(oracle.windowId);
    expect(Array.from(roof.sourceRows)).toEqual(oracle.sourceRows);
    expect(Array.from(roof.vertexSourceRows)).toEqual(oracle.vertexSourceRows);
    expect(roof.ring).toEqual(oracle.ring);
    expect(roof.areaSquareMetres).toBe(oracle.areaSquareMetres);
    expect(roof.rootMeanSquareError).toBeCloseTo(0, 5);
    for (const [component, value] of oracle.coefficients.entries()) {
      expect(roof.coefficients[component]).toBeCloseTo(value, 5);
    }
  }

  const computationRecord = {
    id: 'lidar-journey',
    runId: 'fixed-las-tile',
    executionId: 'synthetic-check'
  };
  const bytes = await exportLidarJourneyRoofs(result, {format: 'arrow', computationRecord});
  const decoded = arrow.tableFromIPC(new Uint8Array(bytes));
  const parquet = await exportLidarJourneyRoofs(result, {format: 'geoparquet', computationRecord});
  expect(new TextDecoder().decode(parquet.slice(0, 4))).toBe('PAR1');
  const parquetTable = await GeoParquetLoader.parse(parquet, {
    parquet: {shape: 'arrow', preserveBinary: true}
  });
  if (!('getChild' in parquetTable)) throw new Error('Expected a GeoParquet Arrow table');
  expect(JSON.parse(parquetTable.schema.metadata.get('geo')!)).toMatchObject({
    primary_column: 'footprint',
    columns: {footprint: {encoding: 'WKB'}}
  });
  for (const [table, encoding] of [
    [decoded, 'geoarrow.polygon'],
    [parquetTable, 'geoarrow.wkb']
  ] as const) {
    expect(table.numRows).toBe(2);
    expect(Array.from(table.getChild('windowId')!)).toEqual(['west-roof', 'east-roof']);
    expect(Array.from(table.getChild('firstSourceRow')!)).toEqual([114, 124]);
    expect(JSON.parse(table.schema.metadata.get('luma-contributors:vector-provenance')!)).toEqual({
      sourceDatasetIds: ['lidar-journey:original-las'],
      computationRecord
    });
    expect(JSON.parse(table.schema.metadata.get('luma-contributors:lidar-roof-lineage')!)).toEqual(
      expected.roofs.map(({windowId, sourceRows, vertexSourceRows}) => ({
        windowId,
        sourceRows,
        vertexSourceRows
      }))
    );
    for (const [row, roof] of expected.roofs.entries()) {
      expect(
        convertGeoArrowVectorCellToGeoJSON(table.getChild('footprint')!, row, encoding)
      ).toEqual({type: 'Polygon', coordinates: [roof.exportRing]});
    }
  }

  const emptyBytes = await exportLidarJourneyRoofs(
    {...result, roofs: []},
    {format: 'arrow', computationRecord}
  );
  expect(arrow.tableFromIPC(new Uint8Array(emptyBytes)).numRows).toBe(0);
  const audit = await exportLidarJourneyAudit(result);
  for (const file of Object.values(audit)) {
    expect(new TextDecoder().decode(file.slice(0, 6))).toBe('ARROW1');
    expect(new TextDecoder().decode(file.slice(-6))).toBe('ARROW1');
  }
  const auditPoints = arrow.tableFromIPC(new Uint8Array(audit.points));
  expect([
    auditPoints.getChild('sourceRow')!.get(108),
    auditPoints.getChild('east')!.get(108),
    auditPoints.getChild('sourceClass')!.get(108),
    auditPoints.getChild('returnNumber')!.get(108),
    auditPoints.getChild('crown')!.get(108)
  ]).toEqual([108, 5.25, 5, 2, marker]);
  const auditCells = arrow.tableFromIPC(new Uint8Array(audit.cells));
  expect(auditCells.getChild('crown')!.get(cell)).toBe(marker);
  expect(auditCells.getChild('pointCount')!.get(cell)).toBe(4);
}, 60_000);

it('uses one cell on a terrain step and grows two crowns through their non-marker cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = prepareLidarJourneyInput(getBoundaryCrownPlot(), {
    sourceId: 'boundary-crowns',
    roofWindows: [],
    grid: {origin: [-96, -6], width: 52, height: 7, cellSize: 2}
  });
  const {points, raster, metrics, crowns} = await runLidarJourney(device, input);
  const firstCrownRow = 364;
  const westOfFace = 366;
  const onFace = 367;
  const westCell = 203;
  const eastCell = 204;
  expect([raster.terrain[westCell], raster.terrain[eastCell]]).toEqual([0, 1]);
  expect([points.heightStatus[westOfFace], points.heightStatus[onFace]]).toEqual([0, 0]);
  expect([points.heights[westOfFace], points.heights[onFace]]).toEqual([3, 4]);
  expect([points.metricCellRows[westOfFace], points.metricCellRows[onFace]]).toEqual([
    westCell,
    eastCell
  ]);
  expect(metrics.status.complete).toBe(1);
  expect(metrics.canopyCover[westCell]).toBe(0.5);
  expect(metrics.heightPercentile[westCell * 2]).toBe(1.5);
  // The 0.4 m return over flat ground distinguishes the 0.3 m first-stage PMF cutoff from 0.5 m.
  expect(points.groundStatus[369]).toBe(0);
  expect(points.classifications[369]).toBe(1);

  // Cross-smoothed heights are [8, 19/3, 13/3, 5, 6]. The western seed reaches the saddle
  // from its 19/3 shoulder before the eastern seed is popped. Both crowns must grow.
  expect(crowns.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
  expect(Array.from(crowns.trees.ids)).toEqual([202, 206]);
  expect(Array.from(crowns.trees.cellCount)).toEqual([3, 2]);
  expect(Array.from(crowns.trees.pointCount)).toEqual([3, 2]);
  expect(Array.from(crowns.labels.slice(201, 206))).toEqual([202, 202, 202, 206, 206]);
  expect(Array.from(points.crownLabels.slice(firstCrownRow, firstCrownRow + 5))).toEqual([
    202, 202, 202, 206, 206
  ]);
  expect(points.crownLabels[369]).toBe(0xffffffff);
}, 60_000);
