// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUComputationRecord} from '@luma-contributors/analysis/computation-record';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {VECTOR_EXPORT_PROVENANCE_METADATA_KEY} from '@luma-contributors/analysis/geospatial-analysis';
import {
  GPURasterBFASTMonitor,
  getGPURasterBFASTMonitorParameterValues
} from '@luma-contributors/analysis/raster-analysis';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {runChangeJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey.compute';
import {loadChangeJourneyDemo} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-demo';
import {
  getChangeJourneyObjectReadouts,
  projectChangeJourneyPolygon
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey.display';
import {CHANGE_JOURNEY_ZONE_METADATA_KEY} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-export';
import type {ChangeJourneyInput} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-input';
import rotatedCog from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-rotated.tif?url&no-inline';
import {utmToLngLat} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/utm-projection';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {createRasterTimeSeriesHarness} from '../../../analysis/test/gpu-raster/raster-time-series/raster-time-series-test-utils';
import reference from './change-journey-reference.json';

type Polygon = Iterable<Iterable<ArrayLike<number>>>;

function compareFloats(
  result: Float32Array,
  expected: readonly (number | null)[],
  name: string,
  tolerance = 0
): void {
  expect(result.length, name).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    const word = result[index];
    const item = `${name}[${index}]`;
    if (value === null) {
      expect(word, item).toBeNaN();
    } else {
      expect(Number.isFinite(word), item).toBe(true);
      expect(Math.abs(word - value), item).toBeLessThanOrEqual(tolerance);
    }
  }
}

// Rasterio's recorded labels use pixel centers. Test the same grid against independent
// even-odd crossings of the exported, absolute XY rings, without requiring a vertex order.
function containsPoint(polygon: Polygon, x: number, y: number): boolean {
  let inside = false;
  for (const ring of polygon) {
    const vertices = Array.from(ring);
    for (let index = 1; index < vertices.length; index++) {
      const [leftX, leftY] = Array.from(vertices[index - 1]);
      const [rightX, rightY] = Array.from(vertices[index]);
      if (
        leftY > y !== rightY > y &&
        x < leftX + ((y - leftY) * (rightX - leftX)) / (rightY - leftY)
      ) {
        inside = !inside;
      }
    }
  }
  return inside;
}

// Rasterio may omit intermediate collinear corners, so compare ten-metre boundary segments.
// Sorting undirected segments also permits a different ring start and winding.
function getBoundarySegments(polygon: Polygon): string[] {
  const segments: string[] = [];
  for (const ring of polygon) {
    const vertices = Array.from(ring, point => Array.from(point));
    expect(vertices[0]).toEqual(vertices.at(-1));
    for (let index = 1; index < vertices.length; index++) {
      const [startX, startY] = vertices[index - 1];
      const [endX, endY] = vertices[index];
      const stepX = Math.sign(endX - startX) * 10;
      const stepY = Math.sign(endY - startY) * 10;
      const steps = (Math.abs(endX - startX) + Math.abs(endY - startY)) / 10;
      expect(Number.isInteger(steps) && steps > 0 && (stepX === 0 || stepY === 0)).toBe(true);
      for (let step = 0; step < steps; step++) {
        const first = `${startX + step * stepX},${startY + step * stepY}`;
        const second = `${startX + (step + 1) * stepX},${startY + (step + 1) * stepY}`;
        segments.push([first, second].sort().join('/'));
      }
    }
  }
  return segments.sort();
}

it('runs the native COG stack and exports rasterio-equivalent change objects and area totals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = await loadChangeJourneyDemo();
  expect(
    input.periods.every(period =>
      period.acquisitions.every(
        acquisition => acquisition.timeMilliseconds === period.timeMilliseconds
      )
    )
  ).toBe(true);
  const result = await runChangeJourney(device, input, {readStages: true});
  expect(validateGPUComputationRecord(result.record).valid).toBe(true);
  expect(result.dates.slice(5)).toEqual(['2026-02-12T00:00:00.000Z', '2026-02-22T00:00:00.000Z']);
  expect(result.status).toMatchObject({
    complete: 1,
    labels: {converged: 1},
    polygons: {count: 2, requiredCount: 2, ringCount: 2, overflow: 0, complete: 1}
  });
  expect(result.zones).toEqual(reference.zones);
  const stages = result.stages!;
  for (const [periodRow, period] of stages.periods.entries()) {
    for (const [look, aligned] of period.aligned.entries()) {
      const expected = reference.aligned[periodRow][look];
      compareFloats(aligned.values, expected, `aligned ${periodRow}/${look}`);
      expect(Array.from(aligned.validity)).toEqual(expected.map(word => Number(word !== null)));
      expect(aligned.complete).toBe(1);
      expect(aligned.sourceGrid).toMatchObject({
        width: look === 0 ? 6 : 5,
        height: 4,
        affine: [10, 0, look === 0 ? 500000 : 500010, 0, -10, 4200000]
      });
    }
    compareFloats(
      period.mean,
      reference.composites.map(series => series[periodRow]),
      `mean ${periodRow}`
    );
    expect(Array.from(period.validCount)).toEqual(reference.validCount[periodRow]);
  }
  compareFloats(stages.composites, reference.composites.flat(), 'cell-major composites');
  expect(Array.from(stages.cellSummary)).toEqual(reference.cellSummary.flat());
  compareFloats(stages.process, reference.process.flat(), 'cell-major MOSUM', 2e-5);
  expect(Array.from(stages.changeMask)).toEqual(reference.changeMask);
  expect(Array.from(stages.monitoredValidity)).toEqual(reference.monitoredValidity);
  expect(Array.from(stages.labels)).toEqual(reference.labels);
  expect(Array.from(stages.polygonArea)).toEqual([600, 100]);
  expect(result.exported?.objects).toEqual(
    reference.objects.map(({firstSlice, lastSlice, ...object}) => ({
      ...object,
      firstBreakDate: result.dates[firstSlice],
      lastBreakDate: result.dates[lastSlice]
    }))
  );

  const table = arrow.tableFromIPC(new Uint8Array(result.exported!.file));
  expect(Array.from(table.getChild('objectId')!)).toEqual([2, 22]);
  expect(Array.from(table.getChild('sourceFeatureRow')!)).toEqual([1, 21]);
  expect(Array.from(table.getChild('area')!)).toEqual([600, 100]);
  expect(Array.from(table.getChild('lastBreakDate')!)).toEqual([result.dates[6], result.dates[5]]);
  const geometry = table.getChild('geometry')!;
  const field = table.schema.fields.find(candidate => candidate.name === 'geometry')!;
  expect(field.metadata.get('ARROW:extension:name')).toBe('geoarrow.polygon');
  expect(JSON.parse(field.metadata.get('ARROW:extension:metadata')!)).toMatchObject({
    crs: 'EPSG:32610'
  });
  expect(JSON.parse(table.schema.metadata.get(CHANGE_JOURNEY_ZONE_METADATA_KEY)!)).toEqual(
    reference.zones
  );
  expect(
    JSON.parse(table.schema.metadata.get(VECTOR_EXPORT_PROVENANCE_METADATA_KEY)!)
  ).toMatchObject({
    sourceDatasetIds: [
      'change-journey:west-cog',
      'change-journey:east-cog',
      'change-journey:administrative-grids'
    ],
    computationRecord: {id: result.record.id, runId: result.record.runId}
  });
  for (const [row, expected] of reference.objectRings.entries()) {
    expect(table.getChild('objectId')!.get(row)).toBe(expected.id);
    expect(getBoundarySegments(geometry.get(row) as Polygon)).toEqual(
      getBoundarySegments(expected.rings)
    );
  }
  const displayed = projectChangeJourneyPolygon(
    geometry.get(0) as Parameters<typeof projectChangeJourneyPolygon>[0]
  );
  expect(displayed[0]).toContainEqual(utmToLngLat(500010, 4200000, 10));
  expect(displayed.flat(2).every(Number.isFinite)).toBe(true);
  for (const [cell, label] of reference.labels.entries()) {
    const x = 500005 + 10 * (cell % 6);
    const y = 4199995 - 10 * Math.floor(cell / 6);
    const hits = [...geometry].flatMap((polygon, row) =>
      containsPoint(polygon as Polygon, x, y) ? [reference.objects[row].id] : []
    );
    expect(hits, `rasterized output cell ${cell}`).toEqual(label ? [label] : []);
  }
});

it('retains the original BFAST crossing behavior for callers without strict monitoring', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const values = harness.floats([-0.25, 0.25, -0.25, 0.25, 3e38, 2]);
  const parameters = harness.floats(
    getGPURasterBFASTMonitorParameterValues({criticalValue: 2, bandwidth: 0.25})
  );
  const acquisitionTimes = harness.words(BigInt64Array.of(0n, 1n, 2n, 3n, 4n, 5n));
  const defaults = {id: 'legacy'};
  const strict = {id: 'strict', strictMonitoring: true};
  const result = await harness.run(
    [defaults, strict].map(
      options =>
        new GPURasterBFASTMonitor({
          ...options,
          cellCount: 1,
          sliceCount: 6,
          historySliceCount: 4,
          harmonicCount: 0,
          includeTrend: false,
          values,
          parameters,
          dateAxis: {
            acquisitionTimes,
            temporalContext: {
              unit: 'second',
              epoch: 0n,
              encoding: 'int64-words',
              axis: {kind: 'irregular'}
            }
          },
          output: {
            coefficients: harness.output(`${options.id}-coefficients`, 'float32', 1),
            scores: harness.output(`${options.id}-scores`, 'float32', 2),
            cellSummary: harness.output(`${options.id}-summary`, 'uint32', 3),
            process: harness.output(`${options.id}-process`, 'float32', 2)
          }
        })
    )
  );
  expect(result['legacy-process']).toEqual(result['strict-process']);
  expect(result['legacy-process'][0]).toBe(Infinity);
  expect(result['legacy-summary']).toEqual([4, 0, 4]);
  expect(result['strict-summary']).toEqual([5, 0, 4]);
});

it('keeps zonal totals when geometry overflows and writes a zero-row Arrow file when no cell crosses', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = await loadChangeJourneyDemo();
  const overflow = await runChangeJourney(device, {...input, polygonCapacity: 1});
  expect(overflow.status).toMatchObject({
    complete: 0,
    labels: {converged: 1},
    polygons: {
      count: 1,
      requiredCount: 2,
      ringCount: 1,
      requiredRingCount: 2,
      overflow: 1,
      complete: 0
    }
  });
  expect(overflow.zones).toEqual(reference.zones);
  expect(overflow.exported).toBeUndefined();
  expect(getChangeJourneyObjectReadouts(overflow.exported?.objects.length)).toEqual({
    objects: 'Unavailable',
    firstBreakDate: 'Unavailable'
  });

  const empty = await runChangeJourney(device, {...input, criticalValue: 100});
  expect(empty.status).toMatchObject({
    complete: 1,
    polygons: {count: 0, requiredCount: 0, ringCount: 0, vertexCount: 0, overflow: 0, complete: 1}
  });
  expect(empty.exported?.objects).toEqual([]);
  expect(getChangeJourneyObjectReadouts(empty.exported?.objects.length)).toEqual({
    objects: 0,
    firstBreakDate: 'None'
  });
  const emptyTable = arrow.tableFromIPC(new Uint8Array(empty.exported!.file));
  expect(emptyTable.numRows).toBe(0);
  const emptyZones = reference.zones.map(zone => ({...zone, changedCellCount: 0, changedArea: 0}));
  expect(empty.zones).toEqual(emptyZones);
  expect(JSON.parse(emptyTable.schema.metadata.get(CHANGE_JOURNEY_ZONE_METADATA_KEY)!)).toEqual(
    emptyZones
  );
});

it('binds polygon capacity, assigned cells and zone ID order to the comparison run', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = await loadChangeJourneyDemo();
  const base = await runChangeJourney(device, input);
  const bounded = await runChangeJourney(device, {...input, polygonCapacity: 1});
  const rows = new Uint32Array(input.zones.rows);
  rows[1] = 1;
  const reassigned = await runChangeJourney(device, {...input, zones: {...input.zones, rows}});
  const reversedIds = [...input.zones.ids].reverse();
  const reordered = await runChangeJourney(device, {
    ...input,
    zones: {...input.zones, ids: reversedIds}
  });
  expect(reassigned.zones.map(zone => zone.changedArea)).toEqual([200, 500, 0, 0]);
  expect(reordered.zones.map(zone => zone.id)).toEqual(reversedIds);
  expect(
    new Set([base, bounded, reassigned, reordered].map(result => result.record.runId)).size
  ).toBe(4);
});

it('keeps the rotated native subwindow, uses retained residuals and excludes unusable statistics', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const response = await fetch(rotatedCog);
  expect(response.ok).toBe(true);
  const source = await response.blob();
  const affine = [10, 2, 500012, 1, -10, 4199991] as const;
  const input: ChangeJourneyInput = {
    grid: {
      width: 4,
      height: 1,
      affine,
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {authority: 'EPSG:32610'}
    },
    historySliceCount: 9,
    bandwidth: 1,
    criticalValue: 2,
    zones: {datasetId: 'rotated-zones', ids: ['west', 'east'], rows: Uint32Array.of(0, 0, 1, 1)},
    periods: Array.from({length: 13}, (_, band) => {
      const timeMilliseconds = Date.UTC(2026, 0, band + 1);
      return {
        timeMilliseconds,
        acquisitions: [
          {source, datasetId: 'rotated-cog', band, timeMilliseconds, window: [1, 1, 5, 2]}
        ]
      };
    })
  };
  const result = await runChangeJourney(device, input, {readStages: true});
  const stages = result.stages!;
  expect(stages.periods[0].aligned[0].sourceGrid).toMatchObject({width: 4, height: 1, affine});
  compareFloats(stages.periods[0].aligned[0].values, [1, 0, null, null], 'rotated crop');
  expect(Array.from(stages.cellSummary)).toEqual([
    0xffffffff, 2, 9, 11, 0, 9, 9, 0, 4, 0xffffffff, 0, 4
  ]);
  compareFloats(stages.process.subarray(0, 4), [null, null, null, null], 'constant history');

  // With history mean 1 and residual scale 1, the denominator is 3. For the first two usable
  // monitoring observations, the nine-observation residual window sums to 7 and 12.
  // Skipping the missing slice keeps the final observed residual window at a sum of 13.
  compareFloats(
    stages.process.subarray(4, 8),
    [7 / 3, null, 4, 13 / 3],
    'nine-observation MOSUM',
    2e-5
  );
  expect(stages.process[8]).toBeCloseTo(2.25 / (2 * Math.sqrt(0.25 / 3)), 5);
  expect(stages.process[9]).toBe(Infinity);
  expect(Array.from(stages.monitoredValidity)).toEqual([0, 1, 1, 0]);
  expect(Array.from(stages.labels)).toEqual([0, 2, 2, 0]);
  expect(Array.from(stages.monitoringIncomplete)).toEqual([0, 0, 1, 1]);
  expect(result.status.monitoring).toEqual({unresolvedCount: 2});
  expect(Array.from(stages.changeMask)).toEqual([0, 1, 1, 0]);
  expect(result.zones.map(zone => zone.monitoredCellCount)).toEqual([1, 1]);
  expect(result.zones.map(zone => zone.changedArea)).toEqual([102, 102]);
  expect(result.exported?.objects).toEqual([
    {
      id: 2,
      sourceFeatureRow: 1,
      cellCount: 2,
      area: 204,
      firstBreakDate: result.dates[9],
      lastBreakDate: result.dates[11]
    }
  ]);
});
