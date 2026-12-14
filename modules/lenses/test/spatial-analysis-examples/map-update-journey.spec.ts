// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {parse} from '@loaders.gl/core';
import {convertGeoArrowVectorCellToGeoJSON} from '@loaders.gl/core/geoarrow';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphBufferHandle as GraphBufferHandle} from '@luma.gl/graph/api';
import {GeoParquetLoader} from '@loaders.gl/tables/parquet';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPU_PREDICTION_RECONCILIATION_CHANGE} from '@luma-contributors/analysis/gpu-spatial-analysis';
import * as arrow from 'apache-arrow';
import {afterEach, expect, it, vi} from 'vitest';
import {createMapUpdateFixture} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-fixture';
import {runMapUpdateJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-journey.compute';
import {
  addMapUpdateRegularizedPrediction,
  getMapUpdateRegularizationParameters
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-graph';
import {GPU_CLASSIFICATION_AGREEMENT_STATUS} from '../../../analysis/src/dataframe-analysis/classification-agreement/index';
import {TileFeatureMergePlan} from '../../../analysis/src/geospatial-analysis/tile-feature-merge/index';
import {
  GPUTileFeatureMerge,
  materializeTileFeatureMerge
} from '../../../analysis/src/gpu-spatial-analysis/tile-feature-merge/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {importGraphBuffer} from '../../../analysis/src/analysis-core/kernels/gpu-contributor-utils';
import {makeMergeDestinations} from '../../../analysis/test/geospatial-analysis/tile-feature-merge/tile-feature-merge-gpu-fixture';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  EXTRA_SURVEY,
  getMapUpdateCogRange,
  mapUpdateCogOptions,
  referenceMapUpdate,
  tileReferenceId
} from './map-update-journey-reference';

afterEach(() => vi.unstubAllGlobals());

it('runs a COG window through tiled inference, live footprint conflation and GeoParquet', async () => {
  vi.stubGlobal('fetch', vi.fn(getMapUpdateCogRange));
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createMapUpdateFixture();
  const merge = await materializeRelativeSurvey(device, fixture);
  expect(merge.status).toMatchObject({complete: 1, count: 3, approximation: 0});
  expect(
    merge.features
      .find(feature => feature.identity?.featureId === 'north-hall')
      ?.sources.map(source => source.tileId)
  ).toEqual(['west', 'east']);
  const result = await runMapUpdateJourney(device, {
    ...mapUpdateCogOptions(fixture.options),
    reference: {
      kind: 'tile-merge',
      id: fixture.options.reference.id,
      attribution: fixture.options.reference.attribution,
      merge
    }
  });

  const expected = referenceMapUpdate();
  expect(result.status.complete).toBe(1);
  expect(result.status.stages.inference).toMatchObject({
    tileCount: 6,
    complete: 1,
    approximation: 0
  });
  expect(result.status.stages.mask).toMatchObject({count: 3, requiredCount: 3, overflow: 0});
  expect(result.status.stages.simplification).toMatchObject({count: 3, overflow: 0, complete: 1});
  expect(result.status.stages.regularization).toMatchObject({
    count: 3,
    complete: 1,
    inputIncomplete: 0
  });
  expect(result.status.stages.agreement).toMatchObject({validCount: 94, invalidCount: 0});
  expect(Array.from(result.labels)).toEqual(expected.labels);
  expect(Array.from(result.validity)).toEqual(expected.validity);
  expect(result.pixelReport).not.toBeNull();
  expect(Array.from(result.pixelReport!.confusionMatrix)).toEqual(expected.confusionMatrix);
  expect(result.pixelReport!.overallAccuracy).toBeCloseTo(83 / 94, 6);
  expect(result.pixelReport!.intersectionOverUnion[1]).toBeCloseTo(11 / 22, 6);

  const {objectReport, featureTable, geoParquet} = result;
  expect(objectReport).not.toBeNull();
  expect(Array.from(objectReport!.counts)).toEqual(expected.objectCounts);
  expect(objectReport!.missingReferenceIds).toEqual([]);
  expect(objectReport!.partiallyObservedReferenceIds).toEqual(
    expected.partiallyObservedReferenceIds.map(tileReferenceId)
  );
  expect(objectReport!.unobservedReferenceIds).toEqual([]);
  expect(objectReport!.referenceObservations).toEqual(
    expect.arrayContaining(
      expected.referenceObservations.map(observation => ({
        ...observation,
        referenceId: tileReferenceId(observation.referenceId)
      }))
    )
  );
  expect(
    objectReport!.predictions.map(({sourceCell, referenceId}) => [sourceCell, referenceId])
  ).toEqual(
    expected.predicted.map(({sourceCell, referenceId}) => [
      sourceCell,
      referenceId === null ? null : tileReferenceId(referenceId)
    ])
  );
  expect(objectReport!.predictions[0].changeFlags).toBe(0);
  expect(
    objectReport!.predictions[1].changeFlags & GPU_PREDICTION_RECONCILIATION_CHANGE.shifted
  ).toBe(4);
  expect(objectReport!.predictions[2].changeFlags).toBe(GPU_PREDICTION_RECONCILIATION_CHANGE.extra);

  expect(featureTable?.numRows).toBe(3);
  expect(geoParquet).toBeInstanceOf(ArrayBuffer);
  const decoded = await parse(geoParquet!, GeoParquetLoader, {
    parquet: {shape: 'arrow', preserveBinary: true}
  });
  expect(decoded).toBeInstanceOf(arrow.Table);
  const table = decoded as arrow.Table;
  expect(table.numRows).toBe(3);
  expect(Array.from(table.getChild('source_cell')!)).toEqual([15, 56, 73]);
  expect(Array.from(table.getChild('reference_id')!)).toEqual([
    tileReferenceId('north-hall'),
    tileReferenceId('east-warehouse'),
    null
  ]);
  expect(JSON.parse(table.schema.metadata.get('geo')!)).toMatchObject({
    version: '1.1.0',
    primary_column: 'geometry',
    columns: {
      geometry: {
        encoding: 'WKB',
        geometry_types: ['Polygon'],
        crs: {id: {authority: 'EPSG', code: 3857}}
      }
    }
  });
  expect(Array.from(table.getChild('change_flags')!)).toEqual([
    0,
    GPU_PREDICTION_RECONCILIATION_CHANGE.shifted,
    GPU_PREDICTION_RECONCILIATION_CHANGE.extra
  ]);
  expect(Array.from(table.getChild('regularized')!)).toEqual([0, 0, 0]);
  const geometry = table.getChild('geometry')!;
  const exportedIds = table.getChild('reference_id')!;
  expected.predicted.forEach(({area, bounds, referenceId}, row) => {
    expect(exportedIds.get(row)).toBe(referenceId === null ? null : tileReferenceId(referenceId));
    const polygon = convertGeoArrowVectorCellToGeoJSON(geometry, row, 'geoarrow.wkb');
    if (polygon?.type !== 'Polygon') throw new Error(`Expected exported Polygon at row ${row}`);
    expect(polygon.coordinates).toHaveLength(1);
    const [shell] = polygon.coordinates;
    const [left, bottom, right, top] = bounds;
    expect(shell.at(-1)).toEqual(shell[0]);
    for (const corner of [
      [left, bottom],
      [right, bottom],
      [right, top],
      [left, top]
    ]) {
      expect(shell).toContainEqual(corner);
    }
    for (const [east, north] of shell) {
      expect(east).toBeGreaterThanOrEqual(left);
      expect(east).toBeLessThanOrEqual(right);
      expect(north).toBeGreaterThanOrEqual(bottom);
      expect(north).toBeLessThanOrEqual(top);
      expect(east === left || east === right || north === bottom || north === top).toBe(true);
    }
    let doubledArea = 0;
    for (let vertex = 1; vertex < shell.length; vertex++) {
      const [east, north] = shell[vertex - 1];
      const [nextEast, nextNorth] = shell[vertex];
      expect(east === nextEast || north === nextNorth).toBe(true);
      doubledArea += (east - left) * (nextNorth - bottom) - (nextEast - left) * (north - bottom);
    }
    expect(doubledArea / 2).toBeCloseTo(area, 4);
  });
  expect(JSON.parse(table.schema.metadata.get('luma-contributors:attribution')!)).toEqual(
    result.attribution
  );
  expect(JSON.parse(table.schema.metadata.get('luma-contributors:missing-reference-ids')!)).toEqual(
    []
  );
  expect(
    JSON.parse(table.schema.metadata.get('luma-contributors:partially-observed-reference-ids')!)
  ).toEqual([tileReferenceId('old-workshop')]);
  expect(JSON.parse(table.schema.metadata.get('luma-contributors:vector-provenance')!)).toEqual({
    sourceDatasetIds: ['synthetic:map-update-cog', 'synthetic:map-update-footprints'],
    computationRecord: {id: 'map-update-journey', runId: 'generated-map-update'}
  });
});

it('withholds a truncated footprint update while retaining pixel agreement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {options} = createMapUpdateFixture();
  const result = await runMapUpdateJourney(device, {...options, polygonCapacity: 1});
  expect(result.status.complete).toBe(0);
  expect(result.status.stages.mask).toMatchObject({
    count: 1,
    requiredCount: 3,
    overflow: 1,
    complete: 0
  });
  expect(result.status.stages.simplification).toMatchObject({inputIncomplete: 1, complete: 0});
  expect(result.status.stages.regularization).toMatchObject({inputIncomplete: 1, complete: 0});
  expect(result.status.stages.reconciliation).toMatchObject({inputIncomplete: 1, complete: 0});
  expect(result.labels[15]).toBe(1); // Raw 40 needs the scale and offset to cross 50.
  expect(result.labels[12]).toBe(0); // Raw 30 calibrates to exactly 50.
  expect(Array.from(result.pixelReport!.confusionMatrix)).toEqual(
    referenceMapUpdate().confusionMatrix
  );
  expect(result.objectReport).toBeNull();
  expect(result.featureTable).toBeNull();
  expect(result.geoParquet).toBeNull();
});

it.each([
  {
    name: 'all-nodata',
    sample: 65535,
    code: GPU_CLASSIFICATION_AGREEMENT_STATUS.empty,
    validCount: 0,
    confusionMatrix: [0, 0, 0, 0],
    overallAccuracy: null
  },
  {
    name: 'perfect single-class',
    sample: 80,
    code: GPU_CLASSIFICATION_AGREEMENT_STATUS.undefinedKappa,
    validCount: 96,
    confusionMatrix: [0, 0, 0, 96],
    overallAccuracy: 1
  }
])('reports only defined global scores for a $name comparison', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {options, samples} = createMapUpdateFixture('geoarrow.polygon', [
    {id: 'whole-window', bounds: [0, 0, 12, 8]}
  ]);
  samples.fill(fixture.sample);
  options.imagery.raster.validityMasks[0].data.fill(1);
  const result = await runMapUpdateJourney(device, {
    ...options,
    reference: {
      ...options.reference,
      table: options.reference.table.slice(3, 4),
      featureIds: ['whole-window']
    }
  });

  expect(result.status.stages.agreement).toMatchObject({
    complete: 1,
    code: fixture.code,
    validCount: fixture.validCount
  });
  expect(result.pixelReport).toMatchObject({overallAccuracy: fixture.overallAccuracy, kappa: null});
  expect(Array.from(result.pixelReport!.confusionMatrix)).toEqual(fixture.confusionMatrix);
});

it('separates observed omissions from partial and unobserved surveys after snapshotting the input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {options, samples} = createMapUpdateFixture('geoarrow.polygon', EXTRA_SURVEY);
  const raster = options.imagery.raster;
  for (let row = 1; row < 4; row++)
    raster.validityMasks[0].data.fill(0, 12 * row + 3, 12 * row + 6);
  const pending = runMapUpdateJourney(device, options);
  // A caller edit after invocation must not restore the hall or change the captured calibration.
  raster.validityMasks[0].data.fill(1);
  samples.fill(0);
  raster.bands[0].scale = 0;
  const result = await pending;
  const expected = referenceMapUpdate(true);
  expect(Array.from(result.labels)).toEqual(expected.labels);
  expect(Array.from(result.pixelReport!.confusionMatrix)).toEqual(expected.confusionMatrix);
  expect(result.status.complete).toBe(1);
  expect(Array.from(result.objectReport!.counts)).toEqual(expected.objectCounts);
  expect(result.objectReport).toMatchObject({
    referenceObservations: expected.referenceObservations,
    missingReferenceIds: expected.missingReferenceIds,
    partiallyObservedReferenceIds: expected.partiallyObservedReferenceIds,
    unobservedReferenceIds: expected.unobservedReferenceIds
  });
  const decoded = await parse(result.geoParquet!, GeoParquetLoader, {parquet: {shape: 'arrow'}});
  expect(decoded).toBeInstanceOf(arrow.Table);
  const metadata = (decoded as arrow.Table).schema.metadata;
  expect(JSON.parse(metadata.get('luma-contributors:missing-reference-ids')!)).toEqual([
    'west-survey',
    'west-wide-survey'
  ]);
  expect(JSON.parse(metadata.get('luma-contributors:unobserved-reference-ids')!)).toEqual([
    'north-hall'
  ]);
});

it('publishes measurable squaring through the journey live-count handoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  function input<Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    values: Uint32Array | Float32Array,
    format: Format
  ) {
    const buffer = createInputBuffer(device!, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format);
  }
  function output<Format extends 'uint32' | 'float32x2'>(
    name: string,
    words: number,
    format: Format
  ) {
    const buffer = createOutputBuffer(device!, words);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  }
  const scalar = (name: string, value: number) => input(name, Uint32Array.of(value), 'uint32');
  try {
    // The left and right walls are symmetric about x=0 and x=8. Their midpoint fit preserves
    // the trapezoid's area of 48, and each corner should move a quarter unit along x.
    const positions = output('squared-positions', 10, 'float32x2');
    const regularized = output('regularized', 1, 'uint32');
    const status = {
      count: output('count', 1, 'uint32').view,
      ringCount: output('ring-count', 1, 'uint32').view,
      vertexCount: output('vertex-count', 1, 'uint32').view,
      complete: output('complete', 1, 'uint32').view,
      overflow: output('overflow', 1, 'uint32').view,
      inputIncomplete: output('input-incomplete', 1, 'uint32').view,
      approximation: output('approximation', 1, 'uint32').view
    };
    const {polygons, prediction} = addMapUpdateRegularizedPrediction(
      graph,
      {
        positions: input(
          'trapezoid',
          Float32Array.of(-0.25, 0, 8.25, 0, 7.75, 6, 0.25, 6, -0.25, 0),
          'float32x2'
        ),
        ringOffsets: input('ring-offsets', Uint32Array.of(0, 5), 'uint32'),
        polygonOffsets: input('polygon-offsets', Uint32Array.of(0, 1), 'uint32'),
        polygonClassValue: scalar('class', 1),
        sourceFeatureRows: scalar('source', 5),
        status: {
          count: scalar('input-count', 1),
          ringCount: scalar('input-ring-count', 1),
          vertexCount: scalar('input-vertex-count', 5),
          complete: scalar('input-complete', 1),
          overflow: scalar('input-overflow', 0)
        }
      },
      input('parameters', getMapUpdateRegularizationParameters(2), 'float32'),
      {
        positions: positions.view,
        regularized: regularized.view,
        status
      }
    );
    expect(prediction.predictionCount).toBe(polygons.status.count);
    expect(prediction.prediction.positions).toBe(positions.view);
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readUint32(regularized.buffer)).toEqual([1]);
      const expected = [0, 0, 8, 0, 8, 6, 0, 6, 0, 0];
      (await readFloat32(positions.buffer)).forEach((coordinate, word) =>
        expect(coordinate).toBeCloseTo(expected[word], 4)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

async function materializeRelativeSurvey(
  device: Device,
  fixture: ReturnType<typeof createMapUpdateFixture>
) {
  const origin: [number, number] = [1020, 2050];
  const survey = fixture.rings.map((ring, row) => ({
    id: fixture.options.reference.featureIds[row],
    properties: {layerName: 'buildings'},
    geometry: {
      type: 'Polygon',
      coordinates: [ring.map(([east, north]) => [east - origin[0], north - origin[1]])]
    }
  }));
  const plan = new TileFeatureMergePlan({
    vertexTolerance: 1,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {
        id: 'survey-tile-frame',
        kind: 'crs',
        crs: 'EPSG:3857',
        anchor: 'relative-origin',
        origin
      }
    },
    tiles: [
      {tileId: 'west', coreBounds: [4, -18, 12, -2]},
      {tileId: 'east', coreBounds: [12, -18, 28, -2]}
    ].map(({tileId, coreBounds}) => ({
      tileId,
      coreBounds: coreBounds as [number, number, number, number],
      provider: 'fixture-provider',
      coordinates: 'planar',
      featureIdIsStable: true,
      data: survey
    }))
  });
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphBufferHandle, Buffer>();
  const merges: GPUTileFeatureMerge[] = [];
  try {
    for (const groupIndex of plan.groups.keys()) {
      const {output} = makeMergeDestinations(graph, buffers, `survey-${groupIndex}`);
      const merge = new GPUTileFeatureMerge(graph, {
        plan,
        groupIndex,
        capacity: {intersections: 128, nodedSegments: 128},
        output
      });
      merges.push(merge);
      graph.add(merge);
    }
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      return await materializeTileFeatureMerge(plan, {
        merges,
        resolveBuffer: handle => buffers.get(handle)
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const merge of merges) merge.destroy();
    for (const buffer of buffers.values()) buffer.destroy();
  }
}
