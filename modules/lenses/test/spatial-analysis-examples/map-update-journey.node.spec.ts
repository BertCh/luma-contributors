// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {isRasterSampleValid} from '@loaders.gl/core/loader-utils';
import {GeoArrowBuilder} from '@loaders.gl/core/geoarrow';
import * as arrow from 'apache-arrow';
import {Buffer} from 'node:buffer';
import {afterEach, expect, it, vi} from 'vitest';
import {createMapUpdateFixture} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-fixture';
import {
  planMapUpdateJourney,
  prepareMapUpdateInputs,
  type MapUpdateJourneyOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/map-update-journey/map-update-inputs';
import {
  getMapUpdateCogRange,
  makeTileMergeReference,
  mapUpdateCogOptions,
  referenceMapUpdate,
  tileReferenceId
} from './map-update-journey-reference';

afterEach(() => vi.unstubAllGlobals());

it('derives the generated scene confusion and checks relocated and absent buildings', () => {
  const expected = referenceMapUpdate();
  expect(expected.confusionMatrix).toEqual([72, 6, 5, 11]);
  expect(expected.validity.reduce((count, word) => count + word, 0)).toBe(94);
  expect(expected.objectCounts).toEqual([2, 0, 1]);
  expect(expected.partiallyObservedReferenceIds).toEqual(['old-workshop']);
  expect(referenceMapUpdate(true)).toMatchObject({
    objectCounts: [1, 2, 1],
    missingReferenceIds: ['west-survey', 'west-wide-survey'],
    unobservedReferenceIds: ['north-hall']
  });
  expect(
    expected.predicted.map(({sourceCell, referenceId, area}) => [sourceCell, referenceId, area])
  ).toEqual([
    [15, 'north-hall', 36],
    [56, 'east-warehouse', 16],
    [73, null, 16]
  ]);
});

const invalidSettings: [Partial<MapUpdateJourneyOptions>, RegExp][] = [
  [{runId: ''}, /^map-update-journey runId must be a nonempty/],
  [{threshold: Infinity}, /^map-update-journey threshold must be a finite number/],
  [{tileWidth: 0}, /^map-update-journey tileWidth /],
  [{tileHeight: 257}, /^map-update-journey tileHeight /],
  [{halo: 3}, /^map-update-journey halo /],
  [{polygonCapacity: 97}, /^map-update-journey polygonCapacity /],
  [{ringCapacity: 0}, /^map-update-journey ringCapacity /],
  [{vertexCapacity: 481}, /^map-update-journey vertexCapacity /],
  [{candidateCapacity: 0}, /^map-update-journey candidateCapacity /],
  [{crossingCapacity: 1}, /^map-update-journey crossingCapacity /],
  [{coverageCandidateCapacity: 0}, /^map-update-journey coverageCandidateCapacity /],
  [
    {simplificationTolerance: -1},
    /^map-update-journey simplificationTolerance must be a finite number/
  ]
];

it.each(invalidSettings)('refuses invalid journey settings %j', (override, message) => {
  const {options} = createMapUpdateFixture();
  expect(() => planMapUpdateJourney({...options, ...override})).toThrow(message);
});

it('requires attributed input, unique feature IDs, and a bounded benchmark COG', () => {
  const {options} = createMapUpdateFixture();
  const {imagery, reference, ...rest} = options;
  expect(() => planMapUpdateJourney({...rest, imagery: {...imagery, id: ''}, reference})).toThrow(
    /^map-update-journey imagery.id must be a nonempty/
  );
  expect(() =>
    planMapUpdateJourney({...rest, imagery, reference: {...reference, attribution: ''}})
  ).toThrow(/^map-update-journey reference.attribution must be nonempty/);
  expect(() => planMapUpdateJourney({...rest, imagery: {...imagery, band: 1}, reference})).toThrow(
    /^map-update-journey imagery.band /
  );
  expect(() =>
    planMapUpdateJourney({
      ...rest,
      imagery: {
        ...imagery,
        raster: {...imagery.raster, width: 0}
      },
      reference
    })
  ).toThrow(/^map-update-journey imagery width /);
  expect(() =>
    planMapUpdateJourney({
      ...rest,
      imagery: {
        ...imagery,
        raster: {...imagery.raster, height: 0}
      },
      reference
    })
  ).toThrow(/^map-update-journey imagery height /);
  expect(() =>
    planMapUpdateJourney({
      ...rest,
      imagery,
      reference: {
        ...reference,
        featureIds: ['one', 'one', 'three']
      }
    })
  ).toThrow(/^map-update-journey reference feature IDs must be unique/);
  const benchmark = mapUpdateCogOptions(options);
  const {imagery: benchmarkImagery} = benchmark;
  if (benchmarkImagery.kind !== 'cog') throw new Error('Expected COG fixture options');
  expect(() => planMapUpdateJourney({...benchmark, projectedCRS: undefined})).toThrow(
    /^map-update-journey projectedCRS is required for a COG/
  );
  expect(() =>
    planMapUpdateJourney({
      ...benchmark,
      projectedCRS: {
        identifier: 'EPSG:4326',
        definition: {type: 'GeographicCRS'}
      }
    })
  ).toThrow(/^map-update-journey projectedCRS must supply an identifier and a ProjectedCRS/);
  expect(() =>
    planMapUpdateJourney({...benchmark, imagery: {...benchmarkImagery, window: [0, 0, 512, 512]}})
  ).toThrow(/^map-update-journey imagery cell count /);
  expect(() =>
    planMapUpdateJourney({...benchmark, imagery: {...benchmarkImagery, window: [0, 0, 5.5, 8]}})
  ).toThrow(/^map-update-journey imagery.window must contain four integer/);
});

it('preserves qualified tile identities and refuses incomplete tile merge results', () => {
  const {options} = createMapUpdateFixture('geoarrow.multipolygon');
  const reference = makeTileMergeReference(options.reference);
  expect(planMapUpdateJourney({...options, reference}).referenceIds).toEqual([
    tileReferenceId('old-workshop'),
    tileReferenceId('east-warehouse'),
    tileReferenceId('north-hall')
  ]);
  const {merge} = reference;
  for (const loss of [
    {complete: 0},
    {overflow: 1},
    {candidateOverflow: 1},
    {unresolvedCount: 1},
    {approximation: 1}
  ]) {
    expect(() =>
      planMapUpdateJourney({
        ...options,
        reference: {
          ...reference,
          merge: {...merge, status: {...merge.status, ...loss}}
        }
      })
    ).toThrow(/^map-update-journey reference.merge.status must certify complete/);
  }
  expect(() =>
    planMapUpdateJourney({
      ...options,
      reference: {
        ...reference,
        merge: {...merge, features: []}
      }
    })
  ).toThrow(/^map-update-journey reference.merge count and features must match/);
  expect(() =>
    planMapUpdateJourney({
      ...options,
      reference: {
        ...reference,
        merge: {...merge, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}}
      }
    })
  ).toThrow(/^map-update-journey reference.merge.spatialContext must be planar/);
  expect(() =>
    planMapUpdateJourney({
      ...options,
      reference: {
        ...reference,
        merge: {...merge, features: merge.features.map(feature => ({...feature, identity: null}))}
      }
    })
  ).toThrow(/^map-update-journey reference.merge features must have stable identities/);
});

it('reads the generated COG over byte ranges and reuses its north-up affine and nodata', async () => {
  vi.stubGlobal('fetch', vi.fn(getMapUpdateCogRange));
  const input = await prepareMapUpdateInputs(mapUpdateCogOptions(createMapUpdateFixture().options));
  expect(input.grid.affine).toEqual([2, 0, 1024, 0, -2, 2048]);
  expect(input.localGrid.affine).toEqual([2, 0, 0, 0, -2, 0]);
  expect(input.grid.coordinateReferenceSystem?.authority).toBe('EPSG:3857');
  expect(input.inputFormat).toBe('uint32');
  expect(isRasterSampleValid(input.raster, 0, 0, 0)).toBe(false);
  expect(isRasterSampleValid(input.raster, 9, 0, 0)).toBe(false);
  expect(isRasterSampleValid(input.raster, 9, 1, 0)).toBe(true);
});

it('refuses a sheared grid before allocating GPU resources', async () => {
  const {options} = createMapUpdateFixture();
  const {imagery} = options;
  await expect(
    prepareMapUpdateInputs({
      ...options,
      imagery: {
        ...imagery,
        raster: {...imagery.raster, transform: [2, 1, 1024, 0, -2, 2048]}
      }
    })
  ).rejects.toThrow(/^map-update-journey imagery affine must be axis-aligned/);
});

it('refuses known CRS disagreement before allocating GPU resources', async () => {
  const {options} = createMapUpdateFixture();
  const {projectedCRS} = mapUpdateCogOptions(options);
  const sourced = {
    ...options,
    imagery: {
      ...options.imagery,
      raster: {...options.imagery.raster, crs: 'EPSG:32631'}
    }
  } satisfies MapUpdateJourneyOptions;
  await expect(prepareMapUpdateInputs(sourced)).rejects.toThrow(
    /^map-update-journey projectedCRS is required when imagery declares a CRS/
  );
  await expect(prepareMapUpdateInputs({...sourced, projectedCRS})).rejects.toThrow(
    /^map-update-journey imagery CRS frame.crs must agree/
  );
});

const UTM_31_WKT =
  'PROJCRS["WGS 84 / UTM zone 31N",' +
  'BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563]],' +
  'PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],' +
  'CONVERSION["UTM zone 31N",METHOD["Transverse Mercator",ID["EPSG",9807]],' +
  'PARAMETER["Latitude of natural origin",0,ANGLEUNIT["degree",0.0174532925199433]],' +
  'PARAMETER["Longitude of natural origin",3,ANGLEUNIT["degree",0.0174532925199433]],' +
  'PARAMETER["Scale factor at natural origin",0.9996,SCALEUNIT["unity",1]],' +
  'PARAMETER["False easting",500000,LENGTHUNIT["metre",1]],' +
  'PARAMETER["False northing",0,LENGTHUNIT["metre",1]]],' +
  'CS[Cartesian,2],AXIS["easting (E)",east,ORDER[1]],AXIS["northing (N)",north,ORDER[2]],' +
  'LENGTHUNIT["metre",1],ID["EPSG",32631]]';

it('rejects a different root WKT authority on both raster and reference inputs', async () => {
  const {options} = createMapUpdateFixture();
  const projectedCRS = mapUpdateCogOptions(options).projectedCRS!;
  const {imagery, reference} = options;
  const projectedRaster = {...imagery.raster, crs: 'EPSG:3857'};
  await expect(
    prepareMapUpdateInputs({
      ...options,
      projectedCRS,
      imagery: {
        ...imagery,
        raster: {...projectedRaster, crs: UTM_31_WKT}
      }
    })
  ).rejects.toThrow(/^map-update-journey imagery CRS frame.crs must agree/);

  const field = reference.table.schema.fields[0];
  const metadata = new Map(field.metadata);
  metadata.set(
    'ARROW:extension:metadata',
    JSON.stringify({crs: UTM_31_WKT, crs_type: 'wkt2:2019'})
  );
  const schema = new arrow.Schema([field.clone({metadata})]);
  const table = new arrow.Table(
    schema,
    reference.table.batches.map(batch => new arrow.RecordBatch(schema, batch.data))
  );
  await expect(
    prepareMapUpdateInputs({
      ...options,
      projectedCRS,
      imagery: {
        ...imagery,
        raster: projectedRaster
      },
      reference: {...reference, table}
    })
  ).rejects.toThrow(/frame.crs must agree with the geometryColumn absolute CRS/);
});

it('rejects reference table loss and malformed certificates while allowing external tables', () => {
  const {options} = createMapUpdateFixture();
  const table = options.reference.table.slice(0, 1);
  const retained = {...options, reference: {...options.reference, table, featureIds: ['retained']}};
  expect(planMapUpdateJourney(retained).referenceIds).toEqual(['retained']);
  for (const evidence of [
    {count: 1, requiredCount: 2, overflow: 1, complete: 0},
    {count: 1, requiredCount: 2, complete: 1},
    {count: 2, complete: 1},
    {count: 1, candidateOverflow: 1, complete: 1},
    {count: 1, requiredCount: 1}
  ]) {
    table.schema.metadata.set('luma-contributors:geometry-status', JSON.stringify(evidence));
    expect(() => planMapUpdateJourney(retained)).toThrow(
      /reference geometry-status must certify a complete table/
    );
  }
  table.schema.metadata.set('luma-contributors:geometry-status', '[');
  expect(() => planMapUpdateJourney(retained)).toThrow(
    /reference geometry-status must be a JSON object/
  );
  const complete = {count: 1, requiredCount: 1, complete: 1};
  table.schema.metadata.set(
    'luma-contributors:geometry-status',
    JSON.stringify({...complete, approximation: 1})
  );
  expect(() => planMapUpdateJourney(retained)).toThrow(
    /reference geometry-status.approximation must be zero/
  );
  table.schema.metadata.set(
    'luma-contributors:geometry-status',
    JSON.stringify({...complete, approximation: 0})
  );
  expect(planMapUpdateJourney(retained).referenceIds).toEqual(['retained']);
});

it('rejects an empty polygon part even when it shares a table with a valid polygon', async () => {
  const {options, rings} = createMapUpdateFixture();
  const data = GeoArrowBuilder.makeGeometryData(
    GeoArrowBuilder.buildGeometryArray(
      [
        builder => builder.beginPolygon(0),
        builder => {
          builder.beginPolygon(1);
          builder.beginLinearRing(rings[0].length);
          for (const [east, north] of rings[0]) builder.writeCoordinate(east, north);
        }
      ],
      {encoding: 'geoarrow.polygon', dimension: 'xy', offsetType: 'int32'}
    )
  );
  const field = new arrow.Field(
    'geometry',
    data.type,
    false,
    new Map([['ARROW:extension:name', 'geoarrow.polygon']])
  );
  const schema = new arrow.Schema([field]);
  const table = new arrow.Table(schema, [
    new arrow.RecordBatch(
      schema,
      arrow.makeData({type: new arrow.Struct([field]), length: 2, children: [data]})
    )
  ]);
  await expect(
    prepareMapUpdateInputs({
      ...options,
      reference: {
        ...options.reference,
        table,
        featureIds: ['empty-footprint', 'valid-footprint']
      }
    })
  ).rejects.toThrow(/^map-update-journey reference polygons must have a nonempty exterior ring/);
});

it('refuses integer calibration at a raw sample that float32 cannot represent exactly', async () => {
  const {options, samples} = createMapUpdateFixture();
  const words = Uint32Array.from(samples);
  const raster = {
    ...options.imagery.raster,
    dtype: 'uint32' as const,
    data: words,
    bands: [{index: 0, dtype: 'uint32' as const, scale: 1, offset: -16_777_216}]
  };
  const input = {...options, threshold: 0, imagery: {...options.imagery, raster}};
  words[15] = 16_777_216;
  await expect(prepareMapUpdateInputs(input)).resolves.toMatchObject({inputFormat: 'uint32'});
  words[15] = 16_777_217;
  await expect(prepareMapUpdateInputs(input)).rejects.toThrow(
    /imagery 32-bit integer samples must lie within ±16777216 where valid/
  );
});

it('captures owned decoded samples, affine, calibration and validity before the caller can mutate them', async () => {
  const {options, samples} = createMapUpdateFixture();
  const raster = options.imagery.raster;
  const pending = prepareMapUpdateInputs(options);
  samples[15] = 0;
  raster.bands[0].scale = 3;
  raster.validityMasks[0].data[15] = 0;
  raster.transform[2] = 2000;
  const captured = await pending;
  expect((captured.raster.data as Uint16Array)[15]).toBe(40);
  expect(captured.raster.bands?.[0].scale).toBe(2);
  expect(captured.grid.affine[2]).toBe(1024);
  expect(isRasterSampleValid(captured.raster, 3, 1, 0)).toBe(true);
});

it('copies Buffer-backed sample and validity views before the caller reuses their bytes', async () => {
  const {options, samples} = createMapUpdateFixture();
  const source = options.imagery.raster;
  const sampleView = Buffer.alloc(samples.length + 8)
    .subarray(4, 4 + samples.length)
    .fill(40);
  const maskView = Buffer.alloc(samples.length + 6)
    .subarray(3, 3 + samples.length)
    .fill(1);
  const pending = prepareMapUpdateInputs({
    ...options,
    imagery: {
      ...options.imagery,
      raster: {
        ...source,
        dtype: 'uint8',
        noData: 255,
        bands: [{index: 0, dtype: 'uint8', scale: 2, offset: -10, noData: 255}],
        data: [sampleView],
        validityMasks: [{...source.validityMasks[0], data: maskView}]
      }
    }
  });
  sampleView[15] = 0;
  maskView[16] = 0;

  const {raster} = await pending;
  const [plane] = raster.data as Uint8Array[];
  expect(plane).toHaveLength(samples.length);
  expect(plane[15]).toBe(40);
  expect(raster.validityMasks?.[0].data).toHaveLength(samples.length);
  expect(isRasterSampleValid(raster, 4, 1, 0)).toBe(true);
});
