// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GeoArrowBuilder, type GeoArrowGeometryWriter} from '@loaders.gl/core/geoarrow';
import type {RasterAffineTransform} from '@loaders.gl/core/loader-utils';
import * as arrow from 'apache-arrow';
import type {MapUpdateJourneyOptions} from './map-update-inputs';

const WIDTH = 12;
const HEIGHT = 8;
const AFFINE = [2, 0, 1024, 0, -2, 2048] as const;
type PixelBounds = readonly [left: number, top: number, right: number, bottom: number];

export function createMapUpdateFixture(
  encoding: 'geoarrow.polygon' | 'geoarrow.multipolygon' = 'geoarrow.polygon',
  supplementalReference: readonly {id: string; bounds: PixelBounds}[] = []
) {
  const samples = new Uint16Array(WIDTH * HEIGHT).fill(10);
  const mask = new Uint8Array(samples.length).fill(1);
  const roofs: PixelBounds[] = [
    [3, 1, 6, 4],
    [8, 4, 10, 6],
    [1, 6, 3, 8]
  ];
  for (const [left, top, right, bottom] of roofs) {
    for (let row = top; row < bottom; row++)
      samples.fill(80, row * WIDTH + left, row * WIDTH + right);
  }
  samples[0] = 80;
  mask[0] = 0;
  samples[9] = 65535;
  samples[WIDTH] = 30; // Calibrated equality is background.
  samples[WIDTH + 3] = 40; // Only calibration puts this roof pixel above 50.

  // The footprints are independently specified in survey order, distinct from raster scan order.
  const reference = [
    {id: 'old-workshop', bounds: [9, 0, 11, 2]},
    {id: 'east-warehouse', bounds: [8, 5, 10, 7]},
    {id: 'north-hall', bounds: [3, 1, 6, 4]},
    ...supplementalReference
  ] as const;
  const rings = reference.map(({bounds: [left, top, right, bottom]}) => [
    world(left, bottom),
    world(right, bottom),
    world(right, top),
    world(left, top),
    world(left, bottom)
  ]);
  const writers: GeoArrowGeometryWriter[] = rings.map(ring => builder => {
    if (encoding === 'geoarrow.multipolygon') builder.beginMultiPolygon(1);
    builder.beginPolygon(1);
    builder.beginLinearRing(ring.length);
    for (const [east, north] of ring) builder.writeCoordinate(east, north);
  });
  const data = GeoArrowBuilder.makeGeometryData(
    GeoArrowBuilder.buildGeometryArray(writers, {
      encoding,
      dimension: 'xy',
      offsetType: 'int32'
    })
  );
  const field = new arrow.Field(
    'geometry',
    data.type,
    false,
    new Map([['ARROW:extension:name', encoding]])
  );
  const schema = new arrow.Schema([field]);
  const table = new arrow.Table(schema, [
    new arrow.RecordBatch(
      schema,
      arrow.makeData({type: new arrow.Struct([field]), length: reference.length, children: [data]})
    )
  ]);

  const transform: RasterAffineTransform = [...AFFINE];
  const options = {
    imagery: {
      id: 'synthetic:map-update-image',
      attribution: 'Original generated image, vis.gl contributors',
      kind: 'decoded',
      raster: {
        width: WIDTH,
        height: HEIGHT,
        bandCount: 1,
        dtype: 'uint16',
        data: samples,
        transform,
        pixelRegistration: 'area',
        noData: 65535,
        bands: [{index: 0, dtype: 'uint16', scale: 2, offset: -10, noData: 65535}],
        validityMasks: [{band: 0, width: WIDTH, height: HEIGHT, data: mask}]
      }
    },
    reference: {
      id: 'synthetic:map-update-footprints',
      attribution: 'Original generated survey footprints, vis.gl contributors',
      kind: 'footprints',
      table,
      featureIds: reference.map(feature => feature.id)
    },
    threshold: 50,
    tileWidth: 6,
    tileHeight: 5,
    halo: 1,
    polygonCapacity: 8,
    ringCapacity: 8,
    vertexCapacity: 64,
    candidateCapacity: 32,
    crossingCapacity: 64,
    coverageCandidateCapacity: 128,
    runId: 'generated-map-update'
  } satisfies MapUpdateJourneyOptions;
  return {options, rings, samples};
}

function world(column: number, row: number): [number, number] {
  return [AFFINE[2] + AFFINE[0] * column, AFFINE[5] + AFFINE[4] * row];
}
