// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUGraphBufferHandle as GraphBufferHandle,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {resolveGPUElevationVerticalDatum} from '../../src/analysis-core/contracts/vertical-datum';
import {snapshotRasterBand} from '../../src/raster-analysis/raster-band-utils';

it('types and snapshots explicitly declared vertical datums', () => {
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const buffer = new GraphBufferHandle(
    {id: 'band-datum'},
    {id: 'elevation', byteLength: 24, usage: 0},
    false
  );
  const values = new GraphDataView(buffer, {
    format: 'float32',
    length: 6,
    byteOffset: 0,
    byteStride: 4,
    rowByteLength: 4
  });
  const band = makeGPURasterBand(values, grid, {verticalDatum: 'EPSG:5773'});
  expect(band.verticalDatum).toBe('EPSG:5773');
  Object.defineProperty(band, 'verticalDatum', {enumerable: false});
  const snapshot = snapshotRasterBand(band);
  band.verticalDatum = 'ellipsoidal';
  expect(snapshot.verticalDatum).toBe('EPSG:5773');
  expect(snapshot.storage).toEqual({kind: 'buffer', values});
  expect(snapshotRasterBand(makeGPURasterBand(values, grid))).not.toHaveProperty('verticalDatum');
  expect(makeGPURasterBand(values, grid)).not.toHaveProperty('verticalDatum');
  expect(makeGPURasterBand(values, grid, {verticalDatum: undefined})).not.toHaveProperty(
    'verticalDatum'
  );
});

it('resolves a datum forwarded through a proxy property read', () => {
  const elevation = new Proxy(
    {},
    {
      get: (_target, property) => (property === 'verticalDatum' ? 'EPSG:5773' : undefined)
    }
  );
  expect(resolveGPUElevationVerticalDatum(elevation)).toBe('EPSG:5773');
});
