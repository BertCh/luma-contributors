// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NumericRasterData} from '@loaders.gl/core/loader-utils';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPURasterWindow} from '../../../src/raster-analysis/raster-window/gpu-raster-window';
import {
  describeRasterWindow,
  type RasterWindowOptions
} from '../../../src/raster-analysis/raster-window/raster-window-parameters';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOutputBuffer, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  AREA_WINDOW,
  createMixedWindow,
  MIXED_WINDOW,
  OVERVIEW_WINDOW,
  POINT_WINDOW,
  TIFF_CALIBRATION
} from './raster-window-oracle';
import {AREA_TIFF, POINT_TIFF, readTiffOverview, readTiffWindow} from './raster-window-tiff';

const TIFF_BANDS = [
  {id: 'band-0', format: 'sint32', scale: TIFF_CALIBRATION.scale, offset: TIFF_CALIBRATION.offset},
  {id: 'band-1', format: 'sint32'}
] as const;
const MIXED_BANDS = [
  {id: 'band-1', format: 'float32', scale: 2, offset: -1},
  {id: 'band-0', format: 'uint32'}
] as const;

async function verifyResidentWindow(
  device: Device,
  raster: NumericRasterData,
  window: RasterWindowOptions,
  oracle: Pick<typeof AREA_WINDOW, 'affine' | 'firstCenter' | 'values' | 'validity'> & {
    level?: number;
  },
  expectedBands: readonly Pick<GPURasterBand, 'id' | 'format' | 'scale' | 'offset'>[]
) {
  const graph = new GPUCommandGraph(device);
  const description = describeRasterWindow(raster, window);
  const {pixelCount} = description;
  const bufferWordLength = 2 + 2 * description.bands.length * (pixelCount + 1);
  const buffer = createOutputBuffer(device, bufferWordLength);
  const previous = new Uint32Array(bufferWordLength).fill(0xdeadbeef);
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const handle = graph.importBuffer(
      {id: 'resident', byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const bands = description.bands.map(({format}, index) => {
      const valuesWordOffset = 1 + 2 * index * (pixelCount + 1);
      const validityWordOffset = valuesWordOffset + pixelCount + 1;
      return {
        values: graph.createDataView(handle, {
          format,
          length: pixelCount,
          byteOffset: valuesWordOffset * 4
        }),
        validity: graph.createDataView(handle, {
          format: 'uint32',
          length: pixelCount,
          byteOffset: validityWordOffset * 4
        })
      };
    });
    const complete = graph.createDataView(handle, {
      format: 'uint32',
      length: 1,
      byteOffset: (bufferWordLength - 1) * 4
    });
    const contributor = new GPURasterWindow({raster, window, output: {bands, status: {complete}}});
    // Snapshots must already be independent of caller mutations before graph compilation.
    for (const source of Array.isArray(raster.data) ? raster.data : [raster.data]) source.fill(0);
    graph.add(contributor);
    compiled = graph.compile();
    expect(contributor.raster.metadata.affine).toEqual(oracle.affine);
    expect(contributor.raster.getPixelWorldPosition(0, 0)).toEqual(oracle.firstCenter);
    if (oracle.level !== undefined) expect(contributor.raster.metadata.level).toBe(oracle.level);
    expect(contributor.status.complete).toBe(complete);
    expect(contributor.raster.bands).toHaveLength(expectedBands.length);
    const residentViews = contributor.raster.bands.map((band, index) => {
      const {storage, validity} = band;
      const expected = expectedBands[index];
      expect(band.id).toBe(expected.id);
      expect(band.format).toBe(expected.format);
      expect(band.scale).toBe(expected.scale);
      expect(band.offset).toBe(expected.offset);
      if (storage.kind !== 'buffer' || !validity) {
        throw new Error(`Resident band ${band.id} requires buffer values and validity`);
      }
      expect(storage.values).toBe(bands[index].values);
      expect(validity).toBe(bands[index].validity);
      return {values: storage.values, validity};
    });
    for (let encoding = 0; encoding < 2; encoding++) {
      buffer.write(previous);
      submitGraph(device, compiled, undefined);
      const bytes = await buffer.readAsync();
      const rawWords = new Uint32Array(bytes.buffer, bytes.byteOffset, bufferWordLength);
      for (const [index, band] of residentViews.entries()) {
        const {values, validity} = band;
        const ArrayType: new (
          buffer: ArrayBufferLike,
          byteOffset: number,
          length: number
        ) => ArrayLike<number> =
          values.format === 'sint32'
            ? Int32Array
            : values.format === 'uint32'
              ? Uint32Array
              : Float32Array;
        expect(
          Array.from(new ArrayType(bytes.buffer, bytes.byteOffset + values.byteOffset, pixelCount))
        ).toEqual(oracle.values[index]);
        expect(
          Array.from(
            rawWords.subarray(validity.byteOffset / 4, validity.byteOffset / 4 + pixelCount)
          )
        ).toEqual(oracle.validity[index]);
        expect(rawWords[values.byteOffset / 4 - 1]).toBe(0xdeadbeef);
        expect(rawWords[validity.byteOffset / 4 - 1]).toBe(0xdeadbeef);
      }
      expect(rawWords[bufferWordLength - 2]).toBe(0xdeadbeef);
      expect(rawWords[contributor.status.complete.byteOffset / 4]).toBe(1);
    }
  } finally {
    compiled?.destroy();
    buffer.destroy();
  }
}

it.each([
  false,
  true
])('uploads the clipped GDAL window exactly with interleaved=%s', async interleaved => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const raster = await readTiffWindow(AREA_TIFF, {
    bounds: [
      [500002, 1188],
      [500012, 1197]
    ],
    width: 5,
    height: 3,
    bands: [1, 0],
    interleaved
  });
  await verifyResidentWindow(
    device,
    raster,
    {pixelBounds: [1, -1, 6, 3], corePixelBounds: [2, 1, 4, 2]},
    AREA_WINDOW,
    TIFF_BANDS
  );
});

it('uploads a GDAL point-registered window at the same world sample centers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const raster = await readTiffWindow(POINT_TIFF, {
    bounds: [
      [500003, 1189.5],
      [500009, 1195.5]
    ],
    width: 3,
    height: 2,
    bands: [1, 0]
  });
  await verifyResidentWindow(device, raster, {}, POINT_WINDOW, TIFF_BANDS);
});

it('decodes and uploads the same calibrated odd-width overview as Node', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const raster = await readTiffOverview();
  const {band, scale, offset} = TIFF_CALIBRATION;
  expect(raster.overview).toBe(OVERVIEW_WINDOW.level);
  expect(raster.bands?.[0]).toMatchObject({index: band - 1, scale, offset});
  await verifyResidentWindow(
    device,
    raster,
    {},
    {
      level: OVERVIEW_WINDOW.level,
      affine: OVERVIEW_WINDOW.affine,
      firstCenter: OVERVIEW_WINDOW.firstCenter,
      values: [OVERVIEW_WINDOW.values],
      validity: [OVERVIEW_WINDOW.validity]
    },
    TIFF_BANDS.slice(0, 1)
  );
});

it('uploads mixed float and exact integer planes with raw-domain validity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await verifyResidentWindow(
    device,
    createMixedWindow(),
    {bands: [1, 0], pixelBounds: [1, -2, 5, 2]},
    MIXED_WINDOW,
    MIXED_BANDS
  );
});
