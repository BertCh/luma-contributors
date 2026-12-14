// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {
  getSunDirection,
  RasterProfile,
  readRasterProfile,
  SunDirectionDial
} from '../src/terrain/instruments';

test('sun dial uses clockwise compass angles and the altitude slider grid', () => {
  expect(getSunDirection(0, -1, 315)).toEqual({azimuthDegrees: 0, altitudeDegrees: 5});
  expect(getSunDirection(1, 0, 315).azimuthDegrees).toBe(90);
  expect(getSunDirection(0, 1, 315).azimuthDegrees).toBe(180);
  expect(getSunDirection(-2, 0, 315)).toEqual({azimuthDegrees: 270, altitudeDegrees: 5});
  expect(getSunDirection(0, 0, 315)).toEqual({azimuthDegrees: 315, altitudeDegrees: 90});
  expect(getSunDirection(-0.46, -0.46, 0)).toEqual({azimuthDegrees: 315, altitudeDegrees: 35});
  const markup = renderToStaticMarkup(
    createElement(SunDirectionDial, {
      azimuthDegrees: 315,
      altitudeDegrees: 35,
      onChange: vi.fn(),
      disabled: true
    })
  );
  expect(markup.match(/disabled=""/g)).toHaveLength(2);
  expect(markup).toContain('Sun bearing');
  expect(markup).toContain('Sun altitude');
});

function makeRaster(width: number, height: number) {
  const staging = {readAsync: vi.fn(async () => new Uint8Array(storage.buffer)), destroy: vi.fn()};
  let storage: Float32Array;
  const createBuffer = vi.fn(({byteLength}: {byteLength: number}) => {
    storage = new Float32Array(byteLength / 4);
    return staging;
  });
  const copyBufferToBuffer = vi.fn(
    ({sourceOffset, destinationOffset}: {sourceOffset: number; destinationOffset: number}) => {
      storage[destinationOffset / 4] = sourceOffset / 4;
    }
  );
  const device = {
    createBuffer,
    createCommandEncoder: () => ({copyBufferToBuffer, finish: vi.fn()}),
    submit: vi.fn()
  };
  const values = {
    device,
    usage: Buffer.COPY_SRC,
    byteLength: width * height * 4
  } as unknown as Buffer;
  const request = {
    values,
    width,
    height,
    cellSize: 10,
    start: {column: width - 1, row: 0},
    end: {column: 0, row: height - 1}
  };
  return {request, device, staging, copyBufferToBuffer};
}

test('a long diagonal copies just 64 float32s and maps once', async () => {
  const {request, device, staging, copyBufferToBuffer} = makeRaster(481, 361);
  const samples = await readRasterProfile(request);
  expect(samples).toHaveLength(64);
  expect(samples[0]).toEqual({...request.start, distance: 0, value: 480});
  expect(samples.at(-1)).toEqual({...request.end, distance: 6000, value: 360 * 481});
  expect(device.createBuffer).toHaveBeenCalledWith(expect.objectContaining({byteLength: 256}));
  expect(copyBufferToBuffer).toHaveBeenCalledTimes(64);
  expect(device.submit).toHaveBeenCalledOnce();
  expect(staging.readAsync).toHaveBeenCalledOnce();
  expect(staging.destroy).toHaveBeenCalledOnce();
});

test('short sections preserve missing cells and render a linked distance control without reading', async () => {
  const {request, staging} = makeRaster(3, 1);
  const samples = await readRasterProfile({...request, noDataValue: 1});
  expect(samples.map(sample => sample.value)).toEqual([2, null, 0]);
  const markup = renderToStaticMarkup(
    createElement(RasterProfile, {
      samples,
      selected: 1,
      onSelect: vi.fn(),
      label: 'Elevation',
      unit: ' m',
      distanceUnit: 'm'
    })
  );
  expect(markup).toContain('aria-valuetext="10 m · No data"');
  expect(markup).toContain('M0 6  M100 94');
  expect(staging.readAsync).toHaveBeenCalledOnce();
});

test('fractional sample positions have distinct visible and accessible distances', async () => {
  const {request} = makeRaster(4, 1);
  const samples = (await readRasterProfile({...request, cellSize: 0.1})).map(sample => ({
    ...sample,
    value: 7
  }));
  for (const [selected, label] of ['0', '0.1', '0.2', '0.3'].entries()) {
    const markup = renderToStaticMarkup(
      createElement(RasterProfile, {
        samples,
        selected,
        onSelect: vi.fn(),
        label: 'Elevation',
        unit: ' m',
        distanceUnit: 'm'
      })
    );
    expect(markup).toContain(`<output>${label} m · 7 m</output>`);
    expect(markup).toContain(`aria-valuetext="${label} m · 7 m"`);
    expect(markup).toContain('B · 0.3 m');
  }
});

test('profile checks result currency before submitting and after readback', async () => {
  const {request, device, staging} = makeRaster(3, 1);
  const isCurrent = vi.fn(() => true).mockReturnValueOnce(false);
  await expect(readRasterProfile({...request, isCurrent})).rejects.toThrow('stale');
  expect(device.submit).not.toHaveBeenCalled();

  const pending = readRasterProfile({...request, isCurrent});
  expect(device.submit).toHaveBeenCalledOnce();
  isCurrent.mockReturnValue(false);
  await expect(pending).rejects.toThrow('stale');
  expect(staging.destroy).toHaveBeenCalledOnce();
});

test('invalid lines allocate nothing and failed reads release staging', async () => {
  const {request, device, staging} = makeRaster(10, 10);
  await expect(readRasterProfile({...request, start: request.end})).rejects.toThrow('different');
  await expect(readRasterProfile({...request, end: {row: 10, column: 0}})).rejects.toThrow(
    'inside'
  );
  expect(device.createBuffer).not.toHaveBeenCalled();
  staging.readAsync.mockRejectedValueOnce(new Error('map failed'));
  await expect(readRasterProfile(request)).rejects.toThrow('map failed');
  expect(staging.destroy).toHaveBeenCalledOnce();
});
