// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterEach, expect, it, vi} from 'vitest';
import {addCogWindowToGraph} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog-resident';
import {
  readCogWindow,
  type CogWindow,
  type CogWindowOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog';
import {
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  COG_FIXTURE_PROVIDER,
  COG_FIXTURE_URL,
  getCogFixtureResponse,
  LEGACY_PADDED_WINDOW
} from './cog-window-reference';

afterEach(() => vi.unstubAllGlobals());

const cases: Array<{
  name: string;
  fixture: Parameters<typeof getCogFixtureResponse>[1];
  window: CogWindow;
  options: Partial<CogWindowOptions>;
  format: 'sint32' | 'float32' | 'uint32';
  values: number[][];
  validity: number[][];
  affine: number[];
  centers: number[][];
  sourceBands: number[];
}> = [
  {
    name: 'ordered Int16 values, padding and GDAL nodata',
    fixture: 'area',
    window: [-1, -1, 4, 2],
    options: {bands: [1, 0], fillValue: 77},
    format: 'sint32',
    ...LEGACY_PADDED_WINDOW,
    centers: [LEGACY_PADDED_WINDOW.firstCenter],
    sourceBands: [1, 0]
  },
  {
    name: 'bilinear ramp values on their sampling centers',
    fixture: 'ramp',
    window: [0, 0, 4, 1],
    options: {outputSize: [2, 1], resampleMethod: 'bilinear'},
    format: 'float32',
    values: [[0.5, 2.5]],
    validity: [[1, 1]],
    affine: [2, 0, -0.5, 0, -1, 1],
    centers: [
      [0.5, 0.5],
      [2.5, 0.5]
    ],
    sourceBands: [0]
  },
  {
    name: 'valid interpolation equal to source nodata',
    fixture: 'sentinelCollision',
    window: [0, 0, 2, 1],
    options: {outputSize: [4, 1], resampleMethod: 'bilinear'},
    format: 'sint32',
    values: [[-2, 0, 2, 2]],
    validity: [[1, 1, 1, 1]],
    affine: [0.5, 0, 0.25, 0, -1, 1],
    centers: [[0.5, 0.5]],
    sourceBands: [0]
  },
  {
    name: 'red validity from an alpha plane omitted from the request',
    fixture: 'alpha',
    window: [0, 0, 2, 1],
    options: {bands: [0]},
    format: 'uint32',
    values: [[42, 99]],
    validity: [[0, 1]],
    affine: [1, 0, 0, 0, -1, 10],
    centers: [[0.5, 9.5]],
    sourceBands: [0]
  }
];

it.each(cases)('publishes $name into caller-owned GPU views', async expected => {
  vi.stubGlobal('fetch', (_url: string, options?: RequestInit) =>
    getCogFixtureResponse(options, expected.fixture)
  );
  const result = await readCogWindow(COG_FIXTURE_URL, expected.window, {
    provider: COG_FIXTURE_PROVIDER,
    ...expected.options
  });
  expect(result.overview).toBe(0);
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const length = expected.values[0].length;
  const allocateView = <Format extends 'sint32' | 'float32' | 'uint32'>(
    id: string,
    format: Format,
    count: number
  ) => {
    const buffer = createOutputBuffer(device, count);
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length: count})};
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const residentBands = expected.values.map((_values, index) => ({
      values: allocateView(`values-${index}`, expected.format, length),
      validity: allocateView(`validity-${index}`, 'uint32', length)
    }));
    const complete = allocateView('complete', 'uint32', 1);
    const resident = addCogWindowToGraph(graph, 'cog-fixture', result.raster, {
      bands: residentBands.map(({values, validity}) => ({
        values: values.view,
        validity: validity.view
      })),
      status: {complete: complete.view}
    });
    expect(resident.raster.metadata.affine).toEqual(expected.affine);
    expected.centers.forEach((center, index) =>
      expect(resident.raster.getPixelWorldPosition(index, 0)).toEqual(center)
    );
    expect(resident.description.bands.map(band => band.sourceBandIndex)).toEqual(
      expected.sourceBands
    );
    compiled = graph.compile();
    submitGraph(device, compiled);

    for (const [index, {values, validity}] of residentBands.entries()) {
      // Copy into an owned ArrayBuffer so each typed-array constructor accepts it.
      const raw = (await values.buffer.readAsync()).slice();
      const ArrayType =
        expected.format === 'sint32'
          ? Int32Array
          : expected.format === 'float32'
            ? Float32Array
            : Uint32Array;
      const valuesView = new ArrayType(raw.buffer, 0, length);
      expect(Array.from(valuesView)).toEqual(expected.values[index]);
      expect(await readUint32(validity.buffer)).toEqual(expected.validity[index]);
    }
    expect(await readUint32(complete.buffer)).toEqual([1]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
