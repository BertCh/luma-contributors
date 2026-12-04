// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describeRasterWindow} from '@luma-contributors/analysis/raster-analysis';
import {
  addCogWindowToGraph,
  getCogBufferBand
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/cog-resident';
import {GPURasterNDVI} from '@luma.gl/graph/gpu-raster';
import {afterEach, expect, it, vi} from 'vitest';
import {
  readSentinelWindow,
  searchSentinelScenes
} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import recording from './sentinel-stac-recording.json';
import {
  getSentinelReplayResponse,
  SENTINEL_NDVI_REFERENCE,
  SENTINEL_NDVI_VALIDITY,
  SENTINEL_REPLAY_GRID,
  SENTINEL_REPLAY_QUERY,
  SENTINEL_REPLAY_SEARCH
} from './sentinel-stac-reference';

afterEach(() => {
  vi.unstubAllGlobals();
});

it('takes both search pages through Sentinel COG windows and published GPU NDVI', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const highFirst = decodeTiff(recording.syntheticTiffs.highFirst);
  const lowFirst = decodeTiff(recording.syntheticTiffs.lowFirst);
  const [newer, older] = recording.expectedSelection;
  // The tiny in-memory TIFFs replace only the network data returned at these four recorded URLs.
  const sources = new Map([
    [newer.red, lowFirst],
    [newer.nir, highFirst],
    [older.red, highFirst],
    [older.nir, lowFirst]
  ]);
  const firstPage = recording.pages[0];
  const [firstItem] = firstPage.features;
  // This synthetic offset makes calibrated NDVI distinguishable from a ratio of raw pixels.
  const calibratedItem = {
    ...firstItem,
    properties: {...firstItem.properties, 'proj:epsg': 32611},
    assets: {
      ...firstItem.assets,
      red: withCalibration(firstItem.assets.red),
      nir: withCalibration(firstItem.assets.nir)
    }
  };
  const requestedAssets = new Set<string>();
  vi.stubGlobal('fetch', async (href: string, options?: RequestInit) => {
    const destination = new URL(href);
    if (
      `${destination.origin}${destination.pathname}` === SENTINEL_REPLAY_SEARCH &&
      !destination.searchParams.has('next')
    ) {
      return Response.json({...firstPage, features: [calibratedItem]});
    }
    const stacResponse = getSentinelReplayResponse(destination);
    if (stacResponse) return stacResponse;
    const bytes = sources.get(href);
    const range = /^bytes=(\d+)-(\d+)$/.exec(new Headers(options?.headers).get('Range') ?? '');
    if (!range || !bytes) throw new Error(`Unexpected COG request ${href}`);
    requestedAssets.add(href);
    const start = Number(range[1]);
    const end = Math.min(Number(range[2]), bytes.length - 1);
    const body = bytes.slice(start, end + 1);
    return new Response(body, {
      status: 206,
      headers: {
        'Content-Type': 'image/tiff',
        'Content-Range': `bytes ${start}-${end}/${bytes.length}`,
        'Content-Length': String(body.length)
      }
    });
  });

  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs: Array<{sceneId: string; values: Buffer; validity: Buffer}> = [];
  const {width, height} = SENTINEL_REPLAY_GRID;
  const length = width * height;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    for await (const scene of searchSentinelScenes(SENTINEL_REPLAY_QUERY)) {
      const sceneId = scene.item.id;
      const redSource = await readBand('red');
      const nearInfraredSource = await readBand('nir');
      const red = importBand('red', redSource);
      const nearInfrared = importBand('nir', nearInfraredSource);
      const values = createOutputBuffer(device, length);
      const output = importView(`${sceneId}-index`, values, 'float32');
      const validity = createOutputBuffer(device, length);
      const outputValidity = importView(`${sceneId}-validity`, validity, 'uint32');
      new GPURasterNDVI({
        id: `${sceneId}-ndvi`,
        width,
        height,
        red,
        nearInfrared,
        output,
        outputValidity
      }).addToGraph(graph);
      outputs.push({sceneId, values, validity});

      async function readBand(band: string) {
        const asset = scene.getAsset(band);
        const window = await readSentinelWindow(asset, SENTINEL_REPLAY_GRID);
        expect(window.values).toHaveLength(length);
        expect(window.noData).toBe(0);
        return window;
      }

      function importBand(band: string, window: Awaited<ReturnType<typeof readBand>>) {
        const id = `${sceneId}-${band}`;
        const description = describeRasterWindow(window.raster);
        const resident = addCogWindowToGraph(graph, id, window.raster, {
          bands: [
            {
              values: importView(
                `${id}-values`,
                createOutputBuffer(device, length),
                description.bands[0].format
              ),
              validity: importView(`${id}-validity`, createOutputBuffer(device, length), 'uint32')
            }
          ],
          status: {
            complete: importView(`${id}-complete`, createOutputBuffer(device, 1), 'uint32', 1)
          }
        });
        expect(resident.raster.getPixelWorldPosition(0, 0)).toEqual([600015, 4499995]);
        return getCogBufferBand(resident, 0);
      }
    }

    expect(outputs.map(({sceneId}) => sceneId)).toEqual(
      recording.expectedSelection.map(({id}) => id)
    );
    expect(requestedAssets).toEqual(new Set(sources.keys()));
    compiled = graph.compile();
    submitGraph(device, compiled);
    for (const [index, output] of outputs.entries()) {
      const values = await readFloat32(output.values);
      const validity = await readUint32(output.validity);
      expect(validity).toEqual(SENTINEL_NDVI_VALIDITY);
      for (const [cell, expected] of SENTINEL_NDVI_REFERENCE[index].entries()) {
        if (Number.isNaN(expected)) expect(values[cell]).toBeNaN();
        else expect(values[cell]).toBeCloseTo(expected, 6);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }

  function importView<Format extends 'float32' | 'sint32' | 'uint32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    elementCount = length
  ) {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length: elementCount});
  }

  function withCalibration(asset: typeof firstItem.assets.red) {
    return {
      ...asset,
      // Explicit asset CRS overrides the different Item CRS in this synthetic test.
      'proj:code': 'EPSG:32610',
      'raster:bands': asset['raster:bands'].map(band => ({...band, offset: -0.05}))
    };
  }
});

function decodeTiff(encoded: string): Uint8Array<ArrayBuffer> {
  return Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
}
