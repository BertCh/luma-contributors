// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {LoadedDataset} from '../../../../examples/deck/spatial-analysis-showcase/src/data/catalog';
import type {RasterSpec} from '../../../../examples/deck/spatial-analysis-showcase/src/data/dataset-types';
import dixieSpectral from '../../../../examples/deck/spatial-analysis-showcase/src/data/datasets/dixie-spectral.dataset';
import {
  createSpectralEvidence,
  type SpectralEvidenceOptions
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/spectral-evidence.compute';
import type {SceneContext} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';

it('builds the spectral evidence scene through its regional NIR graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const mask = new Uint8Array(250 * 250).fill(1);
  const reflectance = new Float32Array(mask.length).fill(0.25);
  const raster: RasterSpec = {
    file: 'nir.bin',
    encoding: 'float32-bin',
    width: 250,
    height: 250,
    bounds: [-121.1, 40, -120.9, 40.2],
    projection: 'EPSG:32610',
    boundsProjected: [600000, 4485000, 615000, 4500000],
    cellSizeM: 60
  };
  const dataset = new LoadedDataset(
    dixieSpectral,
    {
      manifest: {
        id: dixieSpectral.id,
        version: 1,
        kind: 'raster',
        bbox: raster.bounds,
        raster,
        rasters: {nir_before: raster}
      },
      columns: {},
      geojson: null,
      raster: null
    },
    'synthetic'
  );
  vi.spyOn(dataset, 'loadRaster').mockResolvedValue({
    values: reflectance,
    width: raster.width,
    height: raster.height,
    encoding: raster.encoding,
    depth: 1,
    bands: 1,
    bounds: raster.bounds,
    spec: raster
  });
  vi.spyOn(dataset, 'fileUrl').mockImplementation(
    file => `https://example.test/spectral-fixture/${file}`
  );
  const fetchMask = vi.fn((url: string) => {
    const path = new URL(url).pathname;
    if (
      !['validity_before.bin', 'validity_after.bin', 'land_valid_after.bin'].some(file =>
        path.endsWith('/' + file)
      )
    )
      throw new Error(`Unexpected spectral fixture URL ${url}`);
    return new Response(mask.slice());
  });
  const ignore = () => {};
  const context = {
    device,
    options: {
      date: 'before',
      product: 'ndvi',
      saviL: '0.5',
      indexEpsilon: '0.000001',
      indexClamp: 'none',
      constraint: 'simplex',
      component: '0',
      maximumIterations: '64',
      tolerance: '0.0001',
      regionView: 'distribution',
      selectedRegion: '0',
      changeThreshold: '0.02'
    },
    datasets: {get: () => dataset},
    signal: new AbortController().signal,
    forceSynthetic: true,
    theme: () => 'light',
    ground: () => 'light',
    getViewport: () => null,
    requestLayers: ignore,
    setReadout: vi.fn(),
    setLegendExtent: ignore,
    refreshLegends: ignore,
    setLegendData: vi.fn(),
    setOptions: ignore,
    flyTo: ignore,
    getViewState: () => ({longitude: -121, latitude: 40.1, zoom: 13}),
    setChart: ignore,
    refreshTooltip: ignore,
    limits: device.limits,
    setStatus: vi.fn(),
    setAnnotations: ignore,
    setMapDragEnabled: ignore,
    setHighlight: ignore,
    setAnnotationTime: ignore,
    fitBounds: ignore,
    setCost: ignore,
    setTimelineData: ignore,
    reducedMotion: () => true,
    getMetersPerPixel: () => 1,
    setFurniture: ignore,
    setAnnotationHalo: ignore,
    getCompare: () => null
  } satisfies SceneContext<SpectralEvidenceOptions>;
  let instance: Awaited<ReturnType<typeof createSpectralEvidence>> | undefined;
  vi.stubGlobal('fetch', fetchMask);
  try {
    instance = await createSpectralEvidence(context);
    expect(fetchMask).toHaveBeenCalledTimes(3);
    expect(instance.getCompiledGraphs()).toHaveLength(3);
    expect(context.setReadout).toHaveBeenCalledWith(
      'regionalEvidence',
      expect.stringContaining('GPU quadrant')
    );
  } finally {
    instance?.destroy();
    vi.unstubAllGlobals();
  }
});
