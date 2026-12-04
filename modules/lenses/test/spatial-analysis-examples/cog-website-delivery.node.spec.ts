// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import worldCoverManifest from '../../../../examples/deck/spatial-analysis-showcase/public/data/chicago-population-support/manifest.json';
import {loadDeliveryWorldCover} from '../../../../website/build/display-raster-source';
import {readCogWindow} from '../../../../website/build/range-geotiff';

vi.mock('../../../../website/build/range-geotiff', () => ({readCogWindow: vi.fn()}));

it('delivers website WorldCover from the same COG window, band and no-data contract', async () => {
  const {
    source,
    nativeWindow: {colOff, rowOff, width, height}
  } = worldCoverManifest.properties;
  const window = [colOff, rowOff, colOff + width, rowOff + height] as const;
  const classes = new Uint8Array(width * height).fill(50);
  const result = {
    width,
    height,
    bands: [classes],
    noData: null,
    overview: 0,
    raster: {data: classes, width, height, bandCount: 1, dtype: 'uint8' as const},
    nativeGrid: {
      baseSize: [36000, 36000] as const,
      scale: [1, 1] as const,
      fractionalWindow: window,
      window
    }
  };
  vi.mocked(readCogWindow).mockResolvedValueOnce(result);
  const delivery = await loadDeliveryWorldCover();
  expect(readCogWindow).toHaveBeenCalledWith(source, window, {
    provider: 'ESA WorldCover',
    bands: [0]
  });
  expect(delivery).toHaveLength(classes.length + 64 * 64);
  expect(delivery.subarray(0, classes.length)).toEqual(classes);
  expect(delivery.subarray(classes.length).every(value => value === 255)).toBe(true);

  vi.mocked(readCogWindow).mockResolvedValueOnce({...result, noData: 50});
  const missing = await loadDeliveryWorldCover();
  expect(missing.subarray(0, classes.length)).toEqual(classes);
  expect(missing.subarray(classes.length).every(value => value === 0)).toBe(true);
});
