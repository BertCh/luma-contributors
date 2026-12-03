// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import manifest from '../../../../examples/deck/spatial-analysis-showcase/public/data/alps-dem/manifest.json';
import {decodeImagePixels} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/image';

// SHA-256 of the RGB rows decoded from the frozen Alps DEM fixture.
const REFERENCE_RGB_HASH = '429f2cbd637220853b1dfa89ddd78c1079b3279347363b76bc31ae09a9af11bf';

it('serves the pinned Alps DEM pixels from the local test server', async () => {
  const response = await fetch('/data/alps-dem/dem.png');
  expect(response.ok).toBe(true);
  const {width, height, pixels} = await decodeImagePixels(await response.blob());
  expect([width, height]).toEqual([manifest.raster.width, manifest.raster.height]);
  const rgb = new Uint8Array(width * height * 3);
  for (let index = 0; index < rgb.length / 3; index++) {
    rgb[index * 3] = pixels[index * 4];
    rgb[index * 3 + 1] = pixels[index * 4 + 1];
    rgb[index * 3 + 2] = pixels[index * 4 + 2];
  }
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', rgb));
  expect(Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join('')).toBe(
    REFERENCE_RGB_HASH
  );
});
