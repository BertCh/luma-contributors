// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {loadSentinelDisplayRecipe} from '../../../../examples/deck/spatial-analysis-showcase/scripts/prepare-sentinel-display.mjs';

it('loads the display recipe bundle from the showcase dependency scope', async () => {
  const {recipes, contents} = await loadSentinelDisplayRecipe('ndvi-timeseries');
  // The recipe module imports the COG reader and its loaders.gl raster utilities.
  // Building only the date index avoids provider requests and asset writes.
  expect(contents.byteLength).toBeGreaterThan(0);
  const days = await recipes.rebuildRecipe({
    manifest: {
      id: 'display-test',
      version: 1,
      kind: 'raster',
      bbox: [0, 0, 1, 1],
      raster: {
        file: 'ndvi.bin',
        encoding: 'uint8-bin',
        width: 1,
        height: 1,
        depth: 1,
        bounds: [0, 0, 1, 1]
      },
      properties: {scenes: [{scene: 'fixture', date: '2017-01-03'}]}
    },
    file: 'days.bin',
    recipe: {kind: 'module', providers: []},
    extent: 'display'
  });
  if (!(days instanceof ArrayBuffer)) throw new Error('Expected a binary date index');
  expect(Array.from(new Uint8Array(days))).toEqual([2, 0]);
});
