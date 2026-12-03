// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {buildDemoData} from '../build/demo-data-plugin.ts';
import {getDemo} from '../src/gpu/demos/index.ts';
import {prepareDisplayRasters} from './prepare-display-rasters.mjs';

export function getRunDisplayRasters(entryIds, includeFlagships = false) {
  const gpuDirectory = fileURLToPath(new URL('../src/gpu/', import.meta.url));
  const {entries} = buildDemoData(gpuDirectory);
  const sources = new Set();
  for (const id of entryIds) {
    const demo = includeFlagships ? getDemo(id) : undefined;
    const key = demo ? `demos/${demo.id}` : `runs/${id}`;
    for (const raster of entries[key]?.displayRasters ?? []) sources.add(raster);
  }
  return [...sources].sort();
}

export async function prepareRunData(entryIds, includeFlagships = false) {
  const rasters = getRunDisplayRasters(entryIds, includeFlagships);
  if (rasters.length) await prepareDisplayRasters(rasters);
}
