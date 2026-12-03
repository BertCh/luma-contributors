// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const OPEN_FREE_MAP_STYLE_URLS = Object.freeze({
  positron: 'https://tiles.openfreemap.org/styles/positron',
  dark: 'https://tiles.openfreemap.org/styles/dark',
  bright: 'https://tiles.openfreemap.org/styles/bright'
});

export const OPEN_FREE_MAP_TILEJSON_URL = 'https://tiles.openfreemap.org/planet';
export const OPEN_FREE_MAP_ATTRIBUTION = '© OpenFreeMap © OpenMapTiles Data from OpenStreetMap';

/** Loads the current vector tile metadata. */
export async function fetchOpenFreeMapTileJson(signal: AbortSignal): Promise<{tiles: string[]}> {
  const response = await fetch(OPEN_FREE_MAP_TILEJSON_URL, {signal}).catch(error => {
    throw new Error(`${OPEN_FREE_MAP_TILEJSON_URL}: ${error.message}`, {cause: error});
  });
  if (!response.ok) {
    throw new Error(`${OPEN_FREE_MAP_TILEJSON_URL}: HTTP ${response.status}`);
  }
  const metadata = (await response.json().catch(error => {
    throw new Error(`${OPEN_FREE_MAP_TILEJSON_URL}: ${error.message}`, {cause: error});
  })) as {tiles?: string[]} | null;
  if (!Array.isArray(metadata?.tiles) || typeof metadata.tiles[0] !== 'string') {
    throw new Error(`${OPEN_FREE_MAP_TILEJSON_URL}: missing vector tile template`);
  }
  return {...metadata, tiles: metadata.tiles};
}
