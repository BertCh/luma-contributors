// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type ProviderCredit = {
  name: string;
  attribution: string;
  attributionUrl: string;
  license: string;
};

export type XyzProvider = ProviderCredit & {
  urlTemplate: string;
  tileSize: number;
  encoding: 'terrarium' | 'rgba8';
  maxZoom: number;
};

export const XYZ_PROVIDERS = {
  mapterhorn: {
    name: 'Mapterhorn',
    urlTemplate: 'https://tiles.mapterhorn.com/{z}/{x}/{y}.webp',
    tileSize: 512,
    encoding: 'terrarium',
    maxZoom: 17,
    license: 'Open-data terms vary by elevation source',
    attribution: '© Mapterhorn and its elevation data providers',
    attributionUrl: 'https://mapterhorn.com/attribution/'
  },
  'aws-terrarium': {
    name: 'AWS Terrain Tiles',
    urlTemplate: 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png',
    tileSize: 256,
    encoding: 'terrarium',
    maxZoom: 15,
    license: 'Public domain and open data with source-specific attribution',
    attribution: 'Mapzen / Tilezen Terrain Tiles on AWS',
    attributionUrl: 'https://github.com/tilezen/joerd/blob/master/docs/attribution.md'
  },
  swissimage: {
    name: 'swisstopo SWISSIMAGE',
    urlTemplate:
      'https://wmts.geo.admin.ch/1.0.0/ch.swisstopo.swissimage-product/default/{year}/3857/{z}/{x}/{y}.jpeg',
    tileSize: 256,
    encoding: 'rgba8',
    maxZoom: 20,
    license: 'swisstopo Open Government Data',
    attribution: '© swisstopo',
    attributionUrl: 'https://www.swisstopo.admin.ch/en/orthophoto-swissimage-10-cm'
  }
} as const satisfies Record<string, XyzProvider>;

export const EARTH_SEARCH = {
  name: 'Earth Search',
  baseUrl: 'https://earth-search.aws.element84.com/v1',
  license: 'Copernicus Sentinel data terms',
  attribution: 'Contains modified Copernicus Sentinel data, served by Element 84 Earth Search',
  attributionUrl: 'https://registry.opendata.aws/sentinel-2-l2a-cogs/'
};

export const PLANETARY_COMPUTER = {
  name: 'Microsoft Planetary Computer',
  baseUrl: 'https://planetarycomputer.microsoft.com/api/stac/v1',
  tokenUrl: 'https://planetarycomputer.microsoft.com/api/sas/v1/token',
  license: 'ESA WorldCover CC BY 4.0',
  attribution:
    '© ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021), processed by the WorldCover consortium',
  attributionUrl: 'https://planetarycomputer.microsoft.com/dataset/esa-worldcover'
};

export const REMOTE_PROVIDERS = {
  ...XYZ_PROVIDERS,
  'earth-search': EARTH_SEARCH,
  'planetary-computer': PLANETARY_COMPUTER
} satisfies Record<string, ProviderCredit>;

export type XyzProviderId = keyof typeof XYZ_PROVIDERS;
export type RemoteProviderId = keyof typeof REMOTE_PROVIDERS;

/** Check a STAC asset destination before requesting it or attaching credentials. */
export function validateCogAssetUrl(
  href: string,
  origin: string,
  collectionPath: string,
  itemUrl: string,
  provider: string
): URL {
  let url: URL | undefined;
  try {
    url = new URL(href);
  } catch {
    // Report malformed destinations using the trusted STAC item URL.
  }
  if (
    !url ||
    url.origin !== origin ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !url.pathname.startsWith(collectionPath) ||
    !/^\/[\w./-]+\.tif$/.test(url.pathname)
  ) {
    throw new Error(`${provider} ${itemUrl}: unexpected COG asset destination`);
  }
  return url;
}
