// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ColumnDtype, RasterEncoding} from './loaders';
import type {RemoteProviderId, XyzProviderId} from './remote/providers';

/**
 * Catalog metadata of one showcase dataset. Each `src/data/datasets/<id>.dataset.ts` default-exports
 * one of these; the `#/data` page and every scene's attribution drawer read it. The bytes themselves
 * are described by `public/data/<id>/manifest.json` (see `src/data/README.md`).
 */
export type DatasetInfo = {
  /** Kebab-case id; equals the folder name under `public/data/` and the dataset file name. */
  id: string;
  /** Human-readable title. */
  title: string;
  /** One or two sentences describing the data. */
  description: string;
  /** Licence name or terms of use. */
  license: string;
  /** Attribution line shown next to every scene that uses the dataset. */
  attribution: string;
  /** Page the data was obtained from. */
  sourceUrl: string;
  /** Approximate download size in bytes. */
  approxBytes: number;
  /** `[west, south, east, north]` in degrees. */
  bbox: [number, number, number, number];
};

/** One binary column of a manifest (see `src/data/README.md`). */
export type ManifestColumn = {
  file: string;
  dtype: ColumnDtype;
  /** Interleaved components per row. Defaults to 1. */
  components?: number;
  /** Row count. */
  length: number;
  unit?: string;
  /** Names of dense category indexes, for `uint8` category columns. */
  categories?: string[];
};

/** One raster file of a manifest: `manifest.raster` or an entry of `manifest.rasters`. */
export type RasterSpec = {
  file: string;
  encoding: RasterEncoding;
  width: number;
  height: number;
  /** Stacked slices for `*-bin` encodings (time or band), laid out `[t][row][col]`. Default 1. */
  depth?: number;
  /** `[west, south, east, north]` degrees. */
  bounds: [number, number, number, number];
  /** Ground sampling distance in metres, when recorded. */
  cellSizeGroundM?: number;
  noData?: number | null;
  unit?: string;
  /** Multiply raw values by this (reflectance bands use 0.0001). */
  scale?: number;
  /** Added after `scale`. */
  offset?: number;
  /** `rg-uv-8bit` decode ranges; when absent they are read from `properties`. */
  uRange?: [number, number];
  vRange?: [number, number];
  /** Extra georeferencing the data builder recorded, for example `projection: 'EPSG:3857'`. */
  [key: string]: unknown;
};

/** `manifest.json` of a showcase dataset. */
export type DatasetManifest = {
  id: string;
  version: number;
  /** Versioned display-only downloads and the regional preview's georeferencing. */
  displayDelivery?: {
    revision: number;
    preview?: {
      bounds: [number, number, number, number];
      boundsProjected: [number, number, number, number];
      width: number;
      height: number;
    };
  };
  kind: 'points' | 'polygons' | 'lines' | 'network' | 'trajectories' | 'raster' | 'table' | 'flows';
  count?: number;
  /** `[west, south, east, north]` degrees. */
  bbox: [number, number, number, number];
  crs?: string;
  columns?: Record<string, ManifestColumn>;
  geometry?: {type: string; file: string};
  /** The primary raster. */
  raster?: RasterSpec;
  /** Additional named rasters (for example the bands and masks of `dixie-fire`). */
  rasters?: Record<string, RasterSpec>;
  properties?: Record<string, unknown>;
  /** Runtime files rebuilt from live sources, keyed by their dataset-relative filename. */
  remote?: RemoteFiles;
};

/** A Web Mercator pixel window in the provider's native tile grid. */
export type XyzMosaicRecipe = {
  kind: 'xyz-mosaic';
  provider: Exclude<XyzProviderId, 'swissimage'>;
  zoom: number;
  originPixel: [number, number];
  width: number;
  height: number;
  /** Optional vertical quantisation step in metres, a multiple of 1/256 m. */
  quantisation?: number;
  /** Optional change from the local 3×3 median that triggers spike repair, in metres. */
  spikeThreshold?: number;
  /** Apply after quantisation and repair. */
  water?: {threshold: number; noData: number};
};

/** A file reconstructed by the dataset's module in `remote/recipes/`. */
export type ModuleRemoteRecipe = {
  kind: 'module';
  providers: RemoteProviderId[];
  parameters?: Record<string, unknown>;
  /** Geometry of the live display grid when it differs from the locked extract. */
  display?: Required<Pick<RasterSpec, 'width' | 'height' | 'bounds' | 'cellSizeGroundM'>>;
};

export type RemoteExtent = 'test' | 'display';
export type RemoteRecipe = XyzMosaicRecipe | ModuleRemoteRecipe;
export type RemoteFiles = Record<string, RemoteRecipe>;

export function getRasterSpecForExtent(
  spec: RasterSpec,
  recipe: RemoteRecipe | undefined,
  extent: RemoteExtent = 'display'
): RasterSpec {
  return extent === 'display' && recipe?.kind === 'module' && recipe.display
    ? {...spec, ...recipe.display}
    : spec;
}
