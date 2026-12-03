// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  DatasetManifest,
  ModuleRemoteRecipe,
  RemoteExtent,
  RemoteRecipe,
  XyzMosaicRecipe
} from '../../dataset-types';
import {loadDeliveredRaster} from '../display-delivery';
import type {RgbaImage} from '../image';
import {XYZ_PROVIDERS} from '../providers';
import {processTerrarium} from '../terrarium';
import {fetchXyzMosaic} from '../xyz';

/** Exactly one file's raw binary bytes or image pixels, ready for the showcase decoders. */
export type RemoteFile = ArrayBuffer | RgbaImage;

export type RemoteRecipeModule = (context: {
  manifest: DatasetManifest;
  file: string;
  recipe: ModuleRemoteRecipe;
  extent?: RemoteExtent;
  signal?: AbortSignal;
  onProgress?: (loaded: number, total: number | null) => void;
}) => Promise<RemoteFile>;

const modules = import.meta.glob<RemoteRecipeModule>(['./*.ts', '!./index.ts'], {
  import: 'default'
});

export async function loadXyzMosaic(
  recipe: XyzMosaicRecipe,
  signal?: AbortSignal
): Promise<RgbaImage> {
  const {provider, zoom, originPixel, width, height} = recipe;
  const image = await fetchXyzMosaic(
    XYZ_PROVIDERS[provider],
    zoom,
    [...originPixel, width, height],
    {signal}
  );
  processTerrarium(image, recipe);
  return image;
}

export async function loadRemoteFile(
  manifest: DatasetManifest,
  file: string,
  recipe: RemoteRecipe,
  signal?: AbortSignal,
  options: {extent?: RemoteExtent; onProgress?: (loaded: number, total: number | null) => void} = {}
): Promise<RemoteFile> {
  signal?.throwIfAborted();
  if (recipe.kind === 'xyz-mosaic') return loadXyzMosaic(recipe, signal);

  const extent = options.extent ?? 'display';
  if (
    extent === 'display' &&
    manifest.displayDelivery &&
    (file.endsWith('.png') || (file.endsWith('.bin') && file !== 'days.bin'))
  ) {
    const base = new URL(import.meta.env.BASE_URL, globalThis.location.href).href;
    return loadDeliveredRaster(base, {
      manifest,
      file,
      recipe,
      signal,
      onProgress: options.onProgress
    });
  }

  const load = modules[`./${manifest.id}.ts`];
  if (!load) throw new Error(`Dataset ${manifest.id}/${file}: live recipe module is missing`);
  const rebuild = await load();
  const result = await rebuild({
    manifest,
    file,
    recipe,
    signal,
    extent,
    onProgress: options.onProgress
  });
  signal?.throwIfAborted();
  return result;
}
