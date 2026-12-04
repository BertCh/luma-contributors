// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readFile, rename, rm, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {gzipSync} from 'node:zlib';
import {build} from 'esbuild';
import {PNG} from 'pngjs';
import {withDataCacheLock} from '../../../../scripts/data-cache/python-environment.mjs';

const SHOWCASE = fileURLToPath(new URL('../', import.meta.url));
const ROOT = new URL('../../../../', import.meta.url);
const CACHE = resolve(
  process.env.LUMA_CONTRIBUTORS_DATA_CACHE || fileURLToPath(new URL('.data-cache/', ROOT)),
  'showcase-display'
);
const DATASETS = ['dixie-spectral', 'dixie-fire', 'ndvi-timeseries', 'sentinel-cloud-repair'];
export const SENTINEL_DISPLAY_EXTERNALS = [
  '@loaders.gl/core/loader-utils',
  '@loaders.gl/raster/geotiff/api',
  '@loaders.gl/raster/geotiff/lib/tiff/geotiff-source-adapter',
  '@math.gl/core/matrix'
];

/** Resolve external imports before loading the recipe bundle from a data URL. */
export function resolveSentinelDisplayImports(source) {
  return source.replace(
    /(from |import\()(['"])([^'"]+)\2/g,
    (statement, prefix, _quote, name) => SENTINEL_DISPLAY_EXTERNALS.includes(name)
      ? prefix + JSON.stringify(import.meta.resolve(name))
      : statement
  );
}

export async function prepareSentinelDisplay({datasets = DATASETS, onDatasetError} = {}) {
  const deliveries = {};
  for (const dataset of datasets) {
    if (!DATASETS.includes(dataset)) throw new Error(`Unknown showcase display dataset: ${dataset}`);
    try {
      deliveries[dataset] = await prepareDataset(dataset);
    } catch (error) {
      const failure = new Error(`${dataset} display preparation: ${error.message}`, {cause: error});
      if (!onDatasetError) throw failure;
      onDatasetError(dataset, failure);
    }
  }
  return deliveries;
}

/** Compile the same recipe entry used by display preparation, including its resolved peers. */
export async function loadSentinelDisplayRecipe(dataset) {
  if (!DATASETS.includes(dataset)) throw new Error(`Unknown showcase display dataset: ${dataset}`);
  const {outputFiles: [bundle]} = await build({
    absWorkingDir: SHOWCASE,
    stdin: {
      contents: [
        `export {default as rebuildRecipe} from './src/data/remote/recipes/${dataset}.ts';`,
        "export * from './src/data/remote/display-delivery';",
        ...(dataset === 'dixie-fire'
          ? ["export {rebuildCanyonPreview, rebuildCanyonTerrain} from './src/data/remote/display-preview-source';"]
          : []),
        ...(dataset === 'dixie-spectral' || dataset === 'dixie-fire'
          ? ["export {rebuildTrueColourPreview} from './src/data/remote/display-preview-source';"]
          : [])
      ].join('\n'),
      resolveDir: SHOWCASE
    },
    bundle: true,
    platform: 'node',
    format: 'esm',
    external: SENTINEL_DISPLAY_EXTERNALS,
    alias: {
      '@luma-contributors/analysis/analysis-core': fileURLToPath(
        new URL('modules/analysis/src/analysis-core/contracts/earth.ts', ROOT)
      )
    },
    write: false
  });
  const source = resolveSentinelDisplayImports(bundle.text);
  const recipes = await import('data:text/javascript;base64,' + Buffer.from(source).toString('base64'));
  return {recipes, contents: bundle.contents};
}

async function prepareDataset(dataset) {
  const {recipes, contents} = await loadSentinelDisplayRecipe(dataset);
  const manifestJson = await readManifest(dataset);
  const manifest = JSON.parse(manifestJson);
  const canyonJson = dataset === 'dixie-fire' ? await readManifest('grand-canyon-dem') : '';
  const digest = createHash('sha256')
    .update(contents)
    .update(await readFile(fileURLToPath(import.meta.url)))
    .update(manifestJson)
    .update(canyonJson)
    .digest('hex');
  const directory = join(CACHE, dataset, digest);
  const folder = `${dataset}/v${manifest.displayDelivery.revision}`;
  const files = Object.keys(manifest.remote).filter(file => /\.(bin|png)$/.test(file));
  const expectedFiles = [];
  if (dataset === 'ndvi-timeseries') {
    expectedFiles.push(...manifest.properties.dates.map((_, index) => recipes.getNdviSliceName(index)));
  } else {
    expectedFiles.push(...files.map(recipes.getDisplayPayloadName));
  }
  if (manifest.displayDelivery.preview) expectedFiles.push('preview.png');
  if (dataset === 'dixie-fire') {
    expectedFiles.push(recipes.CANYON_PREVIEW_FILE, recipes.CANYON_TERRAIN_FILE);
  }
  const expectedRoutes = expectedFiles.map(file => `${folder}/${file}`);

  await mkdir(join(CACHE, dataset), {recursive: true});
  return withDataCacheLock(`${directory}.lock`, async () => {
    const delivery = await readDelivery(directory, expectedRoutes);
    if (delivery) return delivery;

    const stage = await mkdtemp(join(CACHE, dataset, '.prepare-'));
    try {
      const assets = {};
      await mkdir(join(stage, folder), {recursive: true});
      const save = async (file, bytes) => {
        const route = `${folder}/${file}`;
        await writeFile(join(stage, route), bytes);
        assets[route] = {bytes: bytes.length, sha256: hash(bytes)};
      };
      console.log(`Preparing ${dataset} showcase downloads from pinned provider assets.`);
      const prepare = () => buildDataset(manifest, files, recipes, canyonJson, save);
      if (dataset === 'dixie-fire') await withNodePngDecoder(prepare);
      else await prepare();

      await writeFile(join(stage, 'assets.json'), JSON.stringify(assets));
      const prepared = await readDelivery(stage, expectedRoutes);
      if (!prepared) throw new Error('Generated display inventory is incomplete or corrupt');
      await rm(directory, {recursive: true, force: true});
      await rename(stage, directory);
      return {directory, assets: prepared.assets};
    } finally {
      await rm(stage, {recursive: true, force: true});
    }
  });
}

async function buildDataset(manifest, files, recipes, canyonJson, save) {
  const {id, displayDelivery} = manifest;
  const rebuild = (file, onProgress) => recipes.rebuildRecipe({
    manifest, file, recipe: manifest.remote[file], extent: 'display', onProgress
  });
  if (id === 'ndvi-timeseries') {
    const bytes = new Uint8Array(await rebuild('ndvi.bin', (loaded, total) => {
      if (total) console.log(`${id}: ${Math.round(loaded / total * 100)}%`);
    }));
    const {width, height} = displayDelivery.preview;
    const count = width * height;
    const dates = manifest.properties.dates;
    const previewSlice = dates.indexOf(recipes.NDVI_PREVIEW_DATE);
    if (previewSlice < 0) throw new Error('NDVI preview date is not pinned');
    for (const [slice] of dates.entries()) {
      const values = bytes.subarray(slice * count, (slice + 1) * count);
      await save(recipes.getNdviSliceName(slice), gzipSync(values));
      if (slice === previewSlice) {
        await save('preview.png', buildNdviPreview(values, width, height));
      }
    }
    return;
  }

  if (displayDelivery.preview) {
    const acquisition = id === 'dixie-spectral'
      ? manifest.properties.scenes.find(scene => scene.label === 'after').scene
      : manifest.properties.sceneStats.after.scene;
    await save('preview.png', encodePng(await recipes.rebuildTrueColourPreview(manifest, acquisition)));
  }
  if (canyonJson) {
    const canyon = JSON.parse(canyonJson);
    await save(recipes.CANYON_PREVIEW_FILE, encodePng(await recipes.rebuildCanyonPreview(canyon)));
    await save(recipes.CANYON_TERRAIN_FILE, encodePng(await recipes.rebuildCanyonTerrain(canyon)));
  }
  // Bound concurrent decoding, and wait for all work in a batch to settle before cleaning its stage.
  for (let index = 0; index < files.length; index += 3) {
    const results = await Promise.allSettled(files.slice(index, index + 3).map(async file => {
      const raster = await rebuild(file);
      await save(recipes.getDisplayPayloadName(file), gzipSync(
        raster instanceof ArrayBuffer ? new Uint8Array(raster) : raster.pixels
      ));
    }));
    const failure = results.find(result => result.status === 'rejected');
    if (failure) throw failure.reason;
  }
}

function buildNdviPreview(values, width, height) {
  const image = new PNG({width: width / 2, height: height / 2});
  for (let row = 0; row < image.height; row++) {
    for (let column = 0; column < image.width; column++) {
      const value = values[(2 * row + 1) * width + 2 * column + 1];
      if (!value) continue;
      const vegetation = Math.max(0, value / 127.5 - 1);
      image.data.set([
        153 - 108 * vegetation, 94 + 98 * vegetation, 52 + 30 * vegetation, 255
      ], (row * image.width + column) * 4);
    }
  }
  return PNG.sync.write(image);
}

async function withNodePngDecoder(operation) {
  const previousBitmap = globalThis.createImageBitmap;
  const previousCanvas = globalThis.OffscreenCanvas;
  globalThis.createImageBitmap = async blob => ({
    ...PNG.sync.read(Buffer.from(await blob.arrayBuffer())), close() {}
  });
  globalThis.OffscreenCanvas = class {
    getContext() {
      let data;
      return {drawImage(bitmap) {data = bitmap.data;}, getImageData() {return {data};}};
    }
  };
  try {
    return await operation();
  } finally {
    globalThis.createImageBitmap = previousBitmap;
    globalThis.OffscreenCanvas = previousCanvas;
  }
}

function readManifest(dataset) {
  return readFile(join(SHOWCASE, 'public', 'data', dataset, 'manifest.json'), 'utf8');
}

function encodePng({width, height, pixels}) {
  return PNG.sync.write({width, height, data: Buffer.from(pixels)});
}

function hash(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

export async function readPreparedAsset(directory, route, expected) {
  const bytes = await readFile(join(directory, route));
  if (bytes.length !== expected.bytes || hash(bytes) !== expected.sha256) {
    throw new Error(`Corrupt prepared display asset ${route}`);
  }
  return bytes;
}

async function readDelivery(directory, expectedRoutes) {
  try {
    const assets = JSON.parse(await readFile(join(directory, 'assets.json'), 'utf8'));
    if (!assets || Object.keys(assets).length !== expectedRoutes.length) return undefined;
    for (const route of expectedRoutes) {
      const expected = Object.hasOwn(assets, route) && assets[route];
      if (!expected || !Number.isSafeInteger(expected.bytes) || expected.bytes <= 0 ||
          !/^[a-f0-9]{64}$/.test(expected.sha256)) return undefined;
      try {
        await readPreparedAsset(directory, route, expected);
      } catch (error) {
        if (error.code && error.code !== 'ENOENT' && error.code !== 'EISDIR') throw error;
        return undefined;
      }
    }
    return {directory, assets};
  } catch (error) {
    if (error.code === 'ENOENT' || error instanceof SyntaxError) return undefined;
    throw error;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const datasets = process.argv.slice(2);
  try {
    const deliveries = await prepareSentinelDisplay({datasets: datasets.length ? datasets : undefined});
    for (const {directory, assets} of Object.values(deliveries)) {
      console.log(`Prepared ${Object.keys(assets).length} showcase display downloads in ${directory}`);
    }
  } catch (error) {
    console.error(error.message);
    process.exitCode = 1;
  }
}
