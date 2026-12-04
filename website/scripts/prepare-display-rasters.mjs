// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readFile, rename, rm, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {gzipSync} from 'node:zlib';
import {build} from 'esbuild';
import {PNG} from 'pngjs';
import {
  resolveSentinelDisplayImports,
  SENTINEL_DISPLAY_EXTERNALS
} from '../../examples/deck/spatial-analysis-showcase/scripts/prepare-sentinel-display.mjs';
import {
  DISPLAY_RASTER_PATH,
  DISPLAY_RASTERS,
  getDisplayRasterRecord,
  NDVI_HEIGHT,
  NDVI_WIDTH,
  REFLECTANCE_HEIGHT,
  REFLECTANCE_WIDTH
} from '../src/gpu/data/display-raster-assets.ts';

const WEBSITE = fileURLToPath(new URL('../', import.meta.url));
const PUBLIC = path.join(WEBSITE, 'public');
const WIND_PATH = 'data/helene-wind-display.bin';
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

const PRODUCERS = {
  canyon: 'export {loadElevationImage} from "./src/gpu/data/elevation";',
  reflectance: 'export {loadDeliveryReflectance} from "./build/display-raster-source";',
  burnRatio: 'export {loadDeliveryReflectance} from "./build/display-raster-source";',
  focusedNir: 'export {loadDeliveryFocusedNir} from "./build/display-raster-source";',
  focusedNdvi: 'export {loadDeliveryNdvi} from "./build/display-raster-source";',
  ndvi: 'export {loadDeliveryNdvi} from "./build/display-raster-source";',
  worldcover: 'export {loadDeliveryWorldCover} from "./build/display-raster-source";',
  wind: ''
};

export async function prepareDisplayRasters(sources = Object.keys(DISPLAY_RASTERS), publicDirectory = PUBLIC) {
  const output = path.join(publicDirectory, DISPLAY_RASTER_PATH);
  const script = await readFile(fileURLToPath(import.meta.url));
  for (const source of sources) {
    if (!Object.hasOwn(PRODUCERS, source)) throw new Error(`Unknown display raster source: ${source}`);
    const {outputFiles: [module]} = await build({
      stdin: {contents: PRODUCERS[source], resolveDir: WEBSITE},
      bundle: true,
      platform: 'node',
      format: 'esm',
      external: SENTINEL_DISPLAY_EXTERNALS,
      write: false
    });
    const wind = source === 'wind' ? await readFile(path.join(PUBLIC, WIND_PATH)) : Buffer.alloc(0);
    const revision = hash(Buffer.concat([script, module.contents, wind]));
    const recordName = getDisplayRasterRecord(source);
    const recordPath = path.join(output, recordName);
    const names = Object.values(DISPLAY_RASTERS[source]);
    if (await validateRecord(recordPath, output, names, revision)) continue;

    console.log(`Preparing Gridlight display raster: ${source}.`);
    await mkdir(output, {recursive: true});
    const stage = await mkdtemp(path.join(publicDirectory, '../.gridlight-raster-'));
    const assets = {};
    try {
      const sourceModule = resolveSentinelDisplayImports(module.text);
      const producer = await import('data:text/javascript;base64,' + Buffer.from(sourceModule).toString('base64'));
      for (const [file, bytes] of Object.entries(await prepareSource(source, producer, wind))) {
        assets[file] = {bytes: bytes.length, sha256: hash(bytes)};
        await writeFile(path.join(stage, file), bytes);
      }
      await writeFile(path.join(stage, recordName), JSON.stringify({revision, assets}, null, 2) + '\n');
      for (const filename of names) await rename(path.join(stage, filename), path.join(output, filename));
      await rename(path.join(stage, recordName), recordPath);
    } finally {
      await rm(stage, {recursive: true, force: true});
    }
  }
}

/** Called after the client output is written, where public assets must be deployable. */
export async function verifyDisplayRasterOutput(clientDirectory) {
  const directory = path.join(clientDirectory, DISPLAY_RASTER_PATH);
  for (const [source, files] of Object.entries(DISPLAY_RASTERS)) {
    if (!await validateRecord(path.join(directory, getDisplayRasterRecord(source)), directory, Object.values(files))) {
      throw new Error(`Gridlight client output contains missing or corrupt display assets for ${source}: ${directory}`);
    }
  }
  for (const file of [WIND_PATH, 'data/helene-wind.bin']) {
    const expected = await readFile(path.join(PUBLIC, file));
    const actual = await readFile(path.join(clientDirectory, file));
    if (!actual.equals(expected)) throw new Error(`Gridlight client output contains corrupt ${file}`);
  }
}

async function prepareSource(source, producer, wind) {
  switch (source) {
    case 'reflectance': {
      const july = await producer.loadDeliveryReflectance('before');
      const cells = REFLECTANCE_WIDTH * REFLECTANCE_HEIGHT;
      return {
        [DISPLAY_RASTERS.reflectance.data]: gzipSync(asBytes(july)),
        [DISPLAY_RASTERS.reflectance.preview]: preview(REFLECTANCE_WIDTH, REFLECTANCE_HEIGHT, cell =>
          [2, 1, 0].map(band => Math.round(255 * Math.min(1, (july[band * cells + cell] / 3300) ** 0.55)))
        )
      };
    }
    case 'burnRatio':
      return {
        [DISPLAY_RASTERS.burnRatio.data]: gzipSync(asBytes(await producer.loadDeliveryReflectance('after')))
      };
    case 'focusedNir':
      return {[DISPLAY_RASTERS.focusedNir.data]: gzipSync(asBytes(await producer.loadDeliveryFocusedNir()))};
    case 'focusedNdvi': {
      const ndvi = await producer.loadDeliveryNdvi((completed, total) =>
        console.log(`Dixie 20 m NDVI: ${completed} of ${total} acquisitions.`), true);
      return {[DISPLAY_RASTERS.focusedNdvi.data]: gzipSync(ndvi)};
    }
    case 'ndvi': {
      const ndvi = await producer.loadDeliveryNdvi((completed, total) =>
        console.log(`Dixie NDVI: ${completed} of ${total} acquisitions.`));
      const july = 7 * NDVI_WIDTH * NDVI_HEIGHT;
      return {
        [DISPLAY_RASTERS.ndvi.data]: gzipSync(ndvi),
        [DISPLAY_RASTERS.ndvi.preview]: preview(NDVI_WIDTH, NDVI_HEIGHT, cell => {
          const encoded = ndvi[july + cell];
          if (!encoded) return [33, 40, 46];
          const vegetation = Math.max(0, encoded / 127.5 - 1);
          return [Math.round(153 - 108 * vegetation), Math.round(94 + 98 * vegetation), Math.round(52 + 30 * vegetation)];
        })
      };
    }
    case 'canyon':
      return {[DISPLAY_RASTERS.canyon.preview]: await prepareCanyonPreview(producer.loadElevationImage)};
    case 'worldcover':
      return {[DISPLAY_RASTERS.worldcover.data]: gzipSync(await producer.loadDeliveryWorldCover())};
    case 'wind':
      return {
        [DISPLAY_RASTERS.wind.preview]: preview(181, 153, cell => {
          const east = -36 + wind[cell * 2] * 81 / 255;
          const north = -36 + wind[cell * 2 + 1] * 77 / 255;
          const speed = Math.min(1, Math.hypot(east, north) / 45);
          return [Math.round(15 + speed * 221), Math.round(52 + speed * 136), Math.round(108 + speed * 7)];
        })
      };
  }
}

async function prepareCanyonPreview(loadElevationImage) {
  // Native image APIs are available in the browser. PNG decoding here is for the site preview.
  const previousBitmap = globalThis.createImageBitmap;
  const previousCanvas = globalThis.OffscreenCanvas;
  globalThis.createImageBitmap = async blob => ({...PNG.sync.read(Buffer.from(await blob.arrayBuffer())), close() {}});
  globalThis.OffscreenCanvas = class {
    getContext() {
      let data;
      return {drawImage(image) {data = image.data;}, getImageData() {return {data};}};
    }
  };
  try {
    const canyon = await loadElevationImage();
    const elevation = index =>
      canyon.pixels[index * 4] * 256 + canyon.pixels[index * 4 + 1] + canyon.pixels[index * 4 + 2] / 256 - 32768;
    return preview(canyon.width, canyon.height, cell => {
      const shade = Math.max(-32, Math.min(32, (elevation(cell) - elevation(Math.max(0, cell - 1))) * 0.6));
      const value = Math.max(0, Math.min(1, (elevation(cell) - 600) / 2100));
      return [Math.round(76 + value * 142 + shade), Math.round(46 + value * 142 + shade), Math.round(40 + value * 103 + shade)];
    });
  } finally {
    globalThis.createImageBitmap = previousBitmap;
    globalThis.OffscreenCanvas = previousCanvas;
  }
}

function asBytes(array) {
  return Buffer.from(array.buffer, array.byteOffset, array.byteLength);
}

async function validateRecord(recordPath, directory, names, revision) {
  try {
    const record = JSON.parse(await readFile(recordPath, 'utf8'));
    if (revision && record?.revision !== revision) return false;
    for (const name of names) {
      const bytes = await readFile(path.join(directory, name));
      const expected = record?.assets?.[name];
      if (!expected || bytes.length !== expected.bytes || hash(bytes) !== expected.sha256) return false;
    }
    return true;
  } catch (error) {
    if (error.code === 'ENOENT' || error instanceof SyntaxError) return false;
    throw error;
  }
}

function preview(sourceWidth, sourceHeight, getColor) {
  const width = Math.min(320, sourceWidth);
  const height = Math.round(sourceHeight * width / sourceWidth);
  const image = new PNG({width, height});
  for (let row = 0; row < height; row++) {
    const sourceRow = Math.floor((row + 0.5) * sourceHeight / height);
    for (let column = 0; column < width; column++) {
      const sourceColumn = Math.floor((column + 0.5) * sourceWidth / width);
      const cell = sourceRow * sourceWidth + sourceColumn;
      image.data.set([...getColor(cell), 255], (row * width + column) * 4);
    }
  }
  return PNG.sync.write(image);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  await prepareDisplayRasters(process.argv.length > 2 ? process.argv.slice(2) : undefined);
}
