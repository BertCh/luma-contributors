// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {readFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {PNG} from 'pngjs';

const EXAMPLE_DATA = fileURLToPath(
  new URL('../../examples/deck/spatial-analysis-showcase/public/data/', import.meta.url)
);
const FIXTURE_DATA = fileURLToPath(new URL('../data/showcase/', import.meta.url));
const LOCK = JSON.parse(
  readFileSync(new URL('../../scripts/data-cache/data-lock.json', import.meta.url), 'utf8')
);

export function isManagedShowcaseDataset(datasetId) {
  return Object.hasOwn(LOCK.showcase, datasetId);
}

export function getShowcaseFixtureFileLock(datasetId, file) {
  if (LOCK.testFixtures.includes(datasetId) && Object.hasOwn(LOCK.showcase[datasetId], file)) {
    return LOCK.showcase[datasetId][file];
  }
  return undefined;
}

export function resolveShowcaseDataPath(datasetId, file) {
  if (!isManagedShowcaseDataset(datasetId)) return join(EXAMPLE_DATA, datasetId, file);
  if (!LOCK.testFixtures.includes(datasetId)) {
    throw new Error(`Showcase dataset ${datasetId} is live-only and has no offline test fixture`);
  }
  if (file === 'manifest.json') return join(EXAMPLE_DATA, datasetId, file);
  if (!getShowcaseFixtureFileLock(datasetId, file)) {
    throw new Error(`Unknown showcase test fixture ${datasetId}/${file}`);
  }
  return join(FIXTURE_DATA, datasetId, file);
}

export function hashShowcasePng(bytes) {
  const {width, height, alpha, data} = PNG.sync.read(bytes);
  const digest = createHash('sha256').update(`${width} ${height} ${alpha ? 'RGBA' : 'RGB'}\n`);
  if (alpha) return digest.update(data).digest('hex');
  const rgb = new Uint8Array(width * height * 3);
  for (let offset = 0, destination = 0; offset < data.length; offset += 4, destination += 3) {
    rgb[destination] = data[offset];
    rgb[destination + 1] = data[offset + 1];
    rgb[destination + 2] = data[offset + 2];
  }
  return digest.update(rgb).digest('hex');
}

/** Serve the authoritative test geometry with its frozen files, including through the catalog. */
export async function readShowcaseFixtureResponse(datasetId, file) {
  const bytes = await readFile(resolveShowcaseDataPath(datasetId, file));
  if (file === 'manifest.json') {
    const manifest = JSON.parse(bytes.toString('utf8'));
    delete manifest.remote;
    return {contentType: 'application/json', body: JSON.stringify(manifest)};
  }
  const contentType = file.endsWith('.png')
    ? 'image/png'
    : file.endsWith('.json')
      ? 'application/json'
      : 'application/octet-stream';
  return {contentType, body: bytes};
}

/** Isolate the selected scene inputs when a standalone Playwright check targets a site or a preview. */
export async function routeShowcaseFixtures(page, baseUrl, datasetIds) {
  const origin = new URL(baseUrl).origin;
  const selected = new Set(datasetIds);
  function matchFixture(url) {
    if (url.origin !== origin) return null;
    const match = /\/data\/([^/]+)\/([^/]+)$/.exec(url.pathname);
    return match && selected.has(match[1]) ? match : null;
  }
  await page.route(
    url => Boolean(matchFixture(url)),
    async route => {
      const [, datasetId, file] = matchFixture(new URL(route.request().url()));
      await route.fulfill(await readShowcaseFixtureResponse(datasetId, file));
    }
  );
}
