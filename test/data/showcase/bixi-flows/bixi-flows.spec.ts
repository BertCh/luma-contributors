// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {deepStrictEqual, equal, rejects} from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {
  access,
  copyFile,
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rename,
  rm,
  writeFile
} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {promisify} from 'node:util';
import {chromium, type Page} from 'playwright';
import {build, createServer, loadConfigFromFile, preview} from 'vite';
import {prepareShowcaseBixiFlows} from '../../../../scripts/data-cache/fetch-data.mjs';
import {getPlaywrightLaunchOptions} from '../../../../scripts/playwright/get-playwright-launch-options.mjs';

type SampleRows = Record<string, Record<string, number | string>>;
type Fingerprint = {bytes: number; sha256: string};
const SHOWCASE = fileURLToPath(
  new URL('../../../../examples/deck/spatial-analysis-showcase/', import.meta.url)
);
const FETCH_DATA = fileURLToPath(
  new URL('../../../../scripts/data-cache/fetch-data.mjs', import.meta.url)
);
const run = promisify(execFile);

async function verifyBixiDelivery(page: Page, base: string) {
  const sample = JSON.parse(
    await readFile(new URL('./august-2024-sample.json', import.meta.url), 'utf8')
  );
  const lockPath = new URL('../../../../scripts/data-cache/data-lock.json', import.meta.url);
  const expectedFiles = JSON.parse(await readFile(lockPath, 'utf8')).showcase['bixi-flows'];
  const manifestUrl = new URL('data/bixi-flows/manifest.json', base).href;
  const navigation = await page.goto(manifestUrl);
  equal(navigation?.status(), 200);

  const observed = await page.evaluate(
    async ({manifestUrl, stationIds, propertyKeys, columns}) => {
      async function readResponse(url: string) {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
        const bytes = await response.arrayBuffer();
        const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
        const sha256 = Array.from(digest, value => value.toString(16).padStart(2, '0')).join('');
        return {bytes, fingerprint: {bytes: bytes.byteLength, sha256}};
      }

      const manifestFile = await readResponse(manifestUrl);
      const manifest = JSON.parse(new TextDecoder().decode(manifestFile.bytes));
      const fingerprints: Record<string, Fingerprint> = {'manifest.json': manifestFile.fingerprint};
      const decoded: SampleRows = {};
      for (const [name, indices] of Object.entries(columns)) {
        const {dtype, file}: {dtype: string; file: string} = manifest.columns[name];
        const column = await readResponse(new URL(file, manifestUrl).href);
        fingerprints[file] = column.fingerprint;
        const bytes = new DataView(column.bytes);
        const readers: Partial<Record<string, (index: number) => number | string>> = {
          uint8: (index: number) => bytes.getUint8(index),
          uint16: (index: number) => bytes.getUint16(index * 2, true),
          uint32: (index: number) => bytes.getUint32(index * 4, true),
          float32: (index: number) =>
            bytes
              .getUint32(index * 4, true)
              .toString(16)
              .padStart(8, '0')
        };
        const readValue = readers[dtype];
        if (!readValue) throw new Error(`${name}: unexpected column type ${dtype}`);
        decoded[name] = Object.fromEntries(indices.map(index => [index, readValue(Number(index))]));
      }
      return {
        fingerprints,
        fixture: {
          attribution: manifest.attribution,
          license: manifest.license,
          stationNames: Object.fromEntries(
            stationIds.map(id => [id, manifest.properties.stationNames[id]])
          ),
          properties: Object.fromEntries(propertyKeys.map(key => [key, manifest.properties[key]])),
          columns: decoded
        }
      };
    },
    {
      manifestUrl,
      stationIds: Object.keys(sample.stationNames),
      propertyKeys: Object.keys(sample.properties),
      columns: Object.fromEntries(
        Object.entries(sample.columns as SampleRows).map(([name, values]) => [
          name,
          Object.keys(values)
        ])
      )
    }
  );

  deepStrictEqual(observed.fixture, sample);
  deepStrictEqual(observed.fingerprints, expectedFiles);
}

async function getShowcaseConfig(command: 'serve' | 'build', publicDir: string) {
  const mode = command === 'serve' ? 'development' : 'production';
  const loaded = await loadConfigFromFile({command, mode}, join(SHOWCASE, 'vite.config.ts'));
  if (!loaded) throw new Error('Could not load the showcase Vite config');
  // Only the unrelated raster preparation is excluded. BIXI must come from the project's config.
  const plugins = loaded.config.plugins?.filter(
    plugin =>
      !(
        plugin &&
        typeof plugin === 'object' &&
        'name' in plugin &&
        plugin.name === 'showcase-display-delivery'
      )
  );
  return {...loaded.config, plugins, configFile: false as const, root: SHOWCASE, mode, publicDir};
}

test('Chromium verifies prepared BIXI in Vite development and a clean Pages build', async context => {
  const directory = await mkdtemp(join(tmpdir(), 'bixi-delivery-spec-'));
  const publicDir = join(directory, 'public');
  const data = join(publicDir, 'data', 'bixi-flows');
  const outDir = join(directory, 'dist');
  const cacheRoot = join(directory, 'cache');
  const publishedDirectory = join(directory, 'legacy-public');
  const preparedDirectory = join(cacheRoot, 'showcase', 'bixi-flows');
  const manifestPath = join(SHOWCASE, 'public/data/bixi-flows/manifest.json');
  const previousCacheRoot = process.env['LUMA_CONTRIBUTORS_DATA_CACHE'];
  const previousSkipPreparation = process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'];
  const previousArchive = process.env['SHOWCASE_BIXI_ARCHIVE'];

  try {
    const {columns} = await prepareShowcaseBixiFlows();
    await mkdir(data, {recursive: true});
    await copyFile(manifestPath, join(data, 'manifest.json'));
    deepStrictEqual(await readdir(data), ['manifest.json']);
    // Keep subsequent checks offline and give a forced refresh a deterministic build failure.
    process.env['SHOWCASE_BIXI_ARCHIVE'] = join(directory, 'unavailable.zip');
    await context.test(
      'a cold cache seeds offline from the complete, verified public table',
      async () => {
        await mkdir(publishedDirectory);
        await copyFile(manifestPath, join(publishedDirectory, 'manifest.json'));
        for (const [filename, bytes] of columns) {
          await writeFile(join(publishedDirectory, filename), bytes);
        }
        const counts = columns.get('count.bin');
        if (!counts) throw new Error('BIXI fixture lacks count.bin');
        const corrupt = Buffer.from(counts);
        corrupt[0] ^= 1;
        const publicCounts = join(publishedDirectory, 'count.bin');
        const options = {cacheRoot, publishedDirectory, allowProvider: false};

        await writeFile(publicCounts, corrupt);
        await rejects(prepareShowcaseBixiFlows(options), /no verified local data/);
        await rejects(access(preparedDirectory), {code: 'ENOENT'});

        await writeFile(publicCounts, counts);
        const seeded = await prepareShowcaseBixiFlows(options);
        deepStrictEqual(seeded.columns, columns);
        deepStrictEqual(await readFile(join(preparedDirectory, 'count.bin')), counts);

        await rejects(
          run(process.execPath, [FETCH_DATA, '--refresh', 'bixi-flows'], {
            env: {...process.env, LUMA_CONTRIBUTORS_DATA_CACHE: cacheRoot}
          }),
          /bixi-flows: build failed .*builder failed.*\n[\s\S]*unavailable\.zip/
        );
        deepStrictEqual(await readFile(join(preparedDirectory, 'count.bin')), counts);
      }
    );

    await context.test(
      'fixture-only development serves the showcase without a BIXI cache',
      async () => {
        const emptyCache = join(directory, 'fixture-only-cache');
        process.env['LUMA_CONTRIBUTORS_DATA_CACHE'] = emptyCache;
        process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'] = '1';
        const config = await getShowcaseConfig('serve', publicDir);
        const server = await createServer({
          ...config,
          base: '/',
          cacheDir: join(directory, 'fixture-only-vite-cache'),
          server: {host: '127.0.0.1', port: 0, open: false}
        });
        try {
          await server.listen();
          const base = server.resolvedUrls?.local[0] ?? server.resolvedUrls?.network[0];
          if (!base) throw new Error('Showcase fixture server did not publish a URL');
          const index = await fetch(base);
          equal(index.status, 200);
          await index.text();
          await rejects(access(emptyCache), {code: 'ENOENT'});

          const unavailable = await fetch(new URL('data/bixi-flows/count.bin', base));
          equal(unavailable.status, 503);
          equal((await unavailable.text()).includes('no verified local data'), true);
          await rejects(access(join(emptyCache, 'showcase', 'bixi-flows')), {code: 'ENOENT'});
        } finally {
          await server.close();
        }
      }
    );

    process.env['LUMA_CONTRIBUTORS_DATA_CACHE'] = cacheRoot;
    delete process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'];
    const browser = await chromium.launch(getPlaywrightLaunchOptions({headless: true}));
    try {
      await context.test('development middleware serves the prepared columns', async () => {
        const config = await getShowcaseConfig('serve', publicDir);
        const server = await createServer({
          ...config,
          base: '/',
          cacheDir: join(directory, 'vite-cache'),
          server: {host: '127.0.0.1', port: 0, open: false}
        });
        try {
          await server.listen();
          const base = server.resolvedUrls?.local[0] ?? server.resolvedUrls?.network[0];
          if (!base) throw new Error('Showcase dev server did not publish a URL');
          const prepared = await fetch(new URL('data/bixi-flows/count.bin', base), {
            method: 'HEAD'
          });
          equal(prepared.status, 200);
          const page = await browser.newPage();
          const movedCache = `${preparedDirectory}.refreshing`;
          try {
            // Reproduce the refresh window in which the active generation is being replaced.
            await rename(preparedDirectory, movedCache);
            try {
              await verifyBixiDelivery(page, base);
            } finally {
              await rename(movedCache, preparedDirectory);
            }
          } finally {
            await page.close();
          }
        } finally {
          await server.close();
        }
      });

      await context.test('a fresh Pages bundle emits the prepared columns', async () => {
        const config = await getShowcaseConfig('build', publicDir);
        const basePath = '/luma.gl/';
        await build({...config, base: basePath, build: {...config.build, outDir}});
        const server = await preview({
          configFile: false,
          root: SHOWCASE,
          base: basePath,
          build: {outDir},
          preview: {host: '127.0.0.1', port: 0, open: false}
        });
        try {
          const base = server.resolvedUrls?.local[0] ?? server.resolvedUrls?.network[0];
          if (!base) throw new Error('Showcase preview did not publish a URL');
          const page = await browser.newPage();
          try {
            await verifyBixiDelivery(page, base);
          } finally {
            await page.close();
          }
        } finally {
          await server.close();
        }
      });
    } finally {
      await browser.close();
    }
  } finally {
    if (previousCacheRoot === undefined) delete process.env['LUMA_CONTRIBUTORS_DATA_CACHE'];
    else process.env['LUMA_CONTRIBUTORS_DATA_CACHE'] = previousCacheRoot;
    if (previousSkipPreparation === undefined)
      delete process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'];
    else process.env['SHOWCASE_SKIP_DISPLAY_PREPARATION'] = previousSkipPreparation;
    if (previousArchive === undefined) delete process.env['SHOWCASE_BIXI_ARCHIVE'];
    else process.env['SHOWCASE_BIXI_ARCHIVE'] = previousArchive;
    await rm(directory, {recursive: true, force: true});
  }
});
