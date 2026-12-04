// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createServer} from 'vite';
import {expect, test} from 'vitest';
import {catalogPlugin} from '../../../../website/build/catalog-plugin';
import {listRuns} from '../../../../website/scripts/run-verification-inventory.mjs';
import {getCatalogDataTypes} from '../../../../website/src/catalog/analysis-metadata';
import {listCatalogPagePaths} from '../../../../website/src/catalog/routes';
import type {CatalogEntry} from '../../../../website/src/catalog/schema';
import {
  getRunGroup,
  getRunParameters,
  getRunScene
} from '../../../../website/src/gpu/runs/registry';

const ENTRY_ID = 'geoparquet-table';
const ENTRY_GROUP = 'dataframe-pointcloud-records';
const ENTRY_PATH = '/fn/geoparquet-table';
const websiteDirectory = fileURLToPath(new URL('../../../../website/', import.meta.url));
const catalogEntries = Object.values(
  import.meta.glob<CatalogEntry[]>('../../../../website/src/catalog/entries/*.ts', {
    eager: true,
    import: 'entries'
  })
).flat();

test('the GeoParquet table has one authored entry and one prerender path', () => {
  const matches = catalogEntries.filter(entry => entry.id === ENTRY_ID);
  expect(matches).toHaveLength(1);
  expect(listCatalogPagePaths().filter(path => path === ENTRY_PATH)).toEqual([ENTRY_PATH]);
  expect(matches[0].dataTypes).toEqual(getCatalogDataTypes(matches[0]));
});

test('the production catalog summary resolves the GeoParquet page and its registered run', async () => {
  const server = await createServer({
    configFile: false,
    root: websiteDirectory,
    logLevel: 'silent',
    appType: 'custom',
    optimizeDeps: {noDiscovery: true, include: []},
    plugins: [catalogPlugin({entriesDirectory: join(websiteDirectory, 'src/catalog/entries')})],
    server: {
      middlewareMode: true,
      watch: null,
      hmr: false,
      ws: false,
      preTransformRequests: false,
      fs: {allow: [join(websiteDirectory, '..')]}
    }
  });
  let entry: CatalogEntry | undefined;
  try {
    // This is the loader the function route calls before it can render the page.
    const {loadEntry} = (await server.ssrLoadModule('/src/catalog/index.ts')) as {
      loadEntry(id: string): Promise<CatalogEntry | undefined>;
    };
    entry = await loadEntry(ENTRY_ID);
  } finally {
    await server.close();
  }
  if (!entry) throw new Error(`The production catalog did not resolve ${ENTRY_PATH}`);
  expect(entry).toMatchObject({
    symbol: 'GPUGeoParquetTable',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    kind: 'class',
    reference: 'api/geospatial'
  });
  expect(entry.params.map(({name, required}) => [name, Boolean(required)])).toEqual([
    ['pageBatch', true],
    ['nativeOffsetIndex', false],
    ['inputBuffer', true],
    ['geo', true],
    ['geometryColumn', false],
    ['rowCount', true],
    ['output', true]
  ]);
  expect(entry.outputs.map(({name}) => name)).toEqual([
    'geometry',
    'validity',
    'sourceFeatureRows',
    'attributes',
    'status'
  ]);

  const inventory = await listRuns();
  expect(inventory.filter(({id}) => id === entry.id)).toEqual([{id: ENTRY_ID, group: ENTRY_GROUP}]);
  expect(getRunGroup(entry.id)).toBe(ENTRY_GROUP);
  expect(getRunScene(entry.id)).toEqual(expect.any(Function));
  expect(getRunParameters(entry.id)).toEqual([
    {
      id: 'geometryColumn',
      label: 'geometryColumn',
      options: ['observed', 'aligned'],
      min: 0,
      max: 1,
      step: 1,
      default: 0
    },
    {id: 'rowCount', label: 'rowCount', min: 16, max: 64, step: 8, default: 40}
  ]);
}, 30000);

test('the catalog documents WKB capacity and the live point range', () => {
  const entry = catalogEntries.find(({id}) => id === ENTRY_ID);
  expect(entry?.example).toContain('// WKB point example.');
  expect(entry?.example).toContain(
    "sums page.values.decodedByteLength over the selected column's pages"
  );
  expect(entry?.example).toContain(
    'Math.max(1, Math.floor(decodedWkbBytes / 16)) float32x2 slots in positionCapacity'
  );
  expect(entry?.interpretation?.summary).toContain(
    'only in `[0, status.vertexCount)`, even when `status.complete` is 1'
  );
});

test('the catalog distinguishes native group failure from WKB row rejection', () => {
  const entry = catalogEntries.find(({id}) => id === ENTRY_ID);
  const cautions = entry?.interpretation?.cautions;
  expect(cautions).toContainEqual({
    text: expect.stringContaining(
      'A native layout failure or a single rejected native feature suppresses all geometry and clears every geometry validity word in the group.'
    )
  });
  expect(cautions).toContainEqual({
    text: expect.stringContaining('WKB preserves accepted rows when another row is rejected.')
  });
  expect(entry?.outputs.find(({name}) => name === 'validity')?.description).toContain(
    'One for published geometry'
  );
});

test('the catalog explains the native footer check and indexed leaf boundaries', () => {
  const entry = catalogEntries.find(({id}) => id === ENTRY_ID);
  expect(entry?.params.find(({name}) => name === 'nativeOffsetIndex')).toMatchObject({
    type: 'Readonly<{x: boolean; y: boolean}>',
    default: 'Both false'
  });
  const nativeGuidance = entry?.interpretation?.cautions
    .map(caution => (typeof caution === 'string' ? caution : caution.text))
    .join(' ');
  expect(nativeGuidance).toContain('verify the original Parquet footer schema before construction');
  expect(nativeGuidance).toContain('Only the geometry root may be optional');
  expect(nativeGuidance).toContain(
    'canonical LIST nesting where applicable and required DOUBLE leaves'
  );
  expect(nativeGuidance).toContain('frameGeoParquetFile checks the footer schema');
  expect(nativeGuidance).toContain('Forward rowGroup.nativeOffsetIndex');
  expect(nativeGuidance).toContain('set each flag to true if its leaf has an offset index');
  expect(nativeGuidance).toContain('Omit the prop only when neither leaf is indexed');
  expect(nativeGuidance).toContain(
    'V2 pages and offset-indexed V1 pages must start at a feature boundary'
  );
  expect(nativeGuidance).toContain(
    'An unindexed V1 page may continue a feature from a preceding V1 page'
  );
});
