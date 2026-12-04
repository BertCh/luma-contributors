// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {tanstackStart} from '@tanstack/react-start/plugin/vite';
import react from '@vitejs/plugin-react';
import {defineConfig} from 'vite';
import {displayRasterPlugin} from './build/display-raster-plugin';
import {demoDataPlugin} from './build/demo-data-plugin';
import {catalogPlugin} from './build/catalog-plugin';
import {
  listDocPagePaths,
  listLensRecordingPagePaths,
  markdownPlugin
} from './build/markdown-plugin';
import {listCatalogPagePaths} from './src/catalog/routes';
import {TOPIC_SLUGS} from './src/components/meta/topic-slugs';

const websiteDirectory = path.dirname(fileURLToPath(import.meta.url));
const repositoryDirectory = path.resolve(websiteDirectory, '..');
const docsDirectory = path.join(repositoryDirectory, 'docs');

// Every route is prerendered to static HTML. Docs pages are listed explicitly so that pages
// reachable only by client-side navigation still get an HTML file.
const pages = [
  '/',
  '/demo-data',
  '/docs',
  ...listDocPagePaths(docsDirectory),
  ...listCatalogPagePaths(),
  ...(await listLensRecordingPagePaths()),
  '/how-it-works',
  ...TOPIC_SLUGS.map(slug => `/how-it-works/${slug}`)
].map(pagePath => ({path: pagePath}));

// The path the site is served from, with leading and trailing slash. GitHub Pages serves a
// project site under `/<repository>/`; the deploy workflow sets SITE_BASE_PATH to that.
const basePath = process.env.SITE_BASE_PATH || '/';

// Opt-in (GRIDLIGHT_ANALYSIS_SOURCES=1): resolve @luma-contributors/analysis entry points to the
// package sources instead of its built dist, to preview contributors before `yarn build`.
const ANALYSIS_ENTRY_DIRECTORIES: Record<string, string> = {
  catalog: 'gpu-spatial-analysis/ontology',
  'computation-record': 'computation-record',
  'gpu-spatial-analysis': 'gpu-spatial-analysis',
  'gpu-network': 'gpu-network',
  'gpu-terrain': 'gpu-terrain',
  'dataframe-analysis': 'dataframe-analysis',
  'raster-analysis': 'raster-analysis',
  'pointcloud-analysis': 'pointcloud-analysis',
  'splat-analysis': 'splat-analysis',
  'geospatial-analysis': 'geospatial-analysis',
  'analysis-core': 'analysis-core',
  'testing/inverse-problem': 'testing/inverse-problem'
};
const analysisSourceDirectory = path.join(repositoryDirectory, 'modules/analysis/src');
const analysisSourceAliases =
  process.env.GRIDLIGHT_ANALYSIS_SOURCES === '1'
    ? [
        ...Object.entries(ANALYSIS_ENTRY_DIRECTORIES).map(([entry, directory]) => ({
          find: `@luma-contributors/analysis/${entry}`,
          replacement: path.join(analysisSourceDirectory, directory, 'index.ts')
        })),
        {
          find: /^@luma-contributors\/analysis$/,
          replacement: path.join(analysisSourceDirectory, 'index.ts')
        }
      ]
    : [];

export default defineConfig({
  root: websiteDirectory,
  base: basePath,
  resolve: {alias: analysisSourceAliases},
  server: {
    port: 3000,
    fs: {allow: [repositoryDirectory]}
  },
  plugins: [
    displayRasterPlugin(),
    markdownPlugin({docsDirectory}),
    demoDataPlugin(path.join(websiteDirectory, 'src/gpu')),
    catalogPlugin({entriesDirectory: path.join(websiteDirectory, 'src/catalog/entries')}),
    tanstackStart({
      // The preview server occasionally drops a connection under one request per core; bounded
      // concurrency and retries keep one dropped request from failing the whole build.
      prerender: {
        enabled: true,
        crawlLinks: false,
        failOnError: true,
        concurrency: 4,
        retryCount: 3,
        retryDelay: 2000
      },
      pages
    }),
    react()
  ]
});
