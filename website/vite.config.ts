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

export default defineConfig({
  root: websiteDirectory,
  base: basePath,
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
      prerender: {enabled: true, crawlLinks: false, failOnError: true},
      pages
    }),
    react()
  ]
});
