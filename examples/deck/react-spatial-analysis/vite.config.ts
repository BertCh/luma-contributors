// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createExampleViteConfig} from '../../vite.config.shared.ts';
import {fileURLToPath} from 'node:url';
import {demoDataPlugin} from '../../../website/build/demo-data-plugin.ts';
import {liveRunsPlugin} from './vite-live-runs.ts';
import {localAssistantPlugin} from './vite-local-assistant.ts';

const website = new URL('../../../website/', import.meta.url);

export default createExampleViteConfig({
  config: {
    base: './',
    worker: {format: 'es'},
    publicDir: fileURLToPath(new URL('public', website)),
    plugins: [
      localAssistantPlugin(),
      liveRunsPlugin(),
      demoDataPlugin(fileURLToPath(new URL('src/gpu', website))),
      {
        name: 'watch-react-workspace',
        configureServer(server) {
          server.watcher.add(fileURLToPath(new URL('../../../modules/react/src', import.meta.url)));
        }
      }
    ],
    oxc: {jsx: {runtime: 'automatic'}},
    server: {open: false},
    resolve: {dedupe: ['react', 'react-dom', '@deck.gl/core', '@deck.gl/react', '@luma.gl/core']},
    // Prebundle lazy map and worker imports so the first analysis cannot reload the project.
    optimizeDeps: {
      include: [
        '@loaders.gl/tables/csv/bundled',
        '@loaders.gl/tables/csv/parser',
        '@loaders.gl/core/schema',
        '@turf/boolean-point-in-polygon',
        '@turf/meta',
        'h3-js',
        'kdbush',
        '@loaders.gl/core/geoarrow',
        '@luma.gl/graph/api/diagnostics',
        '@luma.gl/graph/arrow',
        '@luma.gl/graph/arrow/adapters',
        '@luma.gl/graph/gpu-dggs',
        '@luma.gl/graph/gpu-geospatial',
        '@luma.gl/graph/gpu-graph-algorithms',
        '@luma.gl/graph/gpu-project',
        '@luma.gl/graph/gpu-raster',
        '@luma.gl/graph/gpu-scene',
        '@luma.gl/graph/gpu-spatial-index',
        '@luma.gl/shaders',
        '@luma.gl/shaders/wgsl',
        '@math.gl/core/matrix',
        '@math.gl/geospatial/geodesics',
        '@loaders.gl/core/arrow-geometry/geojson-table',
        '@loaders.gl/core/wkt',
        '@loaders.gl/pointclouds/las/parser',
        '@loaders.gl/pointclouds/pcd/parser',
        '@loaders.gl/pointclouds/ply/parser',
        '@loaders.gl/raster/geotiff/raster-parser',
        '@loaders.gl/tables/arrow/parser',
        '@loaders.gl/tables/json/ndjson-parser',
        '@math.gl/sql/arrow',
        '@math.gl/sql/math-functions',
        '@math.gl/sql/parser',
        '@math.gl/sql/query',
        '@turf/buffer',
        'jsts',
        '@loaders.gl/tables/parquet/bundled',
        '@math.gl/geospatial/crs',
        '@math.gl/geospatial/projection'
      ],
      exclude: ['@luma-contributors/react']
    }
  }
});
