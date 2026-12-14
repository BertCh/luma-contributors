// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {getVitestConfig} from '@vis.gl/dev-tools';
import {serveShowcaseFixtures} from './test/utils/vite-showcase-fixtures.mjs';
import {
  BENCHMARK_PATTERNS,
  BROWSER_TEST_PATTERNS,
  getOptInBrowserDefines,
  getOptInTestExclusions,
  getVerificationBrowserConfiguration,
  NODE_TEST_PATTERNS
} from './scripts/verification-policy.mjs';

const runtimeExclusions: string[] =
  process.env['LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS'] === 'true'
    ? []
    : Object.keys(
        JSON.parse(readFileSync(new URL('./test/spec-exclusions.json', import.meta.url), 'utf8'))
          .excludedFromRuns
      );

const excludePatterns = ['**/*.disabled.*', ...runtimeExclusions, ...getOptInTestExclusions()];

// Benchmarks stay out of correctness runs; LUMA_CONTRIBUTORS_BENCHMARKS=true runs only these.
const browserBenchmarkTestPatterns = BENCHMARK_PATTERNS;
const runBrowserBenchmarks = process.env['LUMA_CONTRIBUTORS_BENCHMARKS'] === 'true';

const browserExcludePatterns = [
  ...NODE_TEST_PATTERNS,
  ...browserBenchmarkTestPatterns,
  ...excludePatterns
];

const browserConfiguration = getVerificationBrowserConfiguration();

const browserProject = {
  plugins: [serveShowcaseFixtures()],
  resolve: {
    dedupe: ['@deck.gl/core', '@deck.gl/layers', '@deck.gl/react', 'react', 'react-dom']
  },
  define: getOptInBrowserDefines(),
  // Discover these entry points before the browser loads any test. Re-optimizing mid-run
  // can give the tests and their dependencies different Arrow, luma.gl and deck.gl class identities.
  optimizeDeps: {
    // Vitest scans the entire browser inventory even for a single spec. The website's
    // build plugin generates this virtual module, so it has no package to pre-bundle.
    exclude: ['virtual:catalog-summaries'],
    include: [
      // Worker-only imports need prebundling before the first GIS spec starts.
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
      '@deck.gl/core',
      '@deck.gl/layers',
      '@duckdb/duckdb-wasm',
      '@loaders.gl/core',
      '@loaders.gl/core/api',
      '@loaders.gl/core/arrow-geometry',
      '@loaders.gl/core/arrow-geometry/geometry-codecs',
      '@loaders.gl/core/geoarrow',
      '@loaders.gl/core/loader-utils',
      '@loaders.gl/core/schema',
      '@loaders.gl/core/schema-utils',
      '@loaders.gl/images/image',
      '@loaders.gl/mvt',
      '@loaders.gl/ogc/stac',
      '@loaders.gl/ogc/stac-loader',
      '@loaders.gl/pointclouds/las',
      '@loaders.gl/pointclouds/las/api',
      '@loaders.gl/pointclouds/las/bundled',
      '@loaders.gl/raster/geotiff/api',
      '@loaders.gl/raster/geotiff/lib/tiff/geotiff-source-adapter',
      '@loaders.gl/raster/geotiff/lib/tiff/tiff-source-decoder',
      '@loaders.gl/scene/gltf',
      '@loaders.gl/scene/gltf/mesh-arrow',
      '@loaders.gl/scene/obj',
      '@loaders.gl/tables/arrow',
      '@loaders.gl/tables/arrow/bundled',
      '@loaders.gl/tables/csv/bundled',
      '@loaders.gl/tables/csv/parser',
      '@loaders.gl/tables/geojson/parser',
      '@loaders.gl/tables/parquet',
      '@loaders.gl/tables/parquet/bundled',
      '@loaders.gl/tiles-3d/copc',
      '@loaders.gl/tiles-3d/copc/bundled',
      '@luma.gl/core',
      '@luma.gl/core/api',
      '@luma.gl/core/test-utils',
      '@luma.gl/core/webgl',
      '@luma.gl/core/webgl-constants',
      '@luma.gl/core/webgpu',
      '@luma.gl/engine',
      '@luma.gl/engine/arrow',
      '@luma.gl/engine/effects',
      '@luma.gl/engine/gltf',
      '@luma.gl/engine/models',
      '@luma.gl/engine/splats',
      '@luma.gl/engine/text',
      '@luma.gl/engine/text/experimental',
      '@luma.gl/engine/text/fonts',
      '@luma.gl/graph/api',
      '@luma.gl/graph/api/diagnostics',
      '@luma.gl/graph/arrow',
      '@luma.gl/graph/arrow/adapters',
      '@luma.gl/graph/experimental-simulation',
      '@luma.gl/graph/gpu-geospatial',
      '@luma.gl/graph/gpu-crossfilter',
      '@luma.gl/graph/gpu-dataframe',
      '@luma.gl/graph/gpu-dggs',
      '@luma.gl/graph/gpu-geometry',
      '@luma.gl/graph/gpu-graph-algorithms',
      '@luma.gl/graph/gpu-parse',
      '@luma.gl/graph/gpu-physics',
      '@luma.gl/graph/gpu-pointcloud',
      '@luma.gl/graph/gpu-project',
      '@luma.gl/graph/gpu-project-crs',
      '@luma.gl/graph/gpu-primitives',
      '@luma.gl/graph/gpu-raster',
      '@luma.gl/graph/gpu-scene',
      '@luma.gl/graph/gpu-sfm',
      '@luma.gl/graph/gpu-spatial-index',
      '@luma.gl/graph/gpu-sql',
      '@luma.gl/graph/gpu-vector-search',
      '@luma.gl/graph/gpu-volume',
      '@luma.gl/shaders',
      '@luma.gl/shaders/wgsl',
      '@math.gl/core/arrow',
      '@math.gl/core/matrix',
      '@math.gl/core/twkb',
      '@math.gl/core/types',
      '@math.gl/dggs/s2',
      '@math.gl/geometry/polygon',
      '@math.gl/geospatial/crs',
      '@math.gl/geospatial/ellipsoid',
      '@math.gl/geospatial/geodesics',
      '@math.gl/geospatial/geographic-cuts',
      '@math.gl/geospatial/projection',
      '@math.gl/geospatial/web-mercator',
      '@tanstack/react-router',
      '@turf/boolean-point-in-polygon',
      '@turf/meta',
      'a5-js',
      'apache-arrow',
      'cdt2d',
      'd3-scale',
      'earcut',
      'h3-js',
      'kdbush',
      'katex',
      'maplibre-gl',
      'markdown-it',
      'parquet-wasm/esm',
      'proj4',
      'react',
      'react-dom',
      'react-dom/client',
      'react/jsx-dev-runtime',
      'typescript',
      'wgsl_reflect'
    ]
  },
  test: {
    environment: 'node',
    // Concurrent pages contend for one GPU; match CI locally.
    fileParallelism: false,
    setupFiles: [
      './test/utils/browser-process-shim.mjs',
      './test/utils/verification-opt-in-env.mjs'
    ],
    include: runBrowserBenchmarks ? browserBenchmarkTestPatterns : BROWSER_TEST_PATTERNS,
    exclude: runBrowserBenchmarks ? excludePatterns : browserExcludePatterns
  }
};

// A committed or local `.only` must not suppress sibling cases while the run exits 0 (TOOL-111):
// Vitest otherwise allows focus whenever CI is unset. `--allowOnly` still opts in for one run.
const headlessProject = {
  ...browserProject,
  test: {...browserProject.test, allowOnly: false}
};

export default getVitestConfig({
  tsconfigProjects: [fileURLToPath(new URL('./tsconfig.test.json', import.meta.url))],
  excludePatterns,
  launchOptions: {
    channel: browserConfiguration.channel,
    args: browserConfiguration.launchArguments
  },
  projects: {
    node: {
      test: {
        browser: {enabled: false},
        pool: 'threads',
        maxWorkers: 1,
        isolate: false,
        allowOnly: false,
        include: NODE_TEST_PATTERNS,
        exclude: excludePatterns
      }
    },
    browser: browserProject,
    headless: headlessProject
  },
  coverage: {
    provider: 'istanbul',
    include: ['modules/**/src/**/*.{js,ts,tsx}'],
    exclude: ['**/*.d.ts', '**/{dist,node_modules}/**', 'modules/**/test/**']
  }
});
