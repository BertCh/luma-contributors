// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {getVitestConfig} from '@vis.gl/dev-tools';
import {
  createKeplerComputeDeckCompatPlugin,
  createKeplerComputeFilterPlugin
} from './examples/deck/kepler-compute/kepler-compute-transform';
import {serveShowcaseFixtures} from './test/utils/vite-showcase-fixtures.mjs';
import {
  BENCHMARK_PATTERNS,
  getOptInBrowserDefines,
  getOptInTestExclusions,
  getVerificationBrowserConfiguration
} from './scripts/verification-policy.mjs';

// Kepler specs that exercise examples/deck/kepler-compute run against the example sources in
// place. Those whose imports reach deck.gl, other undeclared packages or luma.gl APIs that are
// not published stay out of the runs; the JSON gives each one's reason.
// LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS=true lifts the exclusion so the listed specs can be
// retried (for example after an example change) without editing the JSON.
const keplerComputeExampleSpecs: string[] =
  process.env['LUMA_CONTRIBUTORS_RUN_EXCLUDED_SPECS'] === 'true'
    ? []
    : Object.keys(
        JSON.parse(
          readFileSync(new URL('./test/kepler-compute-example-specs.json', import.meta.url), 'utf8')
        ).excludedFromRuns
      );

const excludePatterns = [
  '**/*.disabled.*',
  ...keplerComputeExampleSpecs,
  ...getOptInTestExclusions()
];

// Benchmarks stay out of correctness runs; LUMA_CONTRIBUTORS_BENCHMARKS=true runs only these.
const browserBenchmarkTestPatterns = BENCHMARK_PATTERNS;
const runBrowserBenchmarks = process.env['LUMA_CONTRIBUTORS_BENCHMARKS'] === 'true';

const browserExcludePatterns = [
  'modules/**/*.node.spec.{ts,js}',
  ...browserBenchmarkTestPatterns,
  ...excludePatterns
];

const browserConfiguration = getVerificationBrowserConfiguration();

// The showcase example pins its own Deck (9.4) while Kepler uses the root Deck 10 prerelease.
// Deck stays pre-bundled once (the root copy); imports made from showcase sources resolve to the
// showcase's own copy instead, so each importer gets the version its package declares.
const showcaseDirectory = fileURLToPath(
  new URL('./examples/deck/spatial-analysis-showcase/', import.meta.url)
);
function resolveShowcaseDeck() {
  return {
    name: 'resolve-showcase-deck',
    enforce: 'pre' as const,
    resolveId(source: string, importer?: string) {
      if (!importer?.startsWith(showcaseDirectory)) return null;
      if (source !== '@deck.gl/core' && source !== '@deck.gl/layers') return null;
      // A file path, not a bare ID: Vite would map the bare ID to the root pre-bundled copy.
      return `${showcaseDirectory}node_modules/${source}/dist/index.js`;
    }
  };
}

// Kepler's legacy `@luma.gl/shadertools` imports map onto luma.gl 10 `@luma.gl/shaders`, but the
// showcase's own Deck 9.4 needs the installed luma.gl 9 shadertools (`getDefaultShaderAssembler`).
// An alias cannot tell the importers apart, so resolve here.
const legacyShadertools = fileURLToPath(
  new URL('./node_modules/@luma.gl/shadertools/dist/index.js', import.meta.url)
);
function resolveShadertools() {
  return {
    name: 'resolve-shadertools',
    enforce: 'pre' as const,
    resolveId(
      this: {resolve(source: string, importer?: string, options?: object): Promise<unknown>},
      source: string,
      importer?: string
    ) {
      if (source !== '@luma.gl/shadertools') return null;
      if (importer?.startsWith(showcaseDirectory)) return legacyShadertools;
      return this.resolve('@luma.gl/shaders', importer, {skipSelf: true});
    }
  };
}

// Root math.gl 5 has no "." export (its matrix API lives in `@math.gl/core/matrix`), while Kepler's
// legacy imports use the bare math.gl 4 root. Serve only the bare imports that cannot resolve
// from the importer; copies with their own nested math.gl 4 keep it.
function resolveBareMathCore() {
  return {
    name: 'resolve-bare-math-core',
    enforce: 'pre' as const,
    async resolveId(
      this: {resolve(source: string, importer?: string, options?: object): Promise<unknown>},
      source: string,
      importer?: string
    ) {
      if (source !== '@math.gl/core' || !importer) return null;
      try {
        if (await this.resolve(source, importer, {skipSelf: true})) return null;
      } catch {
        // Fall through to the matrix entry.
      }
      return this.resolve('@math.gl/core/matrix', rootImporter, {skipSelf: true});
    }
  };
}
const rootImporter = fileURLToPath(new URL('./package.json', import.meta.url));

const browserProject = {
  plugins: [
    serveShowcaseFixtures(),
    resolveShowcaseDeck(),
    resolveShadertools(),
    resolveBareMathCore(),
    createKeplerComputeFilterPlugin(),
    createKeplerComputeDeckCompatPlugin()
  ],
  // Specs that mount the kepler-compute example reach Kepler 3.3, which is built on Deck 9 and
  // math.gl 4. Resolve it the way the example's own vite.config.ts does: one root Deck 10 and
  // luma.gl 9 packages mapped onto luma.gl 10 (math.gl 4's root import: see resolveBareMathCore).
  resolve: {
    alias: [
      {
        find: /^@luma\.gl\/(webgl\/constants|constants)$/,
        replacement: '@luma.gl/core/webgl-constants'
      },
      {find: /^@luma\.gl\/webgl$/, replacement: '@luma.gl/core/webgl'},
      {find: /^@luma\.gl\/effects$/, replacement: '@luma.gl/engine/effects'},
      {find: /^@luma\.gl\/gltf$/, replacement: '@luma.gl/engine/gltf'},
      // Kepler imports the default DeckGL component, which Deck 10 keeps in its legacy entry.
      {find: /^@deck\.gl\/react$/, replacement: '@deck.gl/react/legacy'}
    ],
    dedupe: [
      ...[
        'core',
        'react',
        'layers',
        'extensions',
        'aggregation-layers',
        'geo-layers',
        'mesh-layers',
        'mapbox',
        'widgets'
      ].map(name => `@deck.gl/${name}`),
      '@deck.gl-community/editable-layers',
      'react',
      'react-dom',
      'react-redux',
      'styled-components'
    ]
  },
  define: getOptInBrowserDefines(),
  // Discover these entry points before the browser loads any test. Re-optimizing mid-run
  // can give the tests and their dependencies different Arrow, luma.gl and deck.gl class identities.
  // The dependency scan stops at the website's virtual catalog modules, so list every entry point
  // that browser tests reach (collected from the "dependencies optimized" lines of real runs).
  optimizeDeps: {
    // The pre-bundler runs its own plugin list, so the example's source patches are repeated here.
    rolldownOptions: {
      plugins: [
        resolveShadertools(),
        resolveBareMathCore(),
        createKeplerComputeFilterPlugin(),
        createKeplerComputeDeckCompatPlugin()
      ]
    },
    include: [
      '@deck.gl/aggregation-layers',
      '@deck.gl/core',
      '@deck.gl/extensions',
      '@deck.gl/geo-layers',
      '@deck.gl/layers',
      '@deck.gl/mesh-layers',
      '@duckdb/duckdb-wasm',
      '@kepler.gl/charts',
      '@kepler.gl/components',
      '@kepler.gl/components/charts',
      '@kepler.gl/utils',
      '@loaders.gl/core',
      '@loaders.gl/core/api',
      '@loaders.gl/core/arrow-geometry',
      '@loaders.gl/core/arrow-geometry/geometry-codecs',
      '@loaders.gl/core/geoarrow',
      '@loaders.gl/core/loader-utils',
      '@loaders.gl/core/schema',
      '@loaders.gl/core/schema-utils',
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
      '@luma.gl/core/dynamic',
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
      '@luma.gl/engine/text-experimental',
      '@luma.gl/engine/text-fonts',
      '@luma.gl/graph',
      '@luma.gl/graph/arrow',
      '@luma.gl/graph/experimental-simulation',
      '@luma.gl/graph/geospatial',
      '@luma.gl/graph/gpu-core',
      '@luma.gl/graph/gpu-crossfilter',
      '@luma.gl/graph/gpu-data',
      '@luma.gl/graph/gpu-dataframe',
      '@luma.gl/graph/gpu-dggs',
      '@luma.gl/graph/gpu-geometry',
      '@luma.gl/graph/gpu-graph',
      '@luma.gl/graph/gpu-graph-algorithms',
      '@luma.gl/graph/gpu-parse',
      '@luma.gl/graph/gpu-physics',
      '@luma.gl/graph/gpu-pointcloud',
      '@luma.gl/graph/gpu-project',
      '@luma.gl/graph/gpu-project-crs',
      '@luma.gl/graph/gpu-raster',
      '@luma.gl/graph/gpu-simple-graph',
      '@luma.gl/graph/gpu-simple-graph-cpu',
      '@luma.gl/graph/gpu-sql',
      '@luma.gl/graph/gpu-tables',
      '@luma.gl/graph/gpu-vector-search',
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
      '@flowmap.gl/data',
      '@tanstack/react-router',
      'a5-js',
      'apache-arrow',
      'cdt2d',
      'd3-scale',
      'd3-time',
      'earcut',
      'h3-js',
      'katex',
      'maplibre-gl',
      'markdown-it',
      'parquet-wasm/esm',
      'proj4',
      'react',
      'react-dom',
      'react-dom/client',
      'react/jsx-dev-runtime',
      'styled-components',
      's2-geometry',
      'supercluster',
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
    include: runBrowserBenchmarks ? browserBenchmarkTestPatterns : ['modules/**/*.spec.{ts,js}'],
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
        include: ['modules/**/*.node.spec.{ts,js}'],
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
