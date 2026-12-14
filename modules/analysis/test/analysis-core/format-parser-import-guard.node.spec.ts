// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {spawnSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {expect, it} from 'vitest';

const GUARD = fileURLToPath(
  new URL('../../../../scripts/check-format-parser-imports.mjs', import.meta.url)
);
const BASELINE = 'scripts/format-parser-import-baseline.json';
const FIXTURE_TIMEOUT_MILLISECONDS = 10000;

function withWorkspace(
  check: (write: (file: string, contents: string) => void, run: () => string[]) => void
) {
  const root = mkdtempSync(join(tmpdir(), 'format-parser-guard-'));
  const write = (file: string, contents: string) => {
    const destination = join(root, file);
    mkdirSync(dirname(destination), {recursive: true});
    writeFileSync(destination, contents);
  };
  const run = () => {
    const result = spawnSync(process.execPath, [GUARD], {
      cwd: root,
      encoding: 'utf8',
      timeout: FIXTURE_TIMEOUT_MILLISECONDS
    });
    if (result.error) throw result.error;
    return [`exit ${result.status}`, ...`${result.stdout}${result.stderr}`.trimEnd().split('\n')];
  };
  try {
    write(BASELINE, '[]');
    check(write, run);
  } finally {
    rmSync(root, {recursive: true, force: true});
  }
}

it('reports actual imports with their syntax and source positions across all three roots', () => {
  withWorkspace((write, run) => {
    write(
      'examples/deck/reader.mjs',
      [
        "const quote = /'/;",
        'const parser = await import(/* chunk */ (`parquet-wasm/esm`));',
        "import {createRequire as createNodeRequire} from 'node:module';",
        'const load = createNodeRequire(import.meta.url);',
        "const parserPath = load.resolve('parquet-wasm/esm/parquet_wasm_bg.wasm?url');",
        "load('pbf');",
        "createNodeRequire(import.meta.url)('pbf');",
        "createNodeRequire(import.meta.url).resolve('pbf');",
        "function shadow(createNodeRequire) { createNodeRequire(import.meta.url)('pbf'); }"
      ].join('\n')
    );
    write(
      'modules/analysis/src/reader.ts',
      [
        "import type {GeoTIFF} from 'geotiff';",
        String.raw`export {VectorTile} from '\u0040mapbox/vector-tile';`,
        "type Parser = typeof import('d3-dsv');",
        "import protobuffer = require('pbf');"
      ].join('\n')
    );
    write(
      'website/build/reader.cjs',
      [
        "/** @import {GeoTIFF} from 'geotiff' */",
        "const protobuffer = require('pbf');",
        "module.exports = module.require('d3-dsv');",
        "function shadow(module) { return module.require('pbf'); }",
        "require.resolve('parquet-wasm/esm');"
      ].join('\n')
    );
    expect(run()).toEqual([
      'exit 1',
      "NEW examples/deck/reader.mjs:2: dynamic-import 'parquet-wasm/esm' (use loaders.gl for 'parquet-wasm')",
      "NEW examples/deck/reader.mjs:5: require-resolve 'parquet-wasm/esm/parquet_wasm_bg.wasm?url' (use loaders.gl for 'parquet-wasm')",
      "NEW examples/deck/reader.mjs:6: require 'pbf' (use loaders.gl for 'pbf')",
      "NEW examples/deck/reader.mjs:7: require 'pbf' (use loaders.gl for 'pbf')",
      "NEW examples/deck/reader.mjs:8: require-resolve 'pbf' (use loaders.gl for 'pbf')",
      "NEW modules/analysis/src/reader.ts:1: type-import 'geotiff' (use loaders.gl for 'geotiff')",
      "NEW modules/analysis/src/reader.ts:2: re-export '@mapbox/vector-tile' (use loaders.gl for '@mapbox/vector-tile')",
      "NEW modules/analysis/src/reader.ts:3: type-import 'd3-dsv' (use loaders.gl for 'd3-dsv')",
      "NEW modules/analysis/src/reader.ts:4: require 'pbf' (use loaders.gl for 'pbf')",
      "NEW website/build/reader.cjs:1: type-import 'geotiff' (use loaders.gl for 'geotiff')",
      "NEW website/build/reader.cjs:2: require 'pbf' (use loaders.gl for 'pbf')",
      "NEW website/build/reader.cjs:3: require 'd3-dsv' (use loaders.gl for 'd3-dsv')",
      "NEW website/build/reader.cjs:5: require-resolve 'parquet-wasm/esm' (use loaders.gl for 'parquet-wasm')",
      'format-parser imports: 0 pre-existing, 13 new, 0 stale'
    ]);
  });
});

it('reports direct declarations separately, including peers, optionals, aliases and the workspace root', () => {
  withWorkspace((write, run) => {
    write('package.json', '{"devDependencies":{"pbf":"^3.2.1"}}');
    write(
      'examples/deck/package.json',
      JSON.stringify({
        dependencies: {'d3-dsv': '^2.0.0', '@loaders.gl/mvt': '4.5.4'},
        optionalDependencies: {tiles: 'npm:@mapbox/vector-tile@^2.0.0'}
      })
    );
    write('website/package.json', '{"peerDependencies":{"geotiff":"^2.1.0"}}');
    expect(run()).toEqual([
      'exit 1',
      "NEW examples/deck/package.json: dependencies declares 'd3-dsv' at '^2.0.0' (use loaders.gl for 'd3-dsv')",
      "NEW examples/deck/package.json: optionalDependencies declares 'tiles' at 'npm:@mapbox/vector-tile@^2.0.0' (use loaders.gl for '@mapbox/vector-tile')",
      "NEW package.json: devDependencies declares 'pbf' at '^3.2.1' (use loaders.gl for 'pbf')",
      "NEW website/package.json: peerDependencies declares 'geotiff' at '^2.1.0' (use loaders.gl for 'geotiff')",
      'format-parser imports: 0 pre-existing, 4 new, 0 stale'
    ]);
  });
});

it('recognizes createRequire on a bound Node module namespace', () => {
  withWorkspace((write, run) => {
    const file = 'examples/deck/namespace-reader.mjs';
    write(
      file,
      [
        "import * as Module from 'node:module';",
        "import * as Lookalike from './module.js';",
        'const load = Module.createRequire(import.meta.url);',
        "load('geotiff');",
        "Module.createRequire(import.meta.url).resolve('pbf');",
        "function shadow(Module) { return Module.createRequire(import.meta.url)('geotiff'); }",
        "Lookalike.createRequire(import.meta.url)('geotiff');"
      ].join('\n')
    );
    expect(run()).toEqual([
      'exit 1',
      `NEW ${file}:4: require 'geotiff' (use loaders.gl for 'geotiff')`,
      `NEW ${file}:5: require-resolve 'pbf' (use loaders.gl for 'pbf')`,
      'format-parser imports: 0 pre-existing, 2 new, 0 stale'
    ]);
  });
});

it('ignores packages installed transitively, public loaders.gl subpaths and lookalike text', () => {
  withWorkspace((write, run) => {
    write(
      'examples/deck/tile-check.mjs',
      [
        "import {parse} from '@loaders.gl/core';",
        "import {MVTLoader} from '@loaders.gl/mvt';",
        "import '@loaders.gl/mvt/mvt-worker.js';",
        "await import('@loaders.gl/raster/geotiff/api');",
        "await import('@loaders.gl/tables/csv/parser');",
        "await import('@loaders.gl/tables/parquet/bundled');",
        "// import('pbf');",
        'const example = "import(\'geotiff\')";',
        "const provenance = 'geotiff';",
        "import './pbf';",
        "import '@example/geotiff';",
        "import 'geotiff-preview';",
        "function read(require, module) { require('pbf'); module.require('pbf'); }",
        "reader.require('geotiff');"
      ].join('\n')
    );
    write(
      'modules/acoustics/src/types.d.ts',
      "declare module 'd3-dsv' { export const version: string; }"
    );
    write(
      'website/package.json',
      JSON.stringify({
        dependencies: {'@loaders.gl/mvt': '4.5.4', 'geotiff-preview': '1.0.0'},
        resolutions: {pbf: '^3.2.1'},
        scripts: {demo: 'node pbf'}
      })
    );
    write('yarn.lock', '"pbf@npm:^3.2.1":\n  version: 3.3.0\n');
    write('website/node_modules/@loaders.gl/mvt/package.json', '{"dependencies":{"pbf":"^3.2.1"}}');
    write('website/node_modules/@loaders.gl/mvt/index.js', "import 'pbf';");
    write('website/dist/generated.js', "import 'geotiff';");
    expect(run()).toEqual(['exit 0', 'format-parser imports: 0 pre-existing, 0 new, 0 stale']);
  });
});

it('reports the same dynamic import for literals, transparent assertions and immutable local bindings', () => {
  withWorkspace((write, run) => {
    const file = 'examples/deck/reader.ts';
    write(
      file,
      [
        "const packageName = 'geotiff' as const;",
        'const alias = packageName;',
        "await import('geotiff');",
        "await import('geotiff' as const);",
        'await import(alias);',
        'async function shadow(alias: string) { await import(alias); }',
        "let mutable = 'geotiff';",
        'await import(mutable);'
      ].join('\n')
    );
    expect(run()).toEqual([
      'exit 1',
      ...[3, 4, 5].map(
        line => `NEW ${file}:${line}: dynamic-import 'geotiff' (use loaders.gl for 'geotiff')`
      ),
      'format-parser imports: 0 pre-existing, 3 new, 0 stale'
    ]);
  });
});

it('checks executable inline HTML modules at their original lines', () => {
  withWorkspace((write, run) => {
    const file = 'examples/deck/explorer/index.html';
    write(
      file,
      [
        '<!doctype html>',
        "<!-- <script type=module>import 'geotiff';</script> -->",
        "<template><script type=module>import 'geotiff';</script></template>",
        "<script type=module src='./entry.js'>import 'geotiff';</script>",
        "<SCRIPT data-description='a > b' TYPE=module>",
        "  import 'geotiff';",
        '</SCRIPT>'
      ].join('\r\n')
    );
    expect(run()).toEqual([
      'exit 1',
      `NEW ${file}:6: import 'geotiff' (use loaders.gl for 'geotiff')`,
      'format-parser imports: 0 pre-existing, 1 new, 0 stale'
    ]);
  });
});

it('checks dynamic imports in executable classic HTML scripts', () => {
  withWorkspace((write, run) => {
    const file = 'examples/deck/explorer/index.html';
    write(
      file,
      [
        '<!doctype html>',
        '<script type="importmap">{"imports":{"geotiff":"./vendor/geotiff.js"}}</script>',
        '<script>',
        "  import('geotiff');",
        '</script>',
        "<script type='text/javascript'>import('geotiff');</script>",
        "<!-- <script>import('geotiff');</script> -->",
        "<template><script>import('geotiff');</script></template>",
        "<script type='text/html'>import('geotiff');</script>",
        "<script src='./entry.js'>import('geotiff');</script>",
        "<script nomodule>import('geotiff');</script>"
      ].join('\r\n')
    );
    expect(run()).toEqual([
      'exit 1',
      `NEW ${file}:4: dynamic-import 'geotiff' (use loaders.gl for 'geotiff')`,
      `NEW ${file}:6: dynamic-import 'geotiff' (use loaders.gl for 'geotiff')`,
      'format-parser imports: 0 pre-existing, 2 new, 0 stale'
    ]);
  });
});

it('covers alternative CSV parsers and image decoders', () => {
  withWorkspace((write, run) => {
    write('examples/deck/package.json', '{"dependencies":{"csv-parse":"^5.0.0"}}');
    write('examples/deck/reader.ts', "import {parse} from 'csv-parse/sync';");
    write('website/build/image.js', "import {PNG} from 'pngjs';");
    expect(run()).toEqual([
      'exit 1',
      "NEW examples/deck/package.json: dependencies declares 'csv-parse' at '^5.0.0' (use loaders.gl for 'csv-parse')",
      "NEW examples/deck/reader.ts:1: import 'csv-parse/sync' (use loaders.gl for 'csv-parse')",
      "NEW website/build/image.js:1: import 'pngjs' (use loaders.gl for 'pngjs')",
      'format-parser imports: 0 pre-existing, 3 new, 0 stale'
    ]);
  });
});

it('reports an import that uses a baselined npm alias in its own workspace', () => {
  withWorkspace((write, run) => {
    const manifest = 'examples/deck/package.json';
    const file = 'examples/deck/src/reader.ts';
    const requirement = 'npm:@mapbox/vector-tile@^2';
    const reason = 'RO-IO-07 migration fixture';
    write(manifest, JSON.stringify({dependencies: {tiles: requirement}}));
    write(
      BASELINE,
      JSON.stringify([
        {
          file: manifest,
          kind: 'dependency',
          specifier: 'tiles',
          section: 'dependencies',
          requirement,
          count: 1,
          reason
        }
      ])
    );
    write(file, "import 'tiles/wrapper';");
    write('examples/deck/nested/package.json', '{"dependencies":{"tiles":"npm:other-tiles@^2"}}');
    write('examples/deck/nested/src/reader.ts', "import 'tiles/wrapper';");
    write('website/src/reader.ts', "import 'tiles/wrapper';");
    expect(run()).toEqual([
      'exit 1',
      `PRE-EXISTING ${manifest}: dependencies declares 'tiles' at '${requirement}' (${reason})`,
      `NEW ${file}:1: import 'tiles/wrapper' (use loaders.gl for '@mapbox/vector-tile')`,
      'format-parser imports: 1 pre-existing, 1 new, 0 stale'
    ]);
  });
});

it('checks JSDoc import types in JavaScript and honors TypeScript declaration semantics', () => {
  withWorkspace((write, run) => {
    const annotation = "/** @type {import('geotiff').GeoTIFF} */\n";
    write('modules/analysis/src/types.d.cts', annotation + 'export declare const value: number;');
    write('modules/analysis/src/types.js', annotation + 'export const value = null;');
    expect(run()).toEqual([
      'exit 1',
      "NEW modules/analysis/src/types.js:1: type-import 'geotiff' (use loaders.gl for 'geotiff')",
      'format-parser imports: 0 pre-existing, 1 new, 0 stale'
    ]);
  });
});

it('expires a type-only import-equals allowance when it becomes a runtime load', () => {
  withWorkspace((write, run) => {
    const file = 'modules/analysis/src/reader.cts';
    const reason = 'RO-IO-07 type fixture';
    write(
      BASELINE,
      JSON.stringify([{file, kind: 'type-import', specifier: 'pbf', count: 1, reason}])
    );
    write(file, "import type Parser = require('pbf');");
    expect(run()).toEqual([
      'exit 0',
      `PRE-EXISTING ${file}:1: type-import 'pbf' (${reason})`,
      'format-parser imports: 1 pre-existing, 0 new, 0 stale'
    ]);
    write(file, "import Parser = require('pbf');");
    expect(run()).toEqual([
      'exit 1',
      `NEW ${file}:1: require 'pbf' (use loaders.gl for 'pbf')`,
      `STALE ${file}: type-import 'pbf' (1 missing, prune ${BASELINE})`,
      'format-parser imports: 0 pre-existing, 1 new, 1 stale'
    ]);
  });
});

it('reports a wave-2 exception separately and requires its owner and removal condition', () => {
  withWorkspace((write, run) => {
    const file = 'modules/analysis/test/oracle.ts';
    const entry = {
      file,
      kind: 'import',
      specifier: 'parquet-wasm/node',
      count: 1,
      reason: 'Independent round-trip oracle',
      introduced: 'wave-2',
      owner: 'vector export',
      removeWhen: 'the replacement independent oracle lands'
    };
    write(file, "import {readParquet} from 'parquet-wasm/node';");
    write(BASELINE, JSON.stringify([entry]));
    expect(run()).toEqual([
      'exit 0',
      `WAVE-2 EXCEPTION ${file}:1: import 'parquet-wasm/node' (${entry.reason}. Owner: ${entry.owner}. Remove when: ${entry.removeWhen})`,
      'format-parser imports: 0 pre-existing, 1 wave-2 exception(s), 0 new, 0 stale'
    ]);
    for (const missing of ['owner', 'removeWhen']) {
      write(BASELINE, JSON.stringify([{...entry, [missing]: ''}]));
      expect(run()).toEqual([
        'exit 1',
        `format-parser imports: ${BASELINE}: entry 1 needs a recognized wave, owner and removal condition`
      ]);
    }
  });
});

it('allows only the observed count in each migration entry and flags entries when their sites disappear', () => {
  withWorkspace((write, run) => {
    const file = 'website/build/reader.ts';
    const manifest = 'website/package.json';
    const reason = 'RO-IO-07 migration fixture';
    write(
      BASELINE,
      JSON.stringify([
        {file, kind: 'import', specifier: 'geotiff', count: 1, reason},
        {
          file: manifest,
          kind: 'dependency',
          specifier: 'pbf',
          section: 'dependencies',
          requirement: '1.0.0',
          count: 1,
          reason
        }
      ])
    );
    write(file, "\nimport 'geotiff';\n");
    write(manifest, '{"dependencies":{"pbf":"1.0.0"}}');
    expect(run()).toEqual([
      'exit 0',
      `PRE-EXISTING ${file}:2: import 'geotiff' (${reason})`,
      `PRE-EXISTING ${manifest}: dependencies declares 'pbf' at '1.0.0' (${reason})`,
      'format-parser imports: 2 pre-existing, 0 new, 0 stale'
    ]);

    write(manifest, '{"dependencies":{"pbf":"2.0.0"}}');
    expect(run()).toEqual([
      'exit 1',
      `PRE-EXISTING ${file}:2: import 'geotiff' (${reason})`,
      `NEW ${manifest}: dependencies declares 'pbf' at '2.0.0' (use loaders.gl for 'pbf')`,
      `STALE ${manifest}: dependencies declares 'pbf' at '1.0.0' (1 missing, prune ${BASELINE})`,
      'format-parser imports: 1 pre-existing, 1 new, 1 stale'
    ]);

    write(file, "\nimport 'geotiff';\nimport 'geotiff';\nawait import('geotiff');");
    write(manifest, '{"devDependencies":{"pbf":"1.0.0"}}');
    expect(run()).toEqual([
      'exit 1',
      `PRE-EXISTING ${file}:2: import 'geotiff' (${reason})`,
      `NEW ${file}:3: import 'geotiff' (use loaders.gl for 'geotiff')`,
      `NEW ${file}:4: dynamic-import 'geotiff' (use loaders.gl for 'geotiff')`,
      `NEW ${manifest}: devDependencies declares 'pbf' at '1.0.0' (use loaders.gl for 'pbf')`,
      `STALE ${manifest}: dependencies declares 'pbf' at '1.0.0' (1 missing, prune ${BASELINE})`,
      'format-parser imports: 1 pre-existing, 3 new, 1 stale'
    ]);

    write(file, "import '@loaders.gl/raster/geotiff/api';");
    write(manifest, '{}');
    expect(run()).toEqual([
      'exit 1',
      `STALE ${file}: import 'geotiff' (1 missing, prune ${BASELINE})`,
      `STALE ${manifest}: dependencies declares 'pbf' at '1.0.0' (1 missing, prune ${BASELINE})`,
      'format-parser imports: 0 pre-existing, 0 new, 2 stale'
    ]);
  });
});
