// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname, join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {PathLayer} from '@deck.gl/layers';
import {GLSLShaderAssembler} from '@luma.gl/shaders';
import {resolveConfig} from 'vite';
import {expect, test, vi} from 'vitest';
import * as compression from '../../../examples/deck/kepler-compute/compat/compression.js';
import {
  patchDeckCoordinateSystemImport,
  patchEditablePathLayerSource
} from '../../../examples/deck/kepler-compute/kepler-compute-transform';
import exampleConfig from '../../../examples/deck/kepler-compute/vite.config';

const EXAMPLE_DIRECTORY = fileURLToPath(
  new URL('../../../examples/deck/kepler-compute/', import.meta.url)
);
const EXAMPLE_IMPORTER = join(EXAMPLE_DIRECTORY, 'src/main.tsx');
const NODE_MODULES = join(EXAMPLE_DIRECTORY, '../../../node_modules');
const resolveFromExample = createRequire(join(EXAMPLE_DIRECTORY, 'package.json')).resolve;
const ARROW_DIRECTORY = dirname(resolveFromExample('apache-arrow'));

const ALIASES = [
  ['@luma.gl/webgl/constants', '@luma.gl/core/webgl-constants'],
  ['@luma.gl/constants', '@luma.gl/core/webgl-constants'],
  ['@luma.gl/webgl', '@luma.gl/core/webgl'],
  ['@luma.gl/effects', '@luma.gl/engine/effects'],
  ['@luma.gl/gltf', '@luma.gl/engine/gltf'],
  ['@luma.gl/shadertools', '@luma.gl/shaders'],
  ['@kepler.gl/utils/jenks', join(NODE_MODULES, '@kepler.gl/utils/dist/esm/jenks.js')],
  ['process', join(NODE_MODULES, 'process/browser.js')],
  ['assert', join(NODE_MODULES, 'assert/build/assert.js')],
  ['@math.gl/core', '@math.gl/core/matrix'],
  ['@loaders.gl/compression', join(EXAMPLE_DIRECTORY, 'compat/compression.js')]
] as const;

type TransformPlugin = {
  name: string;
  transform: (source: string, moduleId: string) => {code: string} | null;
};

function isTransformPlugin(plugin: unknown): plugin is TransformPlugin {
  return (
    typeof plugin === 'object' &&
    plugin !== null &&
    'name' in plugin &&
    (plugin.name === 'kepler-deck-10-compat' || plugin.name === 'kepler-resident-filter-plot') &&
    'transform' in plugin &&
    typeof plugin.transform === 'function'
  );
}

async function resolveExample(command: 'serve' | 'build') {
  const mode = command === 'serve' ? 'development' : 'production';
  const config = await resolveConfig(
    {
      ...exampleConfig({command, mode}),
      configFile: false,
      root: EXAMPLE_DIRECTORY
    },
    command,
    mode
  );
  const candidates =
    command === 'serve' ? [config.optimizeDeps.rolldownOptions?.plugins].flat(2) : config.plugins;
  const plugins = candidates.filter(isTransformPlugin);
  expect(plugins.map(plugin => plugin.name).sort()).toEqual([
    'kepler-deck-10-compat',
    'kepler-resident-filter-plot'
  ]);
  return {resolveId: config.createResolver(), dedupe: config.resolve.dedupe, plugins};
}

for (const command of ['serve', 'build'] as const) {
  test(`kepler-compute ${command} resolves all compatibility aliases and shares dependency instances`, async () => {
    const {resolveId, dedupe} = await resolveExample(command);
    for (const [specifier, replacement] of ALIASES) {
      expect(existsSync(resolveFromExample(replacement)), replacement).toBe(true);
      expect(await resolveId(specifier, EXAMPLE_IMPORTER, true), specifier).toBe(replacement);
      const resolved = await resolveId(specifier, EXAMPLE_IMPORTER);
      expect(resolved && existsSync(resolved), specifier).toBe(true);
      expect(resolved, specifier).toBe(await resolveId(replacement, EXAMPLE_IMPORTER));
    }
    expect(await resolveId('@math.gl/core/color', EXAMPLE_IMPORTER, true)).toBeUndefined();
    expect(await resolveId('@mathXgl/core', EXAMPLE_IMPORTER, true)).toBeUndefined();
    expect(await resolveId('@keplerXgl/utils/jenks', EXAMPLE_IMPORTER, true)).toBeUndefined();
    expect(await resolveId('@loadersXgl/compression', EXAMPLE_IMPORTER, true)).toBeUndefined();
    expect(dedupe).toContain('apache-arrow');
    const utilsImporter = join(NODE_MODULES, '@kepler.gl/utils/dist/esm/index.js');
    // Arrow's exports select browser ESM at the root and ESM for its subpaths.
    for (const [specifier, entry] of [
      ['apache-arrow', 'Arrow.dom.mjs'],
      ['apache-arrow/type', 'type.mjs'],
      ['apache-arrow/data', 'data.mjs'],
      ['apache-arrow/vector', 'vector.mjs']
    ]) {
      const expected = join(ARROW_DIRECTORY, entry);
      expect(existsSync(expected), specifier).toBe(true);
      expect(await resolveId(specifier, EXAMPLE_IMPORTER), specifier).toBe(expected);
      expect(await resolveId(specifier, utilsImporter), specifier).toBe(expected);
    }
    for (const [dependency, keplerPackage] of [
      ['@deck.gl/core', 'components'],
      ['@deck.gl/layers', 'deckgl-layers']
    ]) {
      const keplerImporter = join(NODE_MODULES, `@kepler.gl/${keplerPackage}/dist/esm/index.js`);
      expect(createRequire(keplerImporter).resolve(dependency)).toContain(
        `/@kepler.gl/${keplerPackage}/node_modules/`
      );
      expect(await resolveId(dependency, keplerImporter)).toBe(
        await resolveId(dependency, EXAMPLE_IMPORTER)
      );
    }
  });

  test(`kepler-compute ${command} rewrites every installed browser ESM seam`, async () => {
    const {resolveId, plugins} = await resolveExample(command);
    const cases = [
      {
        entry: '@kepler.gl/layers',
        module: './base-layer',
        anchor: "import { COORDINATE_SYSTEM } from '@deck.gl/core';",
        patched: "LNGLAT: 'lnglat'"
      },
      {
        entry: '@deck.gl-community/editable-layers',
        module: './editable-layers/editable-path-layer.js',
        anchor: "'if (path.billboard != 0.0) {'",
        patched: "'if (path.billboard != 0.0) {\\n#ifdef DASH_ENABLED'"
      },
      {
        entry: '@kepler.gl/deckgl-layers',
        module: './globe/globe-backface-cull',
        anchor: 'export function injectGlobeBackfaceCull(shaders) {',
        patched: 'kepler-globe-label-horizon'
      },
      {
        entry: '@kepler.gl/deckgl-layers',
        module: './raster/raster-layer/raster-layer-shaders',
        anchor: 'ShaderAssembler.getDefaultShaderAssembler()',
        patched: "getShaderAssembler('glsl')"
      },
      {
        entry: '@loaders.gl/tiles-3d/tiles-3d-source',
        anchor: 'content?.gltf?.json.extensionsRemoved',
        patched: 'content?.gltf?.json?.extensionsRemoved ?? content?.gltf?.extensionsRemoved'
      },
      {
        entry: '@kepler.gl/utils',
        module: './filter-utils',
        anchor: 'export function updateFilterPlot(datasets, filter)',
        patched:
          'getDefaultPlotType as __lumaGetDefaultPlotType, getLineChart as __lumaGetLineChart'
      }
    ];
    for (const {entry, module, anchor, patched} of cases) {
      const entryPath = await resolveId(entry, EXAMPLE_IMPORTER);
      expect(entryPath, entry).toMatch(/\/dist\/(?:esm\/)?[^/]+\.js$|\/tiles-3d-source\.js$/);
      const path = module ? await resolveId(module, entryPath) : entryPath;
      expect(path, module ?? entry).toBeDefined();
      const source = readFileSync(path!, 'utf8');
      expect(source, path).toContain(anchor);
      const matches = plugins
        .map(plugin => plugin.transform(source, path!))
        .filter(result => result !== null);
      expect(matches, path).toHaveLength(1);
      expect(matches[0].code, path).not.toBe(source);
      expect(matches[0].code, path).toContain(patched);
      if (module === './filter-utils') {
        expect(matches[0].code).toContain('/* luma-resident-filter-plot */');
        expect(matches[0].code).toContain('/* luma-resident-category-domain */');
      }
    }
  });
}

test('legacy coordinate imports retain other named imports and use Deck coordinate strings', () => {
  const patched = patchDeckCoordinateSystemImport(
    'import {Layer, COORDINATE_SYSTEM as LegacyCoordinates, Deck} from "@deck.gl/core";'
  );
  expect(patched).toContain('import { Layer, Deck } from "@deck.gl/core";');
  expect(
    new Function(`${patched.replace(/^import [^;]+;/, '')}return LegacyCoordinates;`)()
  ).toEqual({
    DEFAULT: 'default',
    LNGLAT: 'lnglat',
    METER_OFFSETS: 'meter-offsets',
    LNGLAT_OFFSETS: 'lnglat-offsets',
    CARTESIAN: 'cartesian'
  });
});

test('compression shim supplies the legacy combined codecs and the modern separate codecs', () => {
  for (const name of [
    'Compression',
    'NoCompression',
    'DeflateCompression',
    'GZipCompression',
    'BrotliCompression',
    'SnappyCompression',
    'LZ4Compression',
    'ZstdCompression',
    'GZipCompressor',
    'GZipDecompressor'
  ] as const) {
    expect(typeof compression[name], name).toBe('function');
  }
});

test('editable ESM widens picking strokes inside the Deck path vertex shader', async () => {
  const {resolveId} = await resolveExample('build');
  const entry = await resolveId('@deck.gl-community/editable-layers', EXAMPLE_IMPORTER);
  const path = await resolveId('./editable-layers/editable-path-layer.js', entry);
  expect(path).toBeDefined();
  const source = readFileSync(path!, 'utf8');
  const utilityPath = await resolveId('../utils/utils.js', path);
  const utilitySource = readFileSync(utilityPath!, 'utf8');
  const insertBefore = utilitySource.match(/export function insertBefore\([^]*?\n\}/)?.[0];
  expect(insertBefore).toBeDefined();
  const patched = patchEditablePathLayerSource(source);
  expect(patchEditablePathLayerSource(patched)).toBe(patched);
  expect(() => patchEditablePathLayerSource('export class EditablePathLayer {}')).toThrow(
    'Pinned editable path WGSL anchor changed'
  );

  const EditablePathLayer = new Function(
    'PathLayer',
    `${insertBefore!.replace('export ', '')}
     ${patched.replace(/^import .*;\n/gm, '').replace(/^export /gm, '')}
     return EditablePathLayer;`
  )(PathLayer) as typeof PathLayer;
  const layer = new EditablePathLayer({});
  Object.assign(layer, {
    context: {
      device: {type: 'webgpu'},
      viewport: {projectionMode: 0},
      defaultShaderModules: [],
      defaultShaderPlugins: []
    }
  });
  const shaders = layer.getShaders();
  const widthAdjustment = 'widthPixels += pickingLineWidth.extraPixels;';
  const adjustmentIndex = shaders.source.indexOf(widthAdjustment);
  expect(adjustmentIndex).toBeGreaterThan(shaders.source.indexOf('var widthPixels ='));
  expect(adjustmentIndex).toBeLessThan(
    shaders.source.indexOf('#ifdef DASH_ENABLED', adjustmentIndex)
  );
  expect(shaders.source.split(widthAdjustment)).toHaveLength(2);
  expect(shaders.vs).toMatch(
    /widthPixels\.xy \+= pickingLineWidth\.extraPixels;\s*\}\s*vec3 width;/
  );
});

test('the legacy raster helper registers both fragment hooks once and assembles them as GLSL', async () => {
  const {resolveId, plugins} = await resolveExample('build');
  const entry = await resolveId('@kepler.gl/deckgl-layers', EXAMPLE_IMPORTER);
  const path = await resolveId('./raster/raster-layer/raster-layer-shaders', entry);
  expect(path).toBeDefined();
  const source = readFileSync(path!, 'utf8');
  const transform = plugins.find(plugin => plugin.name === 'kepler-deck-10-compat')!.transform;
  const patched = transform(source, path!)!.code;
  expect(transform(patched, path!)).toBeNull();
  expect(patched).not.toContain('getDefaultShaderAssembler');
  const assembler = new GLSLShaderAssembler();
  const getShaderAssembler = vi.fn(() => assembler);
  const register = new Function(
    'getShaderAssembler',
    `${patched.replace(/^import .*;\n/gm, '').replace(/^export /gm, '')}
     return ensureRasterHooksRegistered;`
  )(getShaderAssembler) as () => void;
  register();
  register();
  expect(getShaderAssembler).toHaveBeenCalledExactlyOnceWith('glsl');
  const result = assembler.assembleGLSLShaderPair({
    platformInfo: {
      type: 'webgl',
      shaderLanguage: 'glsl',
      shaderLanguageVersion: 300,
      gpu: 'test',
      features: new Set()
    },
    vs: '#version 300 es\nvoid main() {gl_Position = vec4(0.0);}',
    fs: `#version 300 es
      precision highp float;
      out vec4 color;
      void main() {
        vec4 image;
        DECKGL_CREATE_COLOR(image, vec2(0.0));
        DECKGL_MUTATE_COLOR(image, vec2(0.0));
        color = image;
      }`,
    inject: {
      'fs:DECKGL_CREATE_COLOR': 'image = vec4(coord, 0.0, 1.0);',
      'fs:DECKGL_MUTATE_COLOR': 'image.rgb *= 0.5;'
    }
  });
  expect(result.fs).toContain('void DECKGL_CREATE_COLOR(inout vec4 image, vec2 coord)');
  expect(result.fs).toContain('void DECKGL_MUTATE_COLOR(inout vec4 image, vec2 coord)');
  expect(result.fs).toContain('image = vec4(coord, 0.0, 1.0);');
  expect(result.fs).toContain('image.rgb *= 0.5;');
});
