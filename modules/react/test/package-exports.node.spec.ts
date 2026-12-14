// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync, realpathSync} from 'node:fs';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import {expect, test} from 'vitest';
import {getModuleAliases, getModuleImportPaths} from '../../../examples/vite.config.shared';

const PACKAGE_NAME = '@luma-contributors/react';
const PACKAGE_DIRECTORY = new URL('../', import.meta.url);
const EXAMPLE_MANIFEST = new URL(
  '../../../examples/deck/react-spatial-analysis/package.json',
  import.meta.url
);

// Keep this public inventory independent of the manifest so deleted and retargeted exports fail.
const PUBLIC_EXPORTS = {
  '.': './src/index.ts',
  './core': './src/core/index.ts',
  './statistics': './src/statistics/index.ts',
  './charts': './src/charts/index.ts',
  './charts/catalog': './src/charts/contributor-options.ts',
  './cartography': './src/cartography/index.ts',
  './terrain': './src/terrain/index.ts',
  './network': './src/network/index.ts',
  './interpolation': './src/interpolation/index.ts',
  './operators': './src/operators/index.ts',
  './workbench': './src/workbench/index.ts',
  './workspace': './src/workspace/index.tsx',
  './map': './src/map/index.ts',
  './map/buffer': './src/map/buffer.ts',
  './inspection': './src/inspection/index.tsx',
  './temporal': './src/temporal/index.tsx',
  './planner': './src/planner/index.tsx',
  './dataframe': './src/dataframe/index.ts',
  './pointcloud': './src/pointcloud/index.ts',
  './splat': './src/splat/index.ts',
  './raster': './src/raster/index.ts',
  './geometry': './src/geometry/index.ts',
  './geospatial': './src/geospatial/index.ts',
  './records': './src/records/index.ts'
};

test('resolves every public entry by package name from a consumer', () => {
  const manifest = JSON.parse(readFileSync(new URL('package.json', PACKAGE_DIRECTORY), 'utf8'));
  expect(manifest.name).toBe(PACKAGE_NAME);
  expect(manifest.exports).toEqual(PUBLIC_EXPORTS);

  const requireFromConsumer = createRequire(EXAMPLE_MANIFEST);
  for (const [subpath, target] of Object.entries(PUBLIC_EXPORTS)) {
    const specifier = `${PACKAGE_NAME}${subpath.slice(1)}`;
    const expected = realpathSync(fileURLToPath(new URL(target, PACKAGE_DIRECTORY)));
    expect(realpathSync(requireFromConsumer.resolve(specifier)), specifier).toBe(expected);
  }
  expect(() => requireFromConsumer.resolve(`${PACKAGE_NAME}/map/features`)).toThrowError(
    expect.objectContaining({code: 'ERR_PACKAGE_PATH_NOT_EXPORTED'})
  );
});

test('aliases exact React exports to their source files in standalone examples', () => {
  const aliases = getModuleAliases();
  for (const [subpath, target] of Object.entries(PUBLIC_EXPORTS)) {
    const specifier = `${PACKAGE_NAME}${subpath.slice(1)}`;
    const alias = aliases.find(({find}) =>
      typeof find === 'string' ? find === specifier : find.test(specifier)
    );
    expect(alias?.replacement, specifier).toBe(fileURLToPath(new URL(target, PACKAGE_DIRECTORY)));
    expect(getModuleImportPaths()).toContain(specifier);
  }
  expect(
    aliases.some(({find}) =>
      typeof find === 'string'
        ? find === `${PACKAGE_NAME}/map/features`
        : find.test(`${PACKAGE_NAME}/map/features`)
    )
  ).toBe(false);
});
