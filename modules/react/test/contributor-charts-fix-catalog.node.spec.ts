// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fileURLToPath} from 'node:url';
import {build, type Metafile} from 'esbuild';
import {expect, test} from 'vitest';
import manifest from '../package.json';

async function bundleEntries(entryPoints: string[]) {
  const {metafile} = await build({
    absWorkingDir: fileURLToPath(new URL('../src/', import.meta.url)),
    entryPoints,
    bundle: true,
    format: 'esm',
    splitting: true,
    packages: 'external',
    metafile: true,
    write: false,
    outdir: 'out'
  });
  return metafile!.outputs;
}

function getFieldChunks(outputs: Metafile['outputs']) {
  return Object.keys(outputs).filter(path =>
    Object.hasOwn(outputs[path].inputs, 'charts/contributor-fields.json')
  );
}

function getEagerChunks(outputs: Metafile['outputs'], entries: string[]) {
  const eager = new Set(entries);
  for (const path of eager) {
    for (const dependency of outputs[path].imports) {
      if (!dependency.external && dependency.kind !== 'dynamic-import') eager.add(dependency.path);
    }
  }
  return eager;
}

test('the chart and workbench entry chunks keep the field index behind a dynamic import', async () => {
  const entryPoints = ['charts/contributor-charts.tsx', 'workbench/result-charts.tsx'];
  const outputs = await bundleEntries(entryPoints);
  const fieldChunks = getFieldChunks(outputs);
  expect(fieldChunks.length).toBeGreaterThan(0);
  const entries = Object.keys(outputs).filter(path =>
    entryPoints.includes(outputs[path].entryPoint ?? '')
  );
  expect(entries).toHaveLength(2);
  const eager = getEagerChunks(outputs, entries);
  expect(fieldChunks.some(path => eager.has(path))).toBe(false);
  expect(
    outputs[entries.find(path => path.endsWith('/contributor-charts.js'))!].cssBundle
  ).toBeDefined();
});

const catalogEntry = 'charts/contributor-options.ts';
const hasCatalogExport = Object.values(manifest.exports).includes('./src/' + catalogEntry);
// Activate the public regression when callers have a dedicated catalog entry point.
test.runIf(hasCatalogExport)(
  'public root and chart entries leave the field index to the catalog export',
  async () => {
    const publicEntries = [manifest.exports['.'], manifest.exports['./charts']].map(path =>
      path.replace(/^\.\/src\//, '')
    );
    const outputs = await bundleEntries([...publicEntries, catalogEntry]);
    const fieldChunks = getFieldChunks(outputs);
    const entries = Object.keys(outputs).filter(path =>
      publicEntries.includes(outputs[path].entryPoint ?? '')
    );
    expect(entries).toHaveLength(2);
    const eager = getEagerChunks(outputs, entries);
    expect(fieldChunks.length).toBeGreaterThan(0);
    expect(fieldChunks.some(path => eager.has(path))).toBe(false);
    for (const entry of entries) expect(outputs[entry].cssBundle).toBeDefined();
  }
);
