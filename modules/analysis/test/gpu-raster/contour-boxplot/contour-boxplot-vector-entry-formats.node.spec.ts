// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {execFileSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {buildSync} from 'esbuild';
import {expect, it} from 'vitest';

it('composes contour boxplot producers and vector recipes in both native entry directions', () => {
  const workspace = process.cwd();
  const scratchRoot = resolve(workspace, '.typecheck/bl/streams/contourvectors');
  mkdirSync(scratchRoot, {recursive: true});
  const directory = mkdtempSync(resolve(scratchRoot, 'entry-formats-'));
  try {
    const contents = `
export {GPUContourBoxplot, addContourBoxplotVectorRecipe} from './modules/analysis/src/raster-analysis/contour-boxplot/index.ts';
export {NullDevice} from '@luma.gl/core/test-utils';
export {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
export {contourGrid, contourOutput} from './modules/analysis/test/gpu-raster/contour-boxplot/contour-boxplot-oracle.ts';
export {createPolygonDestination} from './modules/analysis/test/gpu-raster/contour-boxplot/contour-boxplot-vector-oracle.ts';
`;
    for (const [format, filename] of [
      ['esm', 'boxplot.mjs'],
      ['cjs', 'boxplot.cjs']
    ] as const) {
      buildSync({
        stdin: {contents, resolveDir: workspace, loader: 'ts'},
        bundle: true,
        packages: 'external',
        platform: 'node',
        format,
        outfile: resolve(directory, filename)
      });
    }

    const probe = resolve(directory, 'contour-entry-probe.mjs');
    writeFileSync(
      probe,
      String.raw`
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import * as esm from './boxplot.mjs';
const cjs = createRequire(import.meta.url)('./boxplot.cjs');
assert.notEqual(esm.GPUContourBoxplot, cjs.GPUContourBoxplot);
assert.notEqual(esm.addContourBoxplotVectorRecipe, cjs.addContourBoxplotVectorRecipe);

for (const [producerEntry, recipeEntry] of [[esm, cjs], [cjs, esm]]) {
  const device = new producerEntry.NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.defineProperty(device, 'limits', {value: {
    ...device.limits,
    maxComputeWorkgroupsPerDimension: 65535,
    maxStorageBufferBindingSize: 134217728,
    maxStorageBuffersPerShaderStage: 8,
    maxComputeWorkgroupStorageSize: 16384,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64
  }});
  try {
    const graph = new producerEntry.GPUCommandGraph(device);
    const grid = producerEntry.contourGrid(3, 2);
    let sequence = 0;
    const view = (format, length) => producerEntry.createTransientView(
      graph, 'contour-cross-entry-' + sequence++, format, length
    );
    const raster = producerEntry.contourOutput(view, 3, 6);
    const parameters = view('float32', 2);
    const input = new producerEntry.GPUContourBoxplot({
      grid,
      members: Array.from({length: 3}, (_, member) => ({
        id: 'member-' + member,
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 6)}
      })),
      parameters,
      output: raster
    });
    assert.equal(input instanceof recipeEntry.GPUContourBoxplot, false);
    graph.add(input);
    const polygon = () => recipeEntry.createPolygonDestination(view, 1, 1, 5);
    const output = {
      median: polygon(),
      centralLower: polygon(),
      centralUpper: polygon(),
      nonOutlierLower: polygon(),
      nonOutlierUpper: polygon(),
      centralRegion: polygon()
    };
    assert.throws(() => recipeEntry.addContourBoxplotVectorRecipe(graph, {
      input,
      output: {...output, median: {...output.median, polygonArea: parameters}}
    }), /output\.median\.polygonArea conflicts with source\.parameters/);
    const result = recipeEntry.addContourBoxplotVectorRecipe(graph, {input, output});
    assert.equal(result.grid.width, 3);
    assert.equal(result.grid.height, 2);
    assert.deepEqual(result.localOrigin, [25, 40]);
    assert.equal(result.outputs.validity, raster.validity);
    assert.equal(result.status.stages[0].stage, 'boxplot');
    assert.equal(result.status.stages[0].status.complete, raster.status.complete);
    assert.equal(result.outputs.polygons.centralRegion.positions, output.centralRegion.positions);
  } finally {
    device.destroy();
  }
}
console.log('Both contour entry directions composed');
`
    );
    expect(execFileSync(process.execPath, [probe], {encoding: 'utf8'})).toContain(
      'Both contour entry directions composed'
    );
  } finally {
    rmSync(directory, {recursive: true, force: true});
  }
}, 30_000);
