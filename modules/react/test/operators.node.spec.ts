// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {queryGPUAnalysisOperators} from '@luma-contributors/analysis';
import {expect, it, vi} from 'vitest';
import {
  defineOperatorPipeline,
  loadAnalysisOperator,
  loadPipelineOperators
} from '../src/operators';

it('loads a plan in stage order, sharing repeated qualified exports without constructing them', async () => {
  const network = {
    package: '@luma-contributors/analysis/gpu-network',
    exportName: 'addVisibilityGraphRecipe'
  } as const;
  const spatial = {
    ...network,
    package: '@luma-contributors/analysis/gpu-spatial-analysis'
  } as const;
  const stages = [network, spatial, network].map(operator => ({operator}));
  const loaded = await loadPipelineOperators({version: 1, stages});
  expect(loaded.map(item => item.descriptor.package)).toEqual([
    network.package,
    spatial.package,
    network.package
  ]);
  expect(loaded[0]).toBe(loaded[2]);
  expect(loaded[0]).not.toBe(loaded[1]);
  await expect(
    loadPipelineOperators({
      version: 1,
      stages: [...stages, {operator: network, via: {output: 'fake', input: 'fake'}}]
    })
  ).rejects.toThrow(/Stage 4.*connection/);
});

it('resolves every catalogued operator and helper through its public entry point', async () => {
  const operators = queryGPUAnalysisOperators({includeHelpers: true});
  const packages = new Set(operators.map(operator => operator.package));
  let contributors = 0;
  for (const entry of operators) {
    const loaded = await loadAnalysisOperator(entry);
    expect(loaded.descriptor).toBe(entry);
    expect(loaded.name).toBe(entry.exportName);
    if (loaded.kind === 'Command contributor') contributors++;
  }
  expect(packages.size).toBeGreaterThanOrEqual(11);
  expect(contributors).toBeGreaterThan(900);
  console.info(
    `Resolved ${operators.length} exports from ${packages.size} entry points including ${contributors} command contributors`
  );
}, 90000);

it('loads the same recipe as a direct import and rejects unknown identities', async () => {
  const packageName = '@luma-contributors/analysis/gpu-terrain';
  const {addUrbanSurfaceRecipe} = await import('@luma-contributors/analysis/gpu-terrain');
  const loaded = await loadAnalysisOperator({
    package: packageName,
    exportName: 'addUrbanSurfaceRecipe'
  });
  expect(loaded.implementation).toBe(addUrbanSurfaceRecipe);
  await expect(
    loadAnalysisOperator({package: packageName, exportName: 'constructor'})
  ).rejects.toThrow('Unknown analysis operator');
  await expect(
    loadAnalysisOperator({
      package: '@luma-contributors/analysis/gpu-network',
      exportName: 'addUrbanSurfaceRecipe'
    })
  ).rejects.toThrow('Unknown analysis operator');
});

it('rejects a command alias even when the catalog resolves it to a recipe descriptor', async () => {
  const packageName = '@luma-contributors/analysis/gpu-terrain';
  const alias = {package: packageName, exportName: 'gpuUrbanSurfaceRecipe'} as const;
  const lookup =
    vi.fn<typeof import('@luma-contributors/analysis/catalog').getGPUAnalysisOperator>();
  // Model the source catalog's alias lookup when installed build output predates aliases.
  vi.doMock('@luma-contributors/analysis/catalog', async importOriginal => {
    const catalog = await importOriginal<typeof import('@luma-contributors/analysis/catalog')>();
    const descriptor = catalog.getGPUAnalysisOperator({
      package: packageName,
      exportName: 'addUrbanSurfaceRecipe'
    });
    expect(descriptor?.exportName).toBe('addUrbanSurfaceRecipe');
    lookup.mockReturnValue(descriptor);
    return {...catalog, getGPUAnalysisOperator: lookup};
  });
  try {
    await expect(loadAnalysisOperator(alias)).rejects.toThrow(
      `Unknown analysis operator ${packageName}:gpuUrbanSurfaceRecipe`
    );
    expect(lookup).toHaveBeenCalledExactlyOnceWith(alias);
  } finally {
    vi.doUnmock('@luma-contributors/analysis/catalog');
  }
});

it('resolves string and symbol loaders while skipping non-enumerable module metadata', async () => {
  const symbolName = Symbol('second operator');
  const loadSecond = vi.fn(async () => 2);
  const buildCompleted = new Error('Operator bindings inspected');
  const loaders = Object.defineProperties(
    {first: async () => 'first', [symbolName]: loadSecond},
    {
      [symbolName]: {enumerable: false},
      [Symbol.toStringTag]: {value: 'Module'},
      __esModule: {value: true}
    }
  );
  const pipeline = defineOperatorPipeline({
    id: 'operator-loader-keys',
    operators: loaders,
    build({operators}) {
      expect(operators.first).toBe('first');
      expect(operators[symbolName]).toBe(2);
      expect(Reflect.ownKeys(operators)).toEqual(['first', symbolName]);
      // End the build here so checking loader bindings needs no GPU.
      throw buildCompleted;
    }
  });
  const device = {type: 'webgpu', isLost: false} as Device;
  await expect(pipeline.create(device, undefined)).rejects.toBe(buildCompleted);
  expect(loadSecond).toHaveBeenCalledOnce();
});
