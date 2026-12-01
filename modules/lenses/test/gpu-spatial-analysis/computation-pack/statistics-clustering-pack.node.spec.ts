// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {GPUHDBSCAN} from '../../../../analysis/src/gpu-spatial-analysis/spatial-clustering/gpu-hierarchical-density-clustering';
import * as hierarchicalDensityKernels from '../../../../analysis/src/gpu-spatial-analysis/spatial-clustering/hierarchical-density-clustering-kernels';
import {STATISTICS_CLUSTERING_OPERATORS} from '../../../src/gpu-spatial-analysis/computation-pack/operators/statistics-clustering';
import {
  expectFormulaBindingsExist,
  expectFormulaBindingsOnNodes,
  expectSpatialEntryWellFormed
} from './formula-bindings';

const SOURCE_ROOT = 'modules/analysis/src/gpu-spatial-analysis';
const CLUSTERING_ROOT = `${SOURCE_ROOT}/spatial-clustering`;

/** Element → the files whose WGSL generators contain the identifiers its curated formula binds. */
const kernelSources: Record<string, string[]> = {
  GPURoseStatistic: [`${SOURCE_ROOT}/geographic-distribution/gpu-rose-statistic.ts`],
  GPUDBSCAN: [`${CLUSTERING_ROOT}/spatial-clustering-kernels.ts`],
  GPUSpatialKMeans: [`${CLUSTERING_ROOT}/gpu-spatial-kmeans.ts`],
  GPUGroupGeometry: [`${SOURCE_ROOT}/group-geometry/gpu-group-geometry.ts`],
  GPUGroupConvexHull: [`${SOURCE_ROOT}/group-geometry/gpu-group-convex-hull.ts`],
  GPUSimilarLocations: [`${SOURCE_ROOT}/similar-locations/gpu-similar-locations.ts`],
  GPULocalOutlierFactor: [`${SOURCE_ROOT}/outlier-detection/gpu-local-outlier-factor.ts`],
  GPUEmergingHotSpots: [
    `${SOURCE_ROOT}/emerging-hot-spots/gpu-emerging-hot-spots.ts`,
    `${SOURCE_ROOT}/emerging-hot-spots/emerging-hot-spot-trend-wgsl.ts`
  ],
  addSpaceTimeHotSpotsRecipe: [
    `${SOURCE_ROOT}/recipes/space-time-hot-spots-recipe.ts`,
    'modules/analysis/src/dataframe-analysis/period-index/gpu-period-index.ts'
  ]
};

test('the clustering table holds exactly the directions, clustering, groups, similarity, outlier and space-time elements', () => {
  expect(Object.keys(STATISTICS_CLUSTERING_OPERATORS).sort()).toEqual(
    [...Object.keys(kernelSources), 'GPUHDBSCAN'].sort()
  );
});

for (const [name, entry] of Object.entries(STATISTICS_CLUSTERING_OPERATORS)) {
  if (name === 'GPUHDBSCAN') continue;
  test(`${name}: statistics clustering pack and curated kernel bindings`, () => {
    expectSpatialEntryWellFormed(`statistics/${name}`, entry);
    if ('formula' in entry.formula) return;
    expect(kernelSources[name], `Add ${name}'s WGSL generator sources`).toBeDefined();
    expectFormulaBindingsExist(entry.formula, kernelSources[name]);
  });
}

test('GPUHDBSCAN: formula bindings belong to the declared compact kernels', () => {
  const entry = STATISTICS_CLUSTERING_OPERATORS['GPUHDBSCAN'];
  expectSpatialEntryWellFormed('statistics/GPUHDBSCAN', entry);
  if ('formula' in entry.formula) throw new Error('HDBSCAN requires a curated formula');
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const rows = 4;
    const clustering = new GPUHDBSCAN({
      positions: createTransientView(graph, 'positions', 'float32x2', rows),
      minimumSamples: 2,
      minimumClusterSize: 2,
      output: {
        labels: createTransientView(graph, 'labels', 'uint32', rows),
        coreDistances: createTransientView(graph, 'core-distances', 'float32', rows)
      }
    });
    expectFormulaBindingsOnNodes(
      entry.formula,
      clustering.getCommandNodes(graph),
      {
        coreDistance: `${clustering.id}-bvh-core`,
        minimumSamples: `${clustering.id}-bvh-core`,
        mutual: `${clustering.id}-search-0`,
        stability: `${clustering.id}-selection-candidates`,
        birth: `${clustering.id}-cluster-info`
      },
      {
        mutual: identifier =>
          new RegExp(
            String.raw`\blet\s+${identifier}\s*=\s*bitcast<u32>\s*\(\s*` +
              String.raw`max\s*\(\s*max\s*\(\s*core\s*,\s*otherCore\s*\)\s*,\s*` +
              String.raw`getPairDistance\s*\(\s*index\s*,\s*other\s*\)\s*\)\s*\)\s*;`
          )
      }
    );
  } finally {
    device.destroy();
  }
});

test('GPUHDBSCAN: the shared kernel module omits the retired BVH and comparison-only factories', () => {
  const exportedNames = Object.keys(hierarchicalDensityKernels);
  expect(exportedNames).not.toContain('createHierarchicalDensityNodeDataNode');
  expect(exportedNames).not.toContain('createHierarchicalDensityLeafFlagsNode');
  expect(exportedNames).not.toContain('createHierarchicalDensitySearchNode');
  expect(exportedNames).not.toContain('createHierarchicalDensityCoreNode');
  expect(exportedNames).not.toContain('createHierarchicalDensityPointerInitNode');
  expect(exportedNames).not.toContain('createHierarchicalDensityClusterInfoNode');
  expect(exportedNames).not.toContain('createHierarchicalDensityContributionsNode');
});

test('clustering elements declare unique choices and planar guards carry projected metadata', () => {
  for (const [name, entry] of Object.entries(STATISTICS_CLUSTERING_OPERATORS)) {
    const names = entry.choices.map(choice => choice.name);
    expect(new Set(names).size, name).toBe(names.length);
    if (entry.guards.includes('coordinate-model')) {
      expect(entry.metadata?.['coordinateModel'], name).toBe('projected');
    }
  }
  expect(
    STATISTICS_CLUSTERING_OPERATORS['GPUEmergingHotSpots'].choices.map(choice => choice.name)
  ).toContain('pCorrection');
});
