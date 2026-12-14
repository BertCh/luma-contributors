// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, test} from 'vitest';
import {processingTools} from '../src/workspace/processing/registry';

const CONTIGUITY_CONTRIBUTORS = ['GPUContiguityWeights', 'GPUSpatialWeightsTransform'];
const LOCAL_INFERENCE_CONTRIBUTORS = ['GPULocalPermutationTest', 'GPUMultipleTestingAdjustment'];

// These native engines delegate to sessions. Their tool metadata can also list discovery recipes.
const SESSION_CONTRIBUTORS: Readonly<Record<string, readonly string[] | undefined>> = {
  'getis-ord': [...CONTIGUITY_CONTRIBUTORS, 'GPUHotSpotAnalysis', ...LOCAL_INFERENCE_CONTRIBUTORS],
  'global-spatial': [...CONTIGUITY_CONTRIBUTORS, 'GPUGlobalSpatialStatistics'],
  'kriging-with-diagnostics': ['GPUKriging'],
  'local-moran': [...CONTIGUITY_CONTRIBUTORS, 'GPULocalMoran', ...LOCAL_INFERENCE_CONTRIBUTORS],
  'rate-clusters': [
    'GPUEmpiricalBayesRates',
    'gpuExpression',
    ...CONTIGUITY_CONTRIBUTORS,
    'GPULocalMoran',
    ...LOCAL_INFERENCE_CONTRIBUTORS
  ]
};

test('the engine guide lists every Toolbox tool once, in alphabetical order', () => {
  const guide = readFileSync(new URL('../ENGINES.md', import.meta.url), 'utf8');
  const tableRows = guide
    .split('\n')
    .filter(line => line.startsWith('|'))
    .slice(2);
  const documentedIds = tableRows.map(row => /^\| `([^`]+)` \|/.exec(row)?.[1]);
  const toolboxOrder = [...processingTools].sort((first, second) =>
    first.name.localeCompare(second.name)
  );

  expect(documentedIds).toEqual(toolboxOrder.map(tool => tool.id));

  for (const [index, tool] of toolboxOrder.entries()) {
    const row = tableRows[index];
    const [, name, webgpu] = row.slice(2, -2).split(' | ');
    expect(name).toBe(tool.name.replaceAll('*', '\\*'));
    const contributors = Array.from(webgpu.matchAll(/`([^`]+)`/g), match => match[1]);
    expect(contributors, tool.id).toEqual(
      SESSION_CONTRIBUTORS[tool.id] ?? tool.engines?.WebGPU?.contributors ?? []
    );
    for (const engine of ['WebGPU', 'CPU'] as const) {
      const difference = tool.engines?.[engine]?.difference;
      if (difference) expect(row).toContain(engine + ' “' + difference + '”');
    }
  }
});

test('the engine guide describes where WebGPU rate clustering and kriging run their stages', () => {
  const guide = readFileSync(new URL('../ENGINES.md', import.meta.url), 'utf8');

  expect(guide).toMatch(
    /\| `rate-clusters` \|[^|]+\| `GPUEmpiricalBayesRates` and `gpuExpression` smooth and scale rates/
  );
  expect(guide).toMatch(/\| `kriging-with-diagnostics` \|[^|]+\|[^|]+Host leave-one-out summaries/);
});
