// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  GPU_ANALYSIS_WORKFLOW_TEMPLATES,
  queryGPUAnalysisOperators
} from '@luma-contributors/analysis/catalog';
import {
  describeAccess,
  findDiscovery,
  indexDiscovery,
  type DiscoveryFilters
} from '../src/workspace/processing/discovery-index';
import type {ProcessingTool} from '../src/workspace/processing/types';

const tool: ProcessingTool = {
  id: 'density',
  name: 'Local density',
  engine: 'WebGPU',
  group: 'Samples',
  question: 'Where are reports concentrated?',
  description: '',
  output: '',
  fields: [],
  templates: ['density-surface'],
  contributors: ['GPUKernelDensity', 'addVisibilityGraphRecipe'],
  run() {
    throw new Error('Discovery cannot run a tool');
  }
};
const index = indexDiscovery([tool]);
const kernel = index.methods.find(method => method.operator.exportName === 'GPUKernelDensity')!;
const issues = new Map([[tool.id, undefined]]);
const examples = new Set([kernel.id]);
function find(filters: Partial<DiscoveryFilters>) {
  return findDiscovery(
    index,
    {query: '', access: '', packageName: '', question: '', ...filters},
    issues,
    examples
  );
}

test('every exported workflow has a distinct guide linked to a known operator', () => {
  const {guides, operators, helpers} = find({});
  expect(guides.map(item => item.id).sort()).toEqual(
    GPU_ANALYSIS_WORKFLOW_TEMPLATES.map(item => item.id).sort()
  );
  expect(guides.filter(item => !item.method).map(item => item.id)).toEqual([]);
  expect(guides[0].id).toBe('density-surface');
  expect(helpers.length).toBeGreaterThan(0);
  expect(helpers.every(item => item.operator.role === 'helper')).toBe(true);
  expect(operators.every(item => item.operator.role !== 'helper')).toBe(true);
  expect(new Set([...helpers, ...operators].map(item => item.id)).size).toBe(
    queryGPUAnalysisOperators({includeHelpers: true}).length
  );
});

test('related tools are explicit and an example never enables execution', () => {
  expect(describeAccess(kernel, new Map())).toBe('input');
  expect(describeAccess(kernel, new Map([[tool.id, 'Choose points.']]))).toBe('input');
  expect(describeAccess(kernel, issues)).toBe('map');
  expect(find({access: 'map'}).operators.map(item => item.id)).toEqual([kernel.id]);
  expect(find({access: 'example'}).guides.map(item => item.id)).toEqual(['density-surface']);
  expect(find({access: 'host'}).guides.every(item => !item.tools.length)).toBe(true);
  expect(find({query: 'Where are reports'}).guides[0].id).toBe('density-surface');
});

test('task aliases, exact export, workflow question and package facets refine results', () => {
  expect(find({query: 'vapour pressure deficit'}).operators[0].operator.exportName).toBe(
    'GPURasterDailyVaporPressure'
  );
  expect(find({query: 'GPUKernelDensity'}).operators[0].id).toBe(kernel.id);
  expect(find({question: 'value-where-unmeasured'}).guides.map(item => item.id)).toEqual([
    'idw-surface',
    'kriging-with-diagnostics'
  ]);
  expect(find({question: 'value-where-unmeasured'}).helpers.length).toBe(0);
  expect(
    find({packageName: '@luma-contributors/analysis/gpu-network'}).guides.map(item => item.id)
  ).toEqual(['drive-time-catchments', 'network-disruption', 'track-quality', 'drive-time-bands']);
  expect(find({query: 'GPUParameterBuffer'}).helpers[0].operator.exportName).toBe(
    'GPUParameterBuffer'
  );
});

test('a reused export name requires an explicit package to show a related map tool', () => {
  const duplicates = find({query: 'addVisibilityGraphRecipe'}).operators.filter(
    item => item.operator.exportName === 'addVisibilityGraphRecipe'
  );
  expect(duplicates.length).toBe(2);
  expect(duplicates.every(item => item.tools.length === 0)).toBe(true);
  expect(find({query: duplicates[0].id}).operators.map(item => item.id)).toEqual([
    duplicates[0].id
  ]);
  const qualified = indexDiscovery([{...tool, templates: [], contributors: [duplicates[0].id]}]);
  expect(qualified.methods.filter(item => item.tools.length).map(item => item.id)).toEqual([
    duplicates[0].id
  ]);
});
