// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {getToolInput} from '../src/workspace/processing/history';
import {describeTool, prepareTool} from '../src/workspace/processing/assistant-tools';
import {networkSamples} from '../src/workspace/processing/network';
import {motionSamples} from '../src/workspace/processing/motion';
import {
  findCompatibleInput,
  getToolEngines,
  searchTools
} from '../src/workspace/processing/tool-search';
import {processingTools} from '../src/workspace/processing/tools';

const layers = [...networkSamples, ...motionSamples].map((sample, index) =>
  createLayer(sample, String(index))
);
const streets = getToolInput(layers[0], layers);
const zones = getToolInput(layers[4], layers);

test('tool search matches GIS terms and questions without substituting a different join', () => {
  for (const [query, expected] of [
    ['how do I make a buffer?', 'buffer'],
    ['HEAT MAP', 'density-surface'],
    ['nearest neighbour', 'nearest'],
    ['find clusters', 'dbscan'],
    ['bridge closure', 'network-disruption'],
    ['GPUKernelDensity', 'density-surface'],
    ['Local Moran’s I', 'local-moran']
  ]) {
    expect(searchTools(processingTools, query)[0]?.id, query).toBe(expected);
  }
  expect(
    searchTools(processingTools, 'spatial join')
      .map(tool => tool.id)
      .sort()
  ).toEqual(['join', 'join-areas']);
  expect(searchTools(processingTools, 'nonexistent')).toEqual([]);
});

test('engine listings include both implementations and support older tool definitions', () => {
  const tool = processingTools.find(item => item.id === 'extract')!;
  expect(getToolEngines({...tool, engine: 'CPU', engines: undefined})).toEqual(['CPU']);
  const implementation = {run: tool.run};
  expect(getToolEngines({...tool, engines: {WebGPU: implementation}})).toEqual(['WebGPU']);
  expect(getToolEngines({...tool, engines: {CPU: implementation, WebGPU: implementation}})).toEqual(
    ['WebGPU', 'CPU']
  );
});

test('a suggested input preserves the active selection and cannot silently clear filters', () => {
  const density = processingTools.find(tool => tool.id === 'density-surface')!;
  const active = {...getToolInput(layers[1], layers), rows: [1]};
  expect(findCompatibleInput(density, zones, active)).toBe(active);
  const empty = {...active, rows: []};
  expect(findCompatibleInput(density, zones, empty)?.layer).toBe(layers[2]);
  expect(findCompatibleInput(density, empty, empty)).toBeUndefined();
});

test('inactive settings stay out of reusable WebMCP defaults across network cost modes', () => {
  const toolId = 'network-disruption';
  const estimated = describeTool(streets, toolId);
  expect(estimated.defaults).not.toHaveProperty('minutes');
  expect(estimated.fields.find(field => field.key === 'minutes')?.active).toBe(false);
  expect(prepareTool(streets, toolId, estimated.defaults).values).toMatchObject({speed: 30});
  const measured = describeTool(streets, toolId, {cost: 'field'});
  expect(measured.defaults).not.toHaveProperty('speed');
  expect(prepareTool(streets, toolId, measured.defaults).values).toMatchObject({
    minutes: 'minutes'
  });
  expect(() => prepareTool(streets, toolId, {cost: 'field', speed: 30})).toThrow(/inactive/);
});

test('inspecting a different observation layer rebinds the dependent field before validation', () => {
  const toolId = 'distribution-by-zone';
  const target = layers[2].id;
  expect(describeTool(zones, toolId).defaults).toMatchObject({field: 'capacity'});
  const description = describeTool(zones, toolId, {target});
  expect(description.defaults).toMatchObject({target, field: 'residents'});
  expect(description.fields.find(field => field.key === 'field')?.options).toEqual([
    {label: 'residents', value: 'residents'}
  ]);
  expect(prepareTool(zones, toolId, {target}).values).toEqual(description.defaults);
  expect(() => prepareTool(zones, toolId, {field: 'capacity', target})).toThrow(/valid option/);
});
