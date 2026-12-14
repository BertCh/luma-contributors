// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {
  type ContributorFrame,
  type ContributorParameter,
  ContributorTools,
  ContributorWorkbench
} from '../src/workbench';
import {
  captureSettings,
  SettingsComparison,
  serializeSettings
} from '../src/workbench/workbench-tools';

const operator = {
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUKernelDensity'
} as const;
const parameters: ContributorParameter[] = [
  {id: 'radius', label: 'Radius', min: 0, max: 5, step: 0.1, default: 0.25, unit: 'km'},
  {id: 'mode', label: 'Mode', min: 0, max: 1, step: 1, default: 0, options: ['Mean', 'Sum']}
];

function renderTools(frame?: ContributorFrame) {
  return renderToStaticMarkup(createElement(ContributorTools, {operator, parameters, frame}));
}

test('the live scene owns the gesture, readout and available actions', () => {
  const frame: ContributorFrame = {
    picture: null,
    ready: true,
    values: {},
    onChange: vi.fn(),
    readout: 'peak 12.3 km',
    gesture: {kind: 'probe', hint: 'inspect peak', isPinned: true, reset: vi.fn(), focus: vi.fn()}
  };
  const markup = renderTools(frame);
  for (const text of [
    'probe gesture',
    'inspect peak',
    'Pinned',
    'peak 12.3 km',
    'Reset gesture',
    'Use arrow keys',
    'Save A',
    'Save B',
    'Export JSON'
  ]) {
    expect(markup).toContain(text);
  }
  const partial = renderTools({
    ...frame,
    readout: undefined,
    gesture: {kind: 'swipe', hint: 'compare surfaces', isPinned: false}
  });
  expect(partial).toContain('compare surfaces');
  expect(partial).not.toMatch(/catalog-readout|Reset gesture|Use arrow keys/);
  expect(renderTools({...frame, gesture: undefined})).toContain('peak 12.3 km');
  for (const preview of [renderTools(), renderTools({...frame, ready: false})]) {
    expect(preview).not.toMatch(/peak 12.3 km|Reset gesture|Save A|Export JSON/);
    expect(preview).toMatch(/aria-label="Reset parameters" disabled/);
  }
});

test('snapshots isolate declared settings and export exact numbers with their units and options', () => {
  const values = {radius: 1.235, mode: 1, hidden: 23};
  const first = captureSettings(parameters, values);
  values.radius = 3;
  expect(first).toEqual({radius: 1.235, mode: 1});
  const second = captureSettings(parameters, {mode: NaN});
  expect(second).toEqual({radius: 0.25, mode: 0});
  const snapshots = {A: first, B: second};
  const exported = JSON.parse(serializeSettings(operator, parameters, snapshots, second));
  expect(exported).toMatchObject({operator, snapshots, current: second});
  expect(exported.parameters[0].unit).toBe('km');
  expect(exported.parameters[1].options).toEqual(['Mean', 'Sum']);
  const comparison = renderToStaticMarkup(
    createElement(SettingsComparison, {
      parameters,
      snapshots,
      current: second
    })
  );
  expect(comparison).toContain('2 of 2 settings differ');
  expect(comparison).toMatch(/1.235 km.*0.25 km.*Sum.*Mean/);
  expect(comparison).not.toContain('Live');
  const single = renderToStaticMarkup(
    createElement(SettingsComparison, {
      parameters,
      snapshots: {B: first},
      current: first
    })
  );
  expect(single).toMatch(/Settings match.*Live.*>B</);
});

test('a matching deep link opens ahead of featured without filtering or starting the scene', () => {
  const featured = [{...operator, exportName: 'GPULocalMoran'}];
  const enabledStates: boolean[] = [];
  const markup = renderToStaticMarkup(
    createElement(ContributorWorkbench, {
      initialSelection: operator,
      featured,
      getPresentation: entry => ({
        title: entry.exportName,
        thumbnail: '/preview.webp',
        renderLive: (_render, enabled) => {
          enabledStates.push(enabled);
          return _render({picture: null, ready: false, values: {}, onChange: vi.fn()});
        }
      })
    })
  );
  expect(enabledStates).toEqual([false]);
  expect(markup).toContain('data-selected="true"');
  expect(markup).toMatch(
    /aria-pressed="true" data-operator="GPUKernelDensity".*data-operator="GPULocalMoran"/
  );
  expect(markup).toMatch(/Focus picture.*Run example.*Preview/);
  const fallback = renderToStaticMarkup(
    createElement(ContributorWorkbench, {
      initialSelection: {...operator, exportName: 'Missing'},
      featured
    })
  );
  expect(fallback).toContain('data-selected="false"');
  expect(fallback).toContain('aria-pressed="true" data-operator="GPULocalMoran"');
});

test('examples with ambiguous export names must designate the qualified catalog entry', () => {
  const exportName = 'addVisibilityGraphRecipe';
  const network = {package: '@luma-contributors/analysis/gpu-network', exportName} as const;
  const spatial = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName
  } as const;
  const examples = [
    {title: 'Ambiguous visibility', operators: [exportName], open: vi.fn()},
    {title: 'Network visibility', operators: [`${network.package}:${exportName}`], open: vi.fn()},
    {title: 'Density example', operators: [operator.exportName], open: vi.fn()}
  ];
  function renderExample(initialSelection: typeof network | typeof spatial | typeof operator) {
    return renderToStaticMarkup(createElement(ContributorWorkbench, {initialSelection, examples}));
  }
  expect(renderExample(network)).toContain('Open Network visibility');
  expect(renderExample(network)).not.toContain('Open Ambiguous visibility');
  expect(renderExample(spatial)).not.toMatch(/Open (Network|Ambiguous) visibility/);
  expect(renderExample(operator)).toContain('Open Density example');
});
