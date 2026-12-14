// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {Discovery} from '../src/workspace/processing/discovery';
import {indexDiscovery} from '../src/workspace/processing/discovery-index';
import {processingTools} from '../src/workspace/processing/registry';
import {createLayer} from '../src/workspace/session';
import {parseMapFeatures} from '../src/map/features';

test('workflow and contributor links resolve in both directions without guessing from geometry', () => {
  const {guides, methods} = indexDiscovery(processingTools);
  expect(guides.filter(guide => !guide.tools.length).map(guide => guide.id)).toEqual([]);
  for (const guide of guides) {
    expect(guide.method?.tools).toEqual(expect.arrayContaining(guide.tools));
  }
  const unlinked: string[] = [];
  for (const tool of processingTools) {
    for (const name of tool.contributors ?? []) {
      if (
        !methods.some(
          entry =>
            (entry.operator.exportName === name || entry.id === name) && entry.tools.includes(tool)
        )
      ) {
        unlinked.push(tool.id + ' → ' + name);
      }
    }
    for (const id of tool.templates ?? []) {
      if (!guides.some(entry => entry.id === id && entry.tools.includes(tool))) {
        unlinked.push(tool.id + ' → ' + id);
      }
    }
  }
  expect(unlinked).toEqual([]);
});

test('workflow browser separates tool and example provenance and exposes unmet input requirements', () => {
  const layer = createLayer(
    {name: 'Observations', features: parseMapFeatures('lon,lat,name\n-1,50,A\n-2,52,B')},
    'observations'
  );
  const action = vi.fn();
  function render(query: string) {
    return renderToStaticMarkup(
      createElement(Discovery, {
        input: {layer, layers: [layer], rows: [1], kind: 'point'},
        hasExample: identity => identity.exportName === 'GPUKernelDensity',
        onInspect: action,
        onSelect: action,
        onPlan: action,
        initialQuery: query
      })
    );
  }
  const guide = render('density-surface');
  expect(guide).toContain('Workflow inputs');
  expect(guide).toContain('Observations');
  expect(guide).toContain('1 / 2 rows');
  expect(guide).toContain('Kernel density');
  expect(guide).toContain('Examples use their own sample data');
  const exact = render('GPUKernelDensity');
  expect(exact).toContain('Developer contract');
  expect(exact).toContain('Add to pipeline');
  expect(exact).toContain('Inspect &amp; try example');
  const disruption = render('network-disruption');
  expect(disruption).toContain('Choose a line layer.');
  expect(disruption).toContain('<small>WebGPU / CPU</small>');
  expect(render('GPUParameterBuffer')).toContain('This building block needs a host application');
  expect(render('no matching section or entry anywhere')).toContain('Reset search');
  expect(action).not.toHaveBeenCalled();
});
