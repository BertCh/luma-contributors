// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {type ContributorParameter, ParameterControls} from '../src/workbench/parameter-controls';

const radius: ContributorParameter = {
  id: 'radius',
  label: 'Radius',
  min: -1,
  max: 1,
  step: 0.1,
  default: 0.5,
  unit: 'km'
};

function renderControls(
  parameters: readonly ContributorParameter[],
  values: Record<string, number> = {},
  disabled = false
) {
  const onChange = vi.fn();
  const markup = renderToStaticMarkup(
    createElement(ParameterControls, {parameters, values, disabled, onChange})
  );
  expect(onChange).not.toHaveBeenCalled();
  return markup;
}

test('a missing value uses the default and labels both inputs with the unit', () => {
  const markup = renderControls([radius]);
  expect(markup).toContain('>Parameters</h3>');
  expect(markup).toMatch(/aria-label="Reset parameters" disabled/);
  expect(markup).toMatch(/<label for="([^"]+)">Radius<\/label>.*id="\1" type="range"/);
  expect(markup).toContain('aria-label="Radius value (km)"');
  expect(markup).toContain('aria-valuetext="0.5 km"');
  expect(markup.match(/value="0.5"/g)).toHaveLength(2);
});

test('a scene default between slider ticks stays exact until edited', () => {
  const markup = renderControls([{...radius, min: 0.1, max: 0.6, step: 0.02, default: 0.25}]);
  expect(markup.match(/value="0.25"/g)).toHaveLength(2);
  expect(markup.match(/step="any"/g)).toHaveLength(2);
});

test.each([
  [0, 1, 0.1, 0.1 + 0.2],
  [1, 2, 0.01, 1.005],
  [-0.025, 1, 0.05, 0],
  [0, 1, 2.5e-7, 7.4e-7],
  [0, 1, 0.02, 23 / 77]
])('both inputs preserve exact values within [%s, %s] step %s for %s', (min, max, step, value) => {
  const markup = renderControls([{...radius, min, max, step}], {radius: value});
  expect(markup.split(`value="${value}"`)).toHaveLength(3);
  expect(markup.match(/step="any"/g)).toHaveLength(2);
});

test.each([
  [0, 1, 0.3, 4, 0.9],
  [-1, 1, 0.1, -4, -1],
  [-1, 1, 0.1, 0, 0]
])('both inputs fall back to the grid for invalid values and use it for on-grid settings', (min, max, step, value, expected) => {
  const markup = renderControls([{...radius, min, max, step}], {radius: value});
  expect(markup.split(`value="${expected}"`)).toHaveLength(3);
});

test('only boolean pairs become switches, respecting their declared order and disabled state', () => {
  const parameter = {min: 0, max: 1, step: 1, default: 0};
  const markup = renderControls(
    [
      {...parameter, id: 'mask', label: 'Mask', options: ['Off', 'On']},
      {...parameter, id: 'wrap', label: 'Wrap', options: ['true', 'false']},
      {...parameter, id: 'method', label: 'Method', options: ['nearest', 'bilinear']},
      radius
    ],
    {mask: 1, method: 1},
    true
  );
  expect(markup.match(/role="switch" aria-checked="true"/g)).toHaveLength(2);
  expect(markup).toContain('<option value="1" selected="">bilinear</option>');
  expect(markup.match(/disabled=""/g)).toHaveLength(6);
});

test('numeric controls honor the declared domain independently of the edit step', () => {
  const integer = {...radius, min: 20, max: 300, step: 10, default: 220};
  const values = {radius: 220.5};
  expect(renderControls([integer], values)).not.toContain('value="220.5"');
  expect(renderControls([{...integer, valueDomain: 'continuous'}], values)).toContain(
    'value="220.5"'
  );
  expect(renderControls([{...radius, valueDomain: 'grid'}], {radius: 0.25})).not.toContain(
    'value="0.25"'
  );
});
