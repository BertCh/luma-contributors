// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {page} from 'vitest/browser';
import type {MapFeature} from '../src/map/features';
import {runMapOperation} from '../src/workspace/map-execution';
import {SpatialTools} from '../src/workspace/panels';
import {createLayer} from '../src/workspace/session';

vi.mock('../src/workspace/map-execution', {spy: true});

const point: MapFeature = {
  type: 'Feature',
  properties: {'': 7, score: 12},
  geometry: {type: 'Point', coordinates: [0, 0]}
};
const area: MapFeature = {
  type: 'Feature',
  properties: {},
  geometry: {
    type: 'Polygon',
    coordinates: [
      [
        [-1, -1],
        [1, -1],
        [1, 1],
        [-1, 1],
        [-1, -1]
      ]
    ]
  }
};
const points = createLayer({name: 'Points', features: [point]}, 'points');
const areas = createLayer({name: 'Areas', features: [area]}, 'areas');

async function openTools(layer: typeof points, operation: 'join' | 'catchment') {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const onAdd = vi.fn();
  const onError = vi.fn();
  const {runMapOperation: runActual} = await vi.importActual<
    typeof import('../src/workspace/map-execution')
  >('../src/workspace/map-execution');
  const run = vi.mocked(runMapOperation);
  run.mockClear();
  run.mockImplementation((source, request, rows, options) =>
    runActual(source, request, rows, {...options, engine: 'CPU'})
  );
  onTestFinished(() => {
    root.unmount();
    host.remove();
    run.mockImplementation(runActual);
  });
  flushSync(() =>
    root.render(
      createElement(SpatialTools, {
        layer,
        layers: [layer, layer === areas ? points : areas],
        rows: [0],
        initialOperation: operation,
        onAdd,
        onError
      })
    )
  );
  async function runAnalysis() {
    const previous = onAdd.mock.calls.length;
    await page.getByRole('button', {name: 'Run analysis', exact: true}).click();
    await vi.waitFor(() => {
      expect(onError).toHaveBeenLastCalledWith('');
      expect(onAdd).toHaveBeenCalledTimes(previous + 1);
    });
    return onAdd.mock.lastCall?.[0].features[0].properties;
  }
  return {run, runAnalysis};
}

test.each([
  points,
  areas
])('a join from $name keeps Count only distinct from a preserved unnamed column', async layer => {
  const {run, runAnalysis} = await openTools(layer, 'join');
  const picker = page.getByRole('combobox', {name: 'Point attribute'});
  await expect.element(picker).toHaveValue('');
  const options = await picker.element();
  expect([...options.querySelectorAll('option')].map(option => option.textContent?.trim())).toEqual(
    ['Count only', 'score']
  );
  const counts = await runAnalysis();
  expect(run.mock.lastCall?.[1]).toMatchObject({type: 'join', field: undefined});
  expect(counts).toMatchObject({count: 1});
  expect(counts).not.toHaveProperty('mean');
  await picker.selectOptions(picker.getByRole('option', {name: 'score', exact: true}));
  const summary = await runAnalysis();
  expect(summary).toMatchObject({count: 1, mean: 12});
});

test('catchment Count only and a supported unnamed numeric field produce different outputs', async () => {
  const {run, runAnalysis} = await openTools(areas, 'catchment');
  await page.getByRole('combobox', {name: 'Target layer'}).selectOptions(points.id);
  const picker = page.getByRole('combobox', {name: 'Target attribute'});
  await expect.element(picker).toHaveValue('');
  const counts = await runAnalysis();
  expect(run.mock.lastCall?.[1]).toMatchObject({type: 'catchment', field: undefined});
  expect(counts).toMatchObject({nearbyCount: 1});
  expect(counts).not.toHaveProperty('nearbySum');
  await picker.selectOptions(picker.getByRole('option', {name: 'Unnamed field', exact: true}));
  const summary = await runAnalysis();
  expect(run.mock.lastCall?.[1]).toMatchObject({type: 'catchment', field: ''});
  expect(summary).toMatchObject({nearbyCount: 1, nearbyValid: 1, nearbySum: 7});
});
