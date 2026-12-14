// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {
  getRecipeInput,
  getRecipePresets,
  loadMapRecipe,
  type MapRecipe,
  planRecipe,
  type RecipeTrace,
  replaceStep,
  runMapRecipe,
  saveMapRecipe
} from '../src/workspace/recipe';
import {RecipeStudio} from '../src/workspace/recipe-studio';
import {createLayer} from '../src/workspace/session';

const layer = createLayer(
  {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,value\n0,0,3\n1,0,10\n1,1,\n2,0,6')
  },
  'sites'
);

test('studio exposes a point recipe and requires a run before publishing', () => {
  const markup = renderToStaticMarkup(
    createElement(RecipeStudio, {layer, rows: [0, 1], onPublish: () => {}, onClose: () => {}})
  );
  expect(markup).toContain('Rank occupied cells');
  expect(markup).toContain('Input preview');
  expect(markup).toContain('2 of 4 features');
  expect(markup).toMatch(/disabled="">Publish layer/);
});

test('recipe presets and choices follow finite, varying fields in matching rows', () => {
  const observations = createLayer(
    {
      name: 'Observations',
      features: parseMapFeatures('lon,lat,active,other\n0,0,1,3\n1,0,,5\n1,1,,5\n2,0,,'),
      style: {field: 'active'}
    },
    'observations'
  );
  const filtered = getRecipeInput(observations, [1, 2]);
  const {next} = planRecipe(filtered, []);
  expect(next.options.rank).toEqual(['other']);
  expect(next.options.lag).toEqual(['other']);
  expect(next.operations).not.toContain('standardize');
  expect(getRecipePresets(observations, filtered).map(preset => preset.steps[0])).toContainEqual({
    type: 'lag',
    field: 'other',
    meters: 100000
  });
  expect(planRecipe(getRecipeInput(observations, [1]), []).next.operations).not.toContain('lag');
  expect(planRecipe(getRecipeInput(observations, [3]), []).next.operations).toEqual([
    'extract',
    'centers',
    'grid',
    'buffer'
  ]);
  const empty = renderToStaticMarkup(
    createElement(RecipeStudio, {layer, rows: [], onPublish: () => {}, onClose: () => {}})
  );
  expect(empty).toContain('No matching features');
  expect(empty).toMatch(/disabled="">Run recipe/);
});

test('steps consume the previous geometry and fields, including null areas on lines', async () => {
  const mixed = createLayer(
    {
      name: 'Roads and sites',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [1, 0]
            ]
          },
          properties: {areaSquareMeters: 7}
        },
        layer.features[0]
      ]
    },
    'mixed'
  );
  const lines = getRecipeInput(mixed, [0]);
  expect(getRecipePresets(mixed, lines)[0].name).toBe('Rank by length');
  expect(planRecipe(lines, [{type: 'measure'}]).next.options.rank).toEqual(['lengthMeters']);
  const recipe: MapRecipe = {
    name: 'Count road centers',
    steps: [{type: 'centers'}, {type: 'grid', meters: 500}, {type: 'rank', field: 'count'}]
  };
  const {stages, next} = planRecipe(lines, recipe.steps);
  expect(stages.map(stage => stage.issue)).toEqual(['', '', '']);
  expect(stages[0].operations).not.toContain('grid');
  expect(stages[1].operations).not.toContain('measure');
  expect(stages[2].fields).toEqual(['count']);
  expect(next.operations).toContain('measure');
  expect(next.operations).not.toContain('grid');
  const {preview} = await runMapRecipe(mixed, recipe, [0]);
  expect(next.options.rank).toEqual(['Rank · count']);
  expect(next.options.filter?.slice().sort()).toEqual(preview.keys.slice().sort());
});

test('a reordered or incompatible recipe can be repaired without losing the selected steps', () => {
  const input = getRecipeInput(layer);
  const recipe = loadMapRecipe(
    saveMapRecipe({
      name: 'Imported',
      steps: [{type: 'grid', meters: 10}, {type: 'measure'}, {type: 'rank', field: 'value'}]
    })
  );
  const [grid, measure, rank] = recipe.steps;
  const reordered = planRecipe(input, [measure, grid, rank]);
  expect(reordered.stages[0].issue).toMatch(/lines or polygons/);
  expect(reordered.stages[2].issue).toMatch(/numeric field/);
  const repaired = replaceStep(recipe.steps, 2, {type: 'rank', field: 'areaSquareMeters'}, input);
  expect(planRecipe(input, repaired).stages.every(stage => !stage.issue)).toBe(true);
  expect(planRecipe(input, [...repaired, repaired[2]]).stages[3].issue).toMatch(/already exists/);
});

test('map recipes use input row order once, then rank only the retained rows', async () => {
  const recipe: MapRecipe = {
    name: 'Rank retained',
    steps: [
      {type: 'filter', field: 'value', operator: 'atLeast', value: 4},
      {type: 'rank', field: 'value'}
    ]
  };
  const document = saveMapRecipe(recipe);
  expect(document).not.toContain(layer.name);
  const restored = loadMapRecipe(document);
  expect(restored).toEqual(recipe);
  const {dataset, trace, preview} = await runMapRecipe(layer, restored, [1, 3, 0, 2]);
  expect(preview.style.field).toEqual('Rank · value');
  expect(dataset.features.map(feature => feature.properties['Rank · value'])).toEqual([2, 1]);
  expect(dataset.name).toBe(recipe.name);
  expect(layer.features[1].properties).not.toHaveProperty('Rank · value');
  expect(trace).toMatchObject([
    {step: 1, input: 4, output: 2},
    {step: 2, input: 2, output: 2}
  ]);
  expect(trace.every(entry => entry.milliseconds >= 0)).toBe(true);
});

test('changing a neighborhood radius updates calculated fields downstream', async () => {
  const preset = getRecipePresets(layer).find(recipe => recipe.steps[0].type === 'lag')!;
  const steps = replaceStep(
    preset.steps,
    0,
    {type: 'lag', field: 'value', meters: 120000},
    getRecipeInput(layer)
  );
  expect(steps[1]).toMatchObject({right: 'Neighbor mean (120000 m) · value'});
  const {dataset} = await runMapRecipe(layer, {...preset, steps}, [3, 1, 0]);
  expect(dataset.features.map(feature => feature.properties['Local difference'])).toEqual([
    -4, 5.5, -7
  ]);
});

test('grid and polygon presets use the new geometry and attribute schema', async () => {
  const {preview} = await runMapRecipe(layer, getRecipePresets(layer)[0], [3, 1]);
  expect(preview.kind).toBe('polygon');
  expect(preview.keys).toEqual(['count', 'Rank · count']);
  const {dataset} = await runMapRecipe(preview, getRecipePresets(preview)[0]);
  expect(dataset.style?.field).toBe('Rank · areaSquareMeters');
});

test('failure traces retain successful counts and locate invalid downstream steps', async () => {
  const trace: RecipeTrace[] = [];
  await expect(
    runMapRecipe(
      layer,
      {
        name: 'Invalid',
        steps: [
          {type: 'grid', meters: 1000},
          {type: 'rank', field: 'value'}
        ]
      },
      undefined,
      {onStep: entry => trace.push(entry)}
    )
  ).rejects.toThrow(/Step 2.*value/);
  expect(trace).toMatchObject([
    {input: 4, output: 4},
    {step: 2, error: expect.stringContaining('value')}
  ]);
  await expect(runMapRecipe(layer, getRecipePresets(layer)[0], [4])).rejects.toThrow(
    /unknown rows/
  );
  await expect(runMapRecipe(layer, getRecipePresets(layer)[0], [])).rejects.toThrow(/feature/);
});

test('an aborted run never returns a publishable dataset', async () => {
  const controller = new AbortController();
  const steps: number[] = [];
  await expect(
    runMapRecipe(layer, getRecipePresets(layer)[0], undefined, {
      signal: controller.signal,
      onStep: entry => {
        steps.push(entry.step);
        controller.abort();
      }
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  expect(steps).toEqual([1]);
});

test('recipe documents reject unknown operations, unsafe formulas and invalid arguments', () => {
  const recipe = {type: 'luma-map-recipe', version: 1, name: 'Imported'};
  for (const steps of [
    [],
    [{type: 'join'}],
    [{type: 'rank', field: ' '}],
    [{type: 'buffer', meters: -1}],
    [{type: 'extract', data: [1]}],
    [{type: '__proto__'}],
    [{type: 'filter', field: 'value', operator: 'atLeast', value: '1'}],
    [{type: 'calculate', operator: 'constructor', field: 'derived', left: 'a', right: 'b'}],
    Array(17).fill({type: 'extract'})
  ]) {
    expect(() => loadMapRecipe(JSON.stringify({...recipe, steps}))).toThrow();
  }
  expect(() =>
    loadMapRecipe(JSON.stringify({...recipe, version: 2, steps: [{type: 'extract'}]}))
  ).toThrow();
});
