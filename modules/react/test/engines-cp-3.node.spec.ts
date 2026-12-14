// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import getisOrd from '../src/workspace/processing/cpu/getis-ord';
import globalSpatial from '../src/workspace/processing/cpu/global-spatial';
import localMoran from '../src/workspace/processing/cpu/local-moran';
import rateClusters from '../src/workspace/processing/cpu/rate-clusters';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolRun} from '../src/workspace/processing/types';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS} from '../src/workspace/session';

const helperLoads = vi.hoisted(() => ({local: 0, global: 0}));
vi.mock(import('../src/workspace/processing/cpu/cp-3-local'), async importOriginal => {
  helperLoads.local++;
  return importOriginal();
});
vi.mock(import('../src/workspace/processing/cpu/cp-3-global'), async importOriginal => {
  helperLoads.global++;
  return importOriginal();
});
const loadsAtRegistration = {...helperLoads};

function makeRun(
  observations: readonly (number | null)[],
  width = observations.length,
  island?: number
): ToolRun {
  const layer = createLayer(
    {
      name: 'Areas',
      features: observations.map((value, index) => {
        const left = index === island ? 90 : index % width;
        const bottom = Math.floor(index / width);
        return {
          type: 'Feature',
          id: index,
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [left, bottom],
                [left + 1, bottom],
                [left + 1, bottom + 1],
                [left, bottom + 1],
                [left, bottom]
              ]
            ]
          },
          properties: {Value: value, Population: 100}
        };
      })
    },
    'areas'
  );
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: observations.map((_, index) => index),
    values: {
      field: 'Value',
      criterion: 'rook',
      permutations: '999',
      correction: 'Raw',
      alpha: '0.05'
    },
    signal: new AbortController().signal
  };
}

it('registers all four engines before importing computational helpers', async () => {
  expect(loadsAtRegistration).toEqual({local: 0, global: 0});
  const input = makeRun([1, 2, 3, 4, 5]);
  await localMoran.run(input);
  await globalSpatial.run(input);
  expect(helperLoads).toEqual({local: 1, global: 1});
});

it.each([
  {id: 'local-moran', outputField: 'Local Moran’s I'},
  {id: 'getis-ord', outputField: 'Gi* z-score'},
  {id: 'global-spatial', outputField: 'Global Moran’s I'},
  {id: 'rate-clusters', outputField: 'Smoothed per 1000'}
])('shares $id preflight and names the automatic CPU fallback', async ({id, outputField}) => {
  const {getResultEngine, processingTools, runTool} = await import(
    '../src/workspace/processing/registry'
  );
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error('Missing registered tool ' + id);
  const input = makeRun([0, 1, 20, 30, 40]);
  const values = {...input.values, cases: 'Value', population: 'Population', scale: '1000'};
  const device = new NullDevice({});
  try {
    expect(tool.engine).toBe('WebGPU');
    const result = await runTool(tool, {...input, values, device});
    expect(getResultEngine(result)).toBe('CPU');
    expect(result.summary?.slice(0, 2)).toEqual([
      {label: 'Engine', value: 'CPU'},
      {label: 'Engine selection', value: 'WebGPU unavailable. Ran on CPU.'}
    ]);
    expect(result.features[0].properties).toHaveProperty(outputField);
    await expect(runTool(tool, {...input, values, device, engine: 'WebGPU'})).rejects.toThrow(
      'WebGPU is unavailable'
    );

    const conflict = createLayer(
      {
        name: 'Areas with existing results',
        features: input.layer.features.map(feature => ({
          ...feature,
          properties: {...feature.properties, [outputField]: 0}
        }))
      },
      'conflict'
    );
    for (const engine of ['CPU', 'WebGPU'] as const) {
      await expect(
        runTool(tool, {...input, values, device, engine, layer: conflict, layers: [conflict]})
      ).rejects.toThrow('already has the “' + outputField + '” field');
    }
  } finally {
    device.destroy();
  }
});

it.each([
  {
    name: 'Gi*',
    implementation: getisOrd,
    observations: [9.3, 9.8, 2, 2.7, 8.9, 9.5, 1.4, 2.9, 6.4]
  },
  {
    name: 'Local Moran',
    implementation: localMoran,
    observations: [20, 6, 64, 64, 53, 39, 55, 64, 91]
  },
  {
    name: 'rate clusters',
    implementation: rateClusters,
    observations: [71, 86, 95, 87, 9, 43, 45, 37, 2]
  }
])('gives $name a probability of one when every draw uses every donor', async ({
  implementation,
  observations
}) => {
  const input = makeRun(observations, 3);
  const values = {
    ...input.values,
    criterion: 'queen',
    correction: 'BH',
    cases: 'Value',
    population: 'Population'
  };
  for (const rows of [input.rows, [...input.rows].reverse()]) {
    const result = await implementation.run({...input, rows, values});
    expect(result.features.find(feature => feature.id === 4)?.properties).toMatchObject({
      Neighbors: 8,
      'p-value': 1,
      'BH adjusted p': 1,
      'Pattern (BH 5%)': 'Not significant'
    });
  }
});

it('keeps a zero Gi* numerator neutral after translating the observations', async () => {
  const observations = [
    0,
    2,
    ...new Array<number>(8).fill(0),
    2,
    1,
    0,
    0,
    0,
    ...new Array<number>(45).fill(1)
  ];
  for (const offset of [0, 1]) {
    const input = makeRun(
      observations.map(value => value + offset),
      10
    );
    const result = await getisOrd.run({...input, values: {...input.values, criterion: 'queen'}});
    expect(result.features[0].properties).toMatchObject({
      'Gi* z-score': 0,
      'p-value': Math.fround(0.004),
      'Pattern (Raw 5%)': 'Not significant'
    });
  }
  observations[4] = 2 ** -100;
  const perturbed = makeRun(observations, 10);
  const result = await getisOrd.run({
    ...perturbed,
    values: {...perturbed.values, criterion: 'queen'}
  });
  expect(result.features[0].properties['Gi* z-score']).toBeLessThan(0);
  expect(result.features[0].properties['Pattern (Raw 5%)']).toBe('Cold spot');
});

it('keeps an exact zero Local Moran lag neutral with raw observations and smoothed rates', async () => {
  const observations = new Array<number>(60).fill(0);
  observations[0] = 38;
  observations[1] = 1;
  observations[11] = 1;
  for (const offset of [0, 20]) {
    const input = makeRun(
      observations.map(value => value + offset),
      10
    );
    const values = {...input.values, criterion: 'queen', cases: 'Value', population: 'Population'};
    const result = await localMoran.run({...input, values});
    expect(result.features[0].properties).toMatchObject({
      'Local Moran’s I': 0,
      'Pattern (Raw 5%)': 'Not significant or untested'
    });
  }
  const rateInput = makeRun(
    observations.map(value => value + 20),
    10
  );
  const rates = await rateClusters.run({
    ...rateInput,
    values: {...rateInput.values, criterion: 'queen', cases: 'Value', population: 'Population'}
  });
  expect(rates.features[0].properties).toMatchObject({
    'Local Moran’s I': 0,
    'Pattern (Raw 5%)': 'Not significant or untested'
  });
  expect(Number(rates.features[0].properties['p-value'])).toBeLessThan(Math.fround(0.05));

  // A third of the population and one of the three focal neighbors have the higher
  // rate. The two means still agree after smoothing and packing each of the two rates.
  const twoRates = Array.from({length: 60}, (_, row) =>
    row < 22 && row !== 10 && row !== 11 ? 50 : 1
  );
  for (const offset of [0, 20]) {
    const translated = makeRun(
      twoRates.map(value => value + offset),
      10
    );
    const result = await rateClusters.run({
      ...translated,
      values: {...translated.values, criterion: 'queen', cases: 'Value', population: 'Population'}
    });
    expect(result.features[0].properties['Local Moran’s I']).toBe(0);
  }

  // This changes the mean by less than a binary64 ulp while preserving a genuinely nonzero lag.
  observations[59] = 2 ** -100;
  const perturbed = makeRun(observations, 10);
  const result = await localMoran.run({
    ...perturbed,
    values: {...perturbed.values, criterion: 'queen'}
  });
  expect(result.features[0].properties['Local Moran’s I']).toBeLessThan(0);
  expect(result.features[0].properties['Pattern (Raw 5%)']).toBe('High–low');
});

it('uses the seeded Local Moran tail and includes probability exactly at the float32 cutoff', async () => {
  const original = makeRun([0, 2, ...new Array<number>(41).fill(1)]);
  const layer = createLayer(
    {...original.layer, summary: [{label: 'float32Fields', value: '["Population"]'}]},
    'precision-areas'
  );
  const input = {...original, layer, layers: [layer]};
  const {processingTools, runTool} = await import('../src/workspace/processing/registry');
  const tool = processingTools.find(candidate => candidate.id === 'local-moran')!;
  const filter = processingTools.find(candidate => candidate.id === 'filter')!;
  const first = await runTool(tool, {...input, engine: 'CPU'});
  const repeated = await localMoran.run({...input, values: {...input.values, alpha: '0.01'}});
  expect(first.features[0].properties).toMatchObject({
    'Local Moran’s I': -21,
    'p-value': Math.fround(0.05),
    'Pattern (Raw 5%)': 'Low–high',
    Neighbors: 1
  });
  expect(repeated.features[0].properties).toMatchObject({
    'p-value': Math.fround(0.05),
    'Pattern (Raw 1%)': 'Not significant'
  });
  const saved = createLayer(first, 'significance');
  expect(saved.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
    JSON.stringify(['Population', 'p-value', 'BH adjusted p', 'Selected p'])
  );
  const filtered = await runTool(filter, {
    layer: saved,
    layers: [saved],
    rows: [0],
    kind: saved.kind,
    values: {field: 'Selected p', operator: 'atMost', value: input.values['alpha']},
    engine: 'CPU',
    signal: input.signal
  });
  expect(filtered.features.map(feature => feature.id)).toEqual([0]);
});

it('keeps an exact permutation Bonferroni probability on the inclusive cutoff', async () => {
  const observations = Array.from({length: 25}, (_, index) => {
    if (index === 12) return 100;
    return Math.abs(Math.floor(index / 5) - 2) <= 1 && Math.abs((index % 5) - 2) <= 1 ? 50 : 1;
  });
  const input = makeRun(observations, 5);
  const result = await localMoran.run({
    ...input,
    values: {...input.values, criterion: 'queen', correction: 'Bonferroni'}
  });
  expect(result.summary).toContainEqual({label: 'Tested', value: 25});
  expect(result.features[12].properties).toMatchObject({
    Neighbors: 8,
    'p-value': Math.fround(0.002),
    'Selected p': Math.fround(0.05),
    'Pattern (Bonferroni 5%)': 'High–high'
  });
});

it.each([
  'local-moran',
  'global-spatial',
  'rate-clusters'
])('preserves mixed-cell precision through CPU %s and project restoration', async id => {
  const {processingTools, runTool} = await import('../src/workspace/processing/registry');
  const tool = processingTools.find(candidate => candidate.id === id)!;
  const filter = processingTools.find(candidate => candidate.id === 'filter')!;
  const input = makeRun([0, 1, 20, 30, 40, 80], 3);
  const gridEntry = {
    label: 'grid',
    value: JSON.stringify({
      width: 3,
      height: 2,
      spacing: [1, 1],
      firstCenter: [0.5, 1.5],
      float32Cells: {Filled: [4]}
    })
  };
  const layer = createLayer(
    {
      name: 'Mixed precision raster',
      summary: [gridEntry, {label: 'float32Fields', value: '["Population"]'}],
      features: input.layer.features.map((feature, pixel) => ({
        ...feature,
        geometry: gridPolygon([0, 0, 3, 2], 3, 2, pixel),
        properties: {
          ...feature.properties,
          Filled: pixel === 1 || pixel === 4 ? Math.fround(0.1) : 1
        }
      }))
    },
    'mixed'
  );
  const rows = [4, 1, 2, 3, 0];
  const result = await runTool(tool, {
    ...input,
    layer,
    layers: [layer],
    rows,
    engine: 'CPU',
    values: {
      ...input.values,
      permutations: '99',
      cases: 'Value',
      population: 'Population',
      scale: '1000'
    }
  });
  expect(result.features.map(feature => feature.id)).toEqual(rows);
  expect(result.summary?.filter(item => item.label === 'grid')).toEqual([gridEntry]);
  expect(result.summary?.filter(item => item.label === 'float32Fields')).toEqual([
    {
      label: 'float32Fields',
      value: JSON.stringify(
        id === 'global-spatial'
          ? ['Population']
          : ['Population', 'p-value', 'BH adjusted p', 'Selected p']
      )
    }
  ]);
  const published = createLayer(result, 'published');
  const project = loadMapProject(
    saveMapProject(
      {layers: [published], active: published.id, filters: DEFAULT_FILTERS, selected: null},
      {
        camera: {longitude: 0, latitude: 0, zoom: 1},
        basemap: 'None',
        showLabels: false,
        showGrid: false,
        comparison: '',
        split: 0.5
      }
    )
  );
  const [restored] = project.layers;
  const filtered = await runTool(filter, {
    ...input,
    layer: restored,
    layers: [restored],
    rows: [1, 0],
    engine: 'CPU',
    values: {field: 'Filled', operator: 'atMost', value: '0.1'}
  });
  expect(filtered.features.map(feature => feature.id)).toEqual([1, 4]);
});

it('retains Local Moran scores when an analytic probability is unavailable', async () => {
  const input = makeRun(
    [...new Array<number>(8).fill(1), ...new Array<number>(8).fill(50), 4],
    4,
    16
  );
  const result = await localMoran.run({...input, values: {...input.values, permutations: '0'}});
  expect(result.features[0].properties).toMatchObject({
    'Local Moran’s I': 15 / 16,
    'p-value': null,
    'Pattern (BH 5%)': 'Untested',
    Neighbors: 2
  });
  expect(result.features[16].properties).toMatchObject({'Local Moran’s I': null, Neighbors: 0});
  expect(result.summary).toContainEqual({label: 'Tested', value: 4});
});

it('uses self weight one for analytic Gi* and keeps a significant zero score neutral', async () => {
  const grid = makeRun([...new Array<number>(8).fill(1), ...new Array<number>(8).fill(50)], 4);
  const analytic = await getisOrd.run({
    ...grid,
    values: {...grid.values, criterion: 'queen', permutations: '0'}
  });
  expect(analytic.features[0].properties).toMatchObject({'Gi* z-score': null, Neighbors: 3});
  expect(analytic.features[5].properties['Gi* z-score']).toBeCloseTo(
    -1.25 / Math.sqrt(14 / 15),
    12
  );
  expect(analytic.features[5].properties['p-value']).toBeCloseTo(0.1957, 3);
  expect(analytic.summary).toContainEqual({label: 'Tested', value: 12});

  const chain = makeRun([0, 2, ...new Array<number>(62).fill(1)]);
  const permuted = await getisOrd.run(chain);
  expect(permuted.features[0].properties).toMatchObject({
    'Gi* z-score': 0,
    'p-value': Math.fround(0.038),
    'Pattern (Raw 5%)': 'Not significant'
  });
});

it('computes global Moran and Geary inference on the varying connected rows', async () => {
  const input = makeRun([1, 2, 3, 4, 5, null, 90], undefined, 6);
  const result = await globalSpatial.run({...input, rows: [6, 5, 4, 3, 2, 1, 0]});
  expect(result.name).toBe('Global association · Value');
  expect(result.style).toEqual({field: 'Value'});
  expect(result.features.map(({id}) => id)).toEqual([6, 5, 4, 3, 2, 1, 0]);
  expect(result.summary).toEqual([
    {label: 'Moran’s I', value: '0.6'},
    {label: 'Geary’s C', value: '0.2'},
    {label: 'Included', value: 5},
    {label: 'Islands', value: 1}
  ]);
  expect(result.table?.[0]).toMatchObject({
    Test: 'Moran’s I',
    Statistic: 0.6,
    Expected: -0.25
  });
  expect(result.table?.[1]).toMatchObject({
    Test: 'Geary’s C',
    Statistic: 0.2,
    Expected: 1
  });
  // S1 = 6.5 and S2 = 21. All 120 assignments yield Geary randomization variance 0.1368.
  expect(result.table?.[0]['Normal z']).toBeCloseTo(2.13615493, 7);
  expect(result.table?.[1]['Randomization z']).toBeCloseTo(-0.8 / Math.sqrt(0.1368), 7);
  expect(result.table?.[1]['Randomization p']).toBeCloseTo(0.03054485, 7);
});

it('retains normality inference on a rook square with constant randomization statistics', async () => {
  for (const exception of [0, 1, 2, 3]) {
    const result = await globalSpatial.run(
      makeRun(
        Array.from({length: 4}, (_, index) => Number(index === exception)),
        2
      )
    );
    expect(result.table).toMatchObject([
      {Statistic: -1 / 3, 'Normal p': 1, 'Randomization z': null, 'Randomization p': null},
      {Statistic: 1, 'Normal p': 1, 'Randomization z': null, 'Randomization p': null}
    ]);
    expect(result.features[exception].properties).toMatchObject({
      'Global Moran p (randomization)': null,
      'Global Geary p (randomization)': null
    });
  }
});

it('leaves both randomization probabilities undefined on a 20-area rook ring', async () => {
  const input = makeRun(
    Array.from({length: 36}, (_, index) => {
      const column = index % 6;
      const row = Math.floor(index / 6);
      return column === 0 || column === 5 || row === 0 || row === 5 ? Number(index === 0) : null;
    }),
    6
  );
  const result = await globalSpatial.run(input);
  expect(result.summary).toContainEqual({label: 'Included', value: 20});
  expect(result.table).toMatchObject([
    {'Normal p': expect.any(Number), 'Randomization z': null, 'Randomization p': null},
    {'Normal p': expect.any(Number), 'Randomization z': null, 'Randomization p': null}
  ]);
});

it('resolves cancellation on a rook star and retains inference for a nearby nonzero variance', async () => {
  // A center and three leaves with two ones and two zeros. Each of the six assignments
  // gives the same two statistics. Perturbing one of the ones breaks the ties.
  const star = [null, 0, null, 0, 1, 1];
  const invariant = await globalSpatial.run(makeRun(star, 3));
  expect(invariant.table).toMatchObject([
    {'Randomization z': null, 'Randomization p': null},
    {'Randomization z': null, 'Randomization p': null}
  ]);
  star[5] = 1 + 2 ** -23;
  const varied = await globalSpatial.run(makeRun(star, 3));
  expect(varied.table).toMatchObject([
    {'Randomization z': expect.any(Number), 'Randomization p': expect.any(Number)},
    {'Randomization z': expect.any(Number), 'Randomization p': expect.any(Number)}
  ]);
});

it('joins empirical Bayes rates to Local Moran results and preserves zero-exposure rows', async () => {
  const input = makeRun(
    [...new Array<number>(8).fill(1), ...new Array<number>(8).fill(50), 10],
    4,
    16
  );
  const layer = createLayer(
    {
      name: input.layer.name,
      features: input.layer.features.map((feature, row) =>
        row === 16 ? {...feature, properties: {...feature.properties, Population: 0}} : feature
      )
    },
    'rate-areas'
  );
  const result = await rateClusters.run({
    ...input,
    layer,
    layers: [layer],
    values: {
      ...input.values,
      cases: 'Value',
      population: 'Population',
      scale: '1000',
      permutations: '99'
    }
  });
  const first = result.features[0].properties;
  const prior = 0.057475;
  expect(result.name).toBe('Rate clusters · Value');
  expect(first['Expected events']).toBeCloseTo(25.5, 12);
  expect(first['Smoothed per 1000']).toBeCloseTo(255 - (245 * prior) / (prior + 0.00255), 12);
  expect(first['Local Moran’s I']).toBeCloseTo(15 / 16, 12);
  expect(result.features[16].properties).toMatchObject({
    'Expected events': null,
    'Smoothed per 1000': null,
    'Local Moran’s I': null,
    Neighbors: 0
  });
  const displaySummary = result.summary?.filter(item => item.label !== 'float32Fields');
  expect(displaySummary?.slice(-4)).toEqual([
    {label: 'Valid pairs', value: 16},
    {label: 'Excluded', value: 1},
    {label: 'Pooled per 1000', value: '255'},
    {label: 'Prior variance', value: '0.057475'}
  ]);
  expect(result.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
    JSON.stringify(['p-value', 'BH adjusted p', 'Selected p'])
  );
});

it('reports ordered progress and propagates cancellation during preparation', async () => {
  const input = makeRun([1, 2, 3, 4, 5]);
  const fractions: number[] = [];
  const progress: ToolRun['progress'] = fraction => fractions.push(fraction);
  await globalSpatial.run({...input, progress});
  expect(fractions).toEqual([0.1, 0.5, 1]);

  const controller = new AbortController();
  const reason = new Error('User stopped the calculation');
  await expect(async () => {
    await localMoran.run({
      ...input,
      signal: controller.signal,
      progress: fraction => {
        if (fraction === 0.4) controller.abort(reason);
      }
    });
  }).rejects.toBe(reason);
  await expect(async () => {
    await rateClusters.run({...input, signal: controller.signal});
  }).rejects.toBe(reason);
});
