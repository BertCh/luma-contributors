// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS, measureDistance} from '../src/map/projection';
import {calculateField, compileAttributeQuery} from '../src/workspace/attributes';
import {createDistanceBandWeights} from '../src/workspace/neighborhood';
import {runMapAnalysis} from '../src/workspace/operations';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {getGrid} from '../src/workspace/processing/raster-grid';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {
  getRecipeInput,
  type MapRecipeStep,
  replaceStep,
  runMapRecipe
} from '../src/workspace/recipe';
import {
  createLayer,
  DEFAULT_FILTERS,
  filterRows,
  loadLayers,
  type MapLayer,
  saveLayers
} from '../src/workspace/session';

function point(
  longitude: number,
  latitude: number,
  properties: MapFeature['properties'] = {}
): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties
  };
}

test('a validated recipe rename rejects intermediate drafts and preserves downstream bindings', async () => {
  const layer = createLayer(
    {name: 'Observations', features: [point(0, 0, {A: 6, B: 2})]},
    'observations'
  );
  const input = getRecipeInput(layer);
  const ratio = {
    type: 'calculate',
    field: 'Ratio',
    left: 'A',
    right: 'B',
    operator: 'divide'
  } as const;
  const steps: MapRecipeStep[] = [
    ratio,
    {type: 'rank', field: 'Ratio'},
    {type: 'calculate', field: 'Difference', left: 'Ratio', right: 'A', operator: 'subtract'},
    {
      type: 'calculate',
      field: 'Ranked difference',
      left: 'Difference',
      right: 'Rank · Ratio',
      operator: 'subtract'
    }
  ];
  expect(() => replaceStep(steps, 0, {...ratio, field: 'A'}, input)).toThrow(/already exists/);
  expect(() => replaceStep(steps, 0, {...ratio, field: ''}, input)).toThrow(/field name/);
  expect(() => replaceStep(steps, 0, {...ratio, field: ' GEOID '}, input)).toThrow(/reserved/);
  const renamed = replaceStep(steps, 0, {...ratio, field: ' AB '}, input);
  expect(renamed[1]).toMatchObject({field: 'AB'});
  expect(renamed[2]).toMatchObject({left: 'AB', right: 'A'});
  expect(renamed[3]).toMatchObject({left: 'Difference', right: 'Rank · AB'});
  const {dataset} = await runMapRecipe(layer, {name: 'Validation', steps: renamed});
  expect(dataset.features[0].properties).toMatchObject({
    AB: 3,
    Difference: -3,
    'Ranked difference': -4
  });
});

test('recipe renames reject later calculation outputs and cascading rank collisions', async () => {
  const layer = createLayer(
    {name: 'Observations', features: [point(0, 0, {A: 6, B: 2})]},
    'observations'
  );
  const input = getRecipeInput(layer);
  const ratio = {
    type: 'calculate',
    field: 'Ratio',
    left: 'A',
    right: 'B',
    operator: 'divide'
  } as const;
  const sum = {type: 'calculate', field: 'Sum', left: 'A', right: 'B', operator: 'add'} as const;
  const difference = {
    type: 'calculate',
    field: 'Difference',
    left: 'Ratio',
    right: 'Sum',
    operator: 'subtract'
  } as const;
  const steps = [ratio, sum, difference];
  expect(() => replaceStep(steps, 0, {...ratio, field: 'Sum'}, input)).toThrow(/Sum.*step 2/);
  const renamed = replaceStep(steps, 0, {...ratio, field: 'Rate'}, input);
  const {dataset} = await runMapRecipe(layer, {name: 'Valid correction', steps: renamed});
  expect(dataset.features[0].properties).toMatchObject({Rate: 3, Sum: 8, Difference: -5});

  const rank = {type: 'rank', field: 'Ratio'} as const;
  const existing = {...sum, field: 'Rank · Rate'};
  for (const [first, second] of [
    [rank, existing],
    [existing, rank]
  ]) {
    const ranked = [
      ratio,
      first,
      second,
      {...difference, left: 'Rank · Ratio', right: 'Rank · Rate'}
    ];
    expect(() => replaceStep(ranked, 0, {...ratio, field: 'Rate'}, input)).toThrow(
      /Rank · Rate.*step 3/
    );
    const corrected = replaceStep(ranked, 0, {...ratio, field: 'Fraction'}, input);
    expect(corrected[3]).toMatchObject({left: 'Rank · Fraction', right: 'Rank · Rate'});
  }
});

test('committing neighbor radii preserves two distinct mean bindings through a rejected collision', async () => {
  const metersPerDegree = EARTH_CIRCUMFERENCE_METERS / 360;
  const features = [
    [0, 3],
    [5, 8],
    [100, 20]
  ].map(([meters, value]) => point(meters / metersPerDegree, 0, {value}));
  const layer = createLayer({name: 'Neighbors', features}, 'neighbors');
  const input = getRecipeInput(layer);
  const lag = {type: 'lag', field: 'value', meters: 10} as const;
  const steps: MapRecipeStep[] = [
    lag,
    {...lag, meters: 20},
    {
      type: 'calculate',
      operator: 'subtract',
      field: 'Difference',
      left: 'Neighbor mean (10 m) · value',
      right: 'Neighbor mean (20 m) · value'
    }
  ];
  expect(() => replaceStep(steps, 0, {...lag, meters: 20}, input)).toThrow(/20 m.*step 2/);
  expect(() => replaceStep(steps, 0, {...lag, meters: NaN}, input)).toThrow(/positive distance/);
  const updated = replaceStep(steps, 0, {...lag, meters: 200}, input);
  expect(updated[2]).toMatchObject({
    left: 'Neighbor mean (200 m) · value',
    right: 'Neighbor mean (20 m) · value'
  });
  const {dataset} = await runMapRecipe(layer, {name: 'Two radii', steps: updated});
  expect(dataset.features.map(feature => feature.properties['Difference'])).toEqual([6, 8.5, null]);
});

test('measurement rebinds both measurement outputs after a recipe rename', async () => {
  const polygon: MapFeature = {
    type: 'Feature',
    properties: {A: 6, B: 2},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 0]
        ]
      ]
    }
  };
  const layer = createLayer({name: 'Area', features: [polygon]}, 'area');
  const input = getRecipeInput(layer);
  for (const field of ['lengthMeters', 'areaSquareMeters']) {
    const derived = {type: 'calculate', field, left: 'A', right: 'B', operator: 'divide'} as const;
    const steps: MapRecipeStep[] = [
      derived,
      {type: 'calculate', field: 'Before', left: field, right: 'A', operator: 'subtract'},
      {type: 'measure'},
      {type: 'calculate', field: 'After', left: field, right: 'A', operator: 'subtract'}
    ];
    const renamed = replaceStep(steps, 0, {...derived, field: 'Ratio'}, input);
    expect(renamed[1]).toMatchObject({left: 'Ratio'});
    expect(renamed[3]).toMatchObject({left: field});
    const {dataset} = await runMapRecipe(layer, {name: 'Measured', steps: renamed});
    const {properties} = dataset.features[0];
    expect(properties['Before']).toBe(-3);
    expect(properties['After']).toBe(Number(properties[field]) - 6);
  }

  const ratio = {
    type: 'calculate',
    field: 'Ratio',
    left: 'A',
    right: 'B',
    operator: 'divide'
  } as const;
  expect(() =>
    replaceStep(
      [ratio, {type: 'measure'}, {type: 'rank', field: 'Ratio'}],
      0,
      {...ratio, field: 'lengthMeters'},
      input
    )
  ).toThrow(/later measurement/);
});

test('a distance band caps projected candidates even when there are no edges', () => {
  const latitudeStep = (0.011 * 360) / EARTH_CIRCUMFERENCE_METERS;
  const features = Array.from({length: 2237}, (_, row) => point(0, row * latitudeStep));
  expect(createDistanceBandWeights(features.slice(0, 12), 0.01, 0).neighbors).toHaveLength(0);
  expect(() => createDistanceBandWeights(features, 0.01, 0)).toThrow(/5 million index candidates/);
});

test('nearest and tiny catchments recognize equivalent meridian and pole positions', async () => {
  for (const [longitude, latitude, equivalentLongitude] of [
    [180, 0, -180],
    [15, 90, 115],
    [40, -90, 125]
  ]) {
    const origin = createLayer({name: 'Origin', features: [point(longitude, latitude)]}, 'origin');
    const target = createLayer(
      {
        name: 'Target',
        features: [point(equivalentLongitude, latitude), point(longitude, latitude)]
      },
      'target'
    );
    const nearest = await runMapAnalysis(origin, {type: 'nearest', target});
    expect(nearest.features[0].properties).toMatchObject({nearestIndex: 0, nearestMeters: 0});
    const catchment = await runMapAnalysis(origin, {type: 'catchment', target, meters: 1e-10});
    expect(catchment.features[0].properties['nearbyCount']).toBe(2);
  }
});

test('distinct neighbors at the antimeridian keep their exact distances and inclusive radius', async () => {
  const origin = createLayer({name: 'Origin', features: [point(180, 0)]}, 'origin');
  const targets = createLayer(
    {name: 'Targets', features: [point(179.99999999999997, 0), point(180, 0)]},
    'targets'
  );
  const nearest = await runMapAnalysis(origin, {type: 'nearest', target: targets});
  expect(nearest.features[0].properties).toMatchObject({nearestIndex: 1, nearestMeters: 0});
  const radius = measureDistance([
    [180, 0],
    [179.9, 0]
  ]);
  const band = createDistanceBandWeights([point(180, 0), point(179.9, 0)], radius);
  expect(Array.from(band.neighbors)).toEqual([1, 0]);
});

test('text rules format JSON attributes without invoking object coercion', () => {
  const properties = JSON.parse('{"notes":{"toString":null,"nested":["Coastal"]}}');
  const layer = createLayer(
    {
      name: 'Sites',
      features: [
        point(0, 0, properties),
        point(1, 0, {notes: 'UPLAND'}),
        point(2, 0, {}),
        point(3, 0, {notes: {description: 'x'.repeat(3000) + 'Coastal'}})
      ]
    },
    'sites'
  );
  expect(
    filterRows(layer, {
      attributes: {match: 'all', rules: [{field: 'notes', operator: 'contains', value: 'COASTAL'}]}
    })
  ).toEqual([0]);
  expect(
    filterRows(layer, {
      attributes: {
        match: 'any',
        rules: [
          {field: 'notes', operator: 'equals', value: '{"tostring":null,"nested":["coastal"]}'},
          {field: 'notes', operator: 'startsWith', value: 'up'}
        ]
      }
    })
  ).toEqual([0, 1]);
});

test('compiled numeric rules preserve unsafe integer strings as text and honor field precision', async () => {
  const measurement = Math.fround(0.7);
  const layer = createLayer(
    {
      name: 'Measurements',
      features: [
        point(0, 0, {code: '9007199254740993', sample: measurement, ordinary: measurement}),
        point(1, 0, {code: '7', sample: 0.5, ordinary: 0.5})
      ],
      summary: [{label: 'float32Fields', value: '["sample"]'}]
    },
    'measurements'
  );
  const largeCode = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'code', operator: 'above', value: 8}]
  });
  expect(largeCode(0)).toBe(false);
  const textCode = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'code', operator: 'equals', value: '9007199254740993'}]
  });
  expect(textCode(0)).toBe(true);
  expect(layer.columns.find(column => column.key === 'code')?.values).toEqual([NaN, 7]);
  const ranked = await runMapAnalysis(layer, {type: 'rank', field: 'code'});
  expect(ranked.features.map(feature => feature.properties['Rank · code'])).toEqual([null, 1]);
  const sample = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'sample', operator: 'between', value: [0.7, 0.7]}]
  });
  const ordinary = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'ordinary', operator: 'atLeast', value: 0.7}]
  });
  expect(sample(0)).toBe(true);
  expect(ordinary(0)).toBe(true);
  const {dataset} = await runMapRecipe(
    layer,
    {
      name: 'Threshold',
      steps: [{type: 'extract'}, {type: 'filter', field: 'sample', operator: 'atLeast', value: 0.7}]
    },
    undefined,
    {engine: 'CPU'}
  );
  expect(dataset.features).toEqual(layer.features.slice(0, 1));
  expect(dataset.summary).toContainEqual({label: 'float32Fields', value: '["sample"]'});
  expect(dataset.summary).toContainEqual({label: 'Engine', value: 'CPU'});
});

test('CPU Extract keeps an off-origin cell at its original raster index', async () => {
  const grid = {
    width: 2,
    height: 2,
    firstCenter: [0, 1],
    spacing: [1, 1],
    float32Bands: ['sample'],
    float32Cells: {mixed: [1, 3]}
  };
  const gridEntry = {label: 'grid', value: JSON.stringify(grid)};
  const layer = createLayer(
    {
      name: 'Lattice',
      features: [
        [0, 1],
        [1, 1],
        [0, 0],
        [1, 0]
      ].map(([longitude, latitude], pixel) =>
        point(longitude, latitude, {
          sample: Math.fround(0.7),
          mixed: pixel === 0 ? 0.7 : Math.fround(0.7)
        })
      ),
      summary: [gridEntry]
    },
    'lattice'
  );
  const dataset = await runMapAnalysis(layer, {type: 'extract'}, [3]);
  expect(dataset.summary).toContainEqual(gridEntry);
  const subset = createLayer(dataset, 'subset');
  const reconstructed = getGrid({layer: subset, layers: [subset], kind: 'point', rows: [0]});
  expect(reconstructed).toMatchObject(grid);
  expect(Array.from(reconstructed.rows)).toEqual([-1, -1, -1, 0]);

  const lowerBound = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'mixed', operator: 'atLeast', value: 0.7}]
  });
  expect([0, 1, 2, 3].filter(lowerBound)).toEqual([0, 1, 2, 3]);
  const exactThreshold = compileAttributeQuery(subset, {
    match: 'all',
    rules: [{field: 'mixed', operator: 'between', value: [0.7, 0.7]}]
  });
  expect(exactThreshold(0)).toBe(true);
});

test('CPU Buffer publishes mixed precision by output row and retains it in project JSON', async () => {
  const lower = Math.fround(0.7);
  const layer = createLayer(
    {
      name: 'Filled raster',
      features: [
        point(0, 0, {mixed: lower, whole: lower}),
        point(1, 0, {mixed: lower, whole: lower}),
        point(1, 1, {mixed: lower, whole: lower}),
        point(0, 1, {mixed: 0.7, whole: lower})
      ],
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 2,
            firstCenter: [0, 1],
            spacing: [1, 1],
            float32Bands: ['whole'],
            float32Cells: {mixed: [1, 3]}
          })
        }
      ]
    },
    'filled'
  );
  const dataset = await runMapAnalysis(layer, {type: 'buffer', meters: 50}, [0, 3, 1, 2]);
  expect(dataset.summary?.some(entry => entry.label === 'grid')).toBe(false);
  expect(dataset.summary).toContainEqual({label: 'float32Rows', value: '{"mixed":[2,3]}'});
  const output = createLayer({...dataset, style: {...dataset.style, field: 'mixed'}}, 'buffered');
  const restored = loadMapProject(
    saveMapProject(
      {
        layers: [output],
        active: output.id,
        selected: 2,
        filters: DEFAULT_FILTERS
      },
      {
        camera: {longitude: 0.5, latitude: 0.5, zoom: 5},
        basemap: 'Paper',
        showLabels: false,
        showGrid: false,
        comparison: '',
        split: 0.5
      }
    )
  );
  expect(restored.rows).toEqual([0, 1, 2, 3]);
  expect(restored.selected).toBe(2);
  const [buffered] = restored.layers;
  expect(buffered.summary).toEqual([
    {label: 'float32Fields', value: '["whole"]'},
    {label: 'float32Rows', value: '{"mixed":[2,3]}'}
  ]);
  expect(
    filterRows(buffered, {
      attributes: {match: 'all', rules: [{field: 'whole', operator: 'atLeast', value: 0.7}]}
    })
  ).toEqual([0, 1, 2, 3]);
});

test('CPU column recipes retain float32 boundaries and the existing grid through host steps', async () => {
  const measurement = Math.fround(0.7);
  const grid = {
    label: 'grid',
    value: JSON.stringify({width: 2, height: 1, firstCenter: [0, 0], spacing: [1, 1]})
  };
  const precision = {label: 'float32Fields', value: '["sample"]'};
  const layer = createLayer(
    {
      name: 'Measurements',
      features: [point(0, 0, {sample: measurement}), point(1, 0, {sample: 0.5})],
      summary: [grid, precision]
    },
    'measurements'
  );
  const steps: MapRecipeStep[] = [
    {type: 'rank', field: 'sample'},
    {type: 'standardize', field: 'sample'},
    {type: 'lag', field: 'sample', meters: 120000},
    {type: 'calculate', field: 'Squared', left: 'sample', right: 'sample', operator: 'multiply'},
    {type: 'centers'},
    {type: 'filter', field: 'sample', operator: 'atLeast', value: 0.7}
  ];
  const {dataset} = await runMapRecipe(layer, {name: 'Column results', steps}, undefined, {
    engine: 'CPU'
  });
  expect(dataset.features).toHaveLength(1);
  expect(dataset.features[0].properties).toMatchObject({
    sample: measurement,
    'Rank · sample': 2,
    'Z-score · sample': 1,
    'Neighbor mean (120000 m) · sample': 0.5,
    Squared: measurement ** 2
  });
  expect(dataset.summary?.filter(entry => entry.label === 'float32Fields')).toEqual([precision]);
  expect(dataset.summary).toContainEqual(grid);
});

test('CPU Measure clears both overwritten precision markers and keeps the unchanged grid fields', async () => {
  const area: MapFeature = {
    type: 'Feature',
    properties: {lengthMeters: 1, areaSquareMeters: 1, retained: Math.fround(0.7), mixed: 0.7},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
          [0, 0]
        ]
      ]
    }
  };
  const grid = {
    width: 1,
    height: 1,
    firstCenter: [0.5, 0.5],
    spacing: [1, 1],
    float32Bands: ['lengthMeters', 'retained'],
    float32Cells: {areaSquareMeters: [0], mixed: [0]}
  };
  const layer = createLayer(
    {
      name: 'Area',
      features: [area],
      summary: [
        {label: 'grid', value: JSON.stringify(grid)},
        {label: 'float32Fields', value: '["areaSquareMeters","retained"]'}
      ]
    },
    'area'
  );
  const dataset = await runMapAnalysis(layer, {type: 'measure'});
  const measured = createLayer(dataset, 'measured');
  expect(getGrid({layer: measured, layers: [measured], kind: 'polygon', rows: [0]})).toMatchObject({
    ...grid,
    float32Bands: ['retained'],
    float32Cells: {mixed: [0]}
  });
  expect(dataset.summary?.filter(entry => entry.label === 'float32Fields')).toEqual([
    {label: 'float32Fields', value: '["retained"]'}
  ]);
  expect(dataset.features[0].properties['lengthMeters']).toBeGreaterThan(1);
  expect(dataset.features[0].properties['areaSquareMeters']).toBeGreaterThan(1);
});

test('field calculations retain finite normalized differences and percent changes at extreme ranges', () => {
  const pairs = [
    [1.5e308, 1e308],
    [-1.5e308, -1e308],
    [1.5e308, -1e308],
    [1, -1],
    [0, 0]
  ];
  const layer = createLayer(
    {name: 'Pairs', features: pairs.map(([first, second]) => point(0, 0, {first, second}))},
    'pairs'
  );
  const operands = {left: {field: 'first'}, right: {field: 'second'}};
  const normalized = calculateField(layer, 'normalized', {
    ...operands,
    operator: 'normalizedDifference'
  });
  const values = normalized.features.map(feature => feature.properties['normalized']);
  expect(values[0]).toBeCloseTo(0.2, 14);
  expect(values[1]).toBeCloseTo(0.2, 14);
  expect(values[2]).toBeCloseTo(5, 14);
  expect(values.slice(3)).toEqual([null, null]);
  const percent = calculateField(layer, 'percent', {...operands, operator: 'percentChange'});
  expect(percent.features[2].properties['percent']).toBe(-250);
  expect(percent.features[4].properties['percent']).toBeNull();
});

function getJoinRun(layer: MapLayer, target: MapLayer, field?: string): ToolRun {
  return {
    layer,
    layers: [layer, target],
    rows: layer.features.map((_, row) => row),
    kind: layer.kind,
    values: {target: target.id, ...(field && {field})},
    signal: new AbortController().signal
  };
}

async function runClonedJoin(tool: ProcessingTool, run: ToolRun) {
  expect(tool.validate?.(run, run.values)).toBeUndefined();
  const request = structuredClone(projectWorkerInput(tool, run));
  const dataset = await tool.run({
    ...restoreWorkerInput(request),
    signal: new AbortController().signal
  });
  return structuredClone(dataset);
}

test('CPU join validation and worker transport preserve numeric summary provenance in both directions', async () => {
  const areas = createLayer(
    {
      name: 'Areas',
      features: [
        {
          type: 'Feature',
          properties: {name: 'Zone', population: 500},
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [0, 0],
                [2, 0],
                [2, 2],
                [0, 2],
                [0, 0]
              ]
            ]
          }
        }
      ]
    },
    'areas'
  );
  const inside = createLayer({name: 'Inside', features: [point(1, 1, {value: 10})]}, 'inside');
  const outside = createLayer({name: 'Outside', features: [point(3, 3)]}, 'outside');
  const pointTool = vectorTools.find(tool => tool.id === 'join-areas')!;
  const polygonTool = vectorTools.find(tool => tool.id === 'join')!;
  for (const [tool, run] of [
    [pointTool, getJoinRun(inside, areas, 'value')],
    [polygonTool, getJoinRun(areas, inside, 'value')]
  ] as const) {
    const numeric = await runClonedJoin(tool, run);
    const joined = createLayer(numeric, 'joined');
    const fromPoints = await runClonedJoin(pointTool, getJoinRun(outside, joined));
    const fromPolygons = await runClonedJoin(polygonTool, getJoinRun(joined, outside));
    expect(fromPoints.features[0].properties).toEqual({name: 'Zone', population: 500, count: 0});
    expect(fromPolygons.features[0].properties).toEqual(fromPoints.features[0].properties);
    expect(fromPoints.features[0]).toHaveProperty('lumaPointJoinFields', new Set(['count']));
    expect(joined.features[0].properties).toMatchObject({count: 1, validCount: 1, mean: 10});
    expect(joined.features[0]).toHaveProperty(
      'lumaPointJoinFields',
      new Set(['count', 'validCount', 'sum', 'mean', 'min', 'max'])
    );

    const recounted = createLayer(fromPoints, 'recounted');
    const mixed = createLayer(
      {
        name: 'Selected live summary',
        features: [{...areas.features[0], properties: {count: 99}}, recounted.features[0]]
      },
      'selected-summary'
    );
    const onlyLiveRow = {...getJoinRun(mixed, inside), rows: [1]};
    const recountedFromSelection = await runClonedJoin(polygonTool, onlyLiveRow);
    expect(recountedFromSelection.features[0].properties).toEqual({
      name: 'Zone',
      population: 500,
      count: 1
    });
    await expect(runMapAnalysis(mixed, {type: 'join', target: inside}, [0])).rejects.toThrow(
      /"count" summary field/
    );

    const [restored] = loadLayers(saveLayers([joined]));
    const restoredRun = getJoinRun(outside, restored);
    expect(pointTool.validate?.(restoredRun, restoredRun.values)).toMatch(/"validCount"/);
  }

  const authored = createLayer(
    {name: 'Authored fields', features: [{...areas.features[0], properties: {mean: 7}}]},
    'authored'
  );
  const authoredRun = getJoinRun(authored, outside);
  expect(polygonTool.validate?.(authoredRun, authoredRun.values)).toMatch(/"mean"/);
  await expect(runMapAnalysis(authored, {type: 'join', target: outside})).rejects.toThrow(/"mean"/);
  expect(authored.features[0].properties).toEqual({mean: 7});
});

test('direct map polygon joins enforce the CPU candidate budget before publishing', async () => {
  const triangle: MapFeature = {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [0, 0],
          [2, 0],
          [0, 2],
          [0, 0]
        ]
      ]
    }
  };
  const areas = createLayer(
    {name: 'Areas', features: Array.from({length: 2100}, () => triangle)},
    'areas'
  );
  // The positions fall inside every bounding box and outside every triangle.
  const points = createLayer(
    {name: 'Points', features: Array.from({length: 2400}, () => point(1.5, 1.5))},
    'points'
  );
  await expect(runMapAnalysis(areas, {type: 'join', target: points})).rejects.toThrow(
    /five million potential point matches/
  );
});
