// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import * as mapFeatures from '../src/map/features';
import type {MapFeature} from '../src/map/features';
import {greatCircleDistance} from '../src/map/projection';
import {getResultField, runMapAnalysis} from '../src/workspace/operations';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {vectorTools} from '../src/workspace/processing/vector';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {
  emptyWorkflow,
  runWorkflow,
  workflowOutputs
} from '../src/workspace/processing/workflow-model';
import {createLayer, getInputKind, type MapDataset, type MapLayer} from '../src/workspace/session';

function point(
  longitude: number,
  latitude = 0,
  properties: MapFeature['properties'] = {}
): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties
  };
}

function square(halfWidth: number): number[][] {
  return [
    [-halfWidth, -halfWidth],
    [halfWidth, -halfWidth],
    [halfWidth, halfWidth],
    [-halfWidth, halfWidth],
    [-halfWidth, -halfWidth]
  ];
}

function area(properties: MapFeature['properties'] = {}): MapFeature {
  return {type: 'Feature', geometry: {type: 'Polygon', coordinates: [square(1)]}, properties};
}

function layer(name: string, features: readonly MapFeature[]) {
  return createLayer({name, features}, name);
}

function markedFields(dataset: MapDataset): string[] {
  const value = dataset.summary?.find(item => item.label === 'float32Fields')?.value;
  return typeof value === 'string' ? JSON.parse(value) : [];
}

function getExecution(
  identifier: string,
  source: MapLayer,
  overrides: ToolValues = {},
  targets: MapLayer[] = [],
  rows = source.features.map((_, row) => row)
) {
  const tool = vectorTools.find(candidate => candidate.id === identifier);
  if (!tool) throw new Error(`Missing tool: ${identifier}`);
  const input = {
    layer: source,
    layers: [source, ...targets],
    rows,
    kind: getInputKind(source, rows)
  };
  const values = getToolDefaults(tool, input, overrides);
  return {
    issue: getToolIssue(tool, input, values),
    run: async (settings: Partial<Pick<ToolRun, 'signal' | 'progress' | 'outputLimits'>> = {}) =>
      tool.run({...input, values, signal: new AbortController().signal, ...settings})
  };
}

test('numeric join summaries are refreshed when recounting from either input direction', async () => {
  const zones = layer('zones', [area({label: 'kept'})]);
  const inside = layer('inside', [point(0, 0, {value: 10})]);
  const outside = layer('outside', [point(2)]);
  const numeric = getExecution('join', zones, {target: inside.id, field: 'value'}, [inside]);
  expect(numeric.issue).toBeUndefined();
  const summary = createLayer(structuredClone(await numeric.run()), 'joined');
  expect(summary.features[0].properties).toMatchObject({count: 1, sum: 10, mean: 10});
  const recounts = [
    getExecution('join', summary, {target: outside.id}, [outside]),
    getExecution('join-areas', outside, {target: summary.id}, [summary])
  ];
  for (const recount of recounts) {
    expect(recount.issue).toBeUndefined();
    const counted = createLayer(structuredClone(await recount.run()), 'counted');
    expect(counted.features[0].properties).toEqual({label: 'kept', count: 0});
    const repeat = getExecution('join', counted, {target: inside.id}, [inside]);
    expect(repeat.issue).toBeUndefined();
    expect((await repeat.run()).features[0].properties).toEqual({label: 'kept', count: 1});
  }
});

test.each([
  'count',
  'sum'
])('polygon joins reject an authored %s field in either direction', async field => {
  const zones = layer('zones', [area({[field]: 42})]);
  const points = layer('points', [point(0)]);
  for (const execution of [
    getExecution('join', zones, {target: points.id}, [points]),
    getExecution('join-areas', points, {target: zones.id}, [zones])
  ]) {
    expect(execution.issue).toContain(`"${field}"`);
    await expect(execution.run()).rejects.toThrow(`"${field}"`);
  }
  expect(zones.features[0].properties[field]).toBe(42);
});

test('both vector join directions accept a live count-only result from Map Analysis', async () => {
  const zones = layer('zones', [area({label: 'kept'})]);
  const inside = layer('inside', [point(0)]);
  const outside = layer('outside', [point(2)]);
  const result = await runMapAnalysis(zones, {type: 'join', target: inside});
  const counted = createLayer(structuredClone(result), 'counted');
  expect(counted.features[0].properties['count']).toBe(1);
  for (const execution of [
    getExecution('join', counted, {target: outside.id}, [outside]),
    getExecution('join-areas', outside, {target: counted.id}, [counted])
  ]) {
    expect(execution.issue).toBeUndefined();
    expect((await execution.run()).features[0].properties).toEqual({label: 'kept', count: 0});
  }
});

test('point joins reject dense polygon candidates at the operation budget', async () => {
  const zones = layer(
    'overlap',
    Array.from({length: 2001}, () => area())
  );
  const points = layer('locations', [
    {
      ...point(0),
      geometry: {
        type: 'MultiPoint',
        coordinates: Array.from({length: 2500}, () => [0, 0])
      }
    }
  ]);
  const execution = getExecution('join', zones, {target: points.id}, [points]);
  expect(execution.issue).toBeUndefined();
  const controller = new AbortController();
  await expect(
    execution.run({
      signal: controller.signal,
      progress: () => controller.abort()
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  await expect(execution.run()).rejects.toThrow(/five million potential point matches/);
});

test.each([
  'join',
  'join-areas',
  'distribution-by-zone'
] as const)('projected CPU %s retains source polygon precision for subsequent filtering', async identifier => {
  const rounded = Math.fround(0.1);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [-0.5, 0],
      float32Cells: {mixed: [0]}
    })
  };
  const zones = createLayer(
    {
      name: 'Zones',
      features: [rounded, 0.2].map((reading, index) => ({
        type: 'Feature',
        geometry: gridPolygon([-1, -0.5, 1, 0.5], 2, 1, index),
        properties: {reading, mixed: rounded}
      })),
      summary: [grid, {label: 'float32Fields', value: '["reading"]'}]
    },
    'zones'
  );
  const points = layer('points', [point(-0.5, 0, {value: 0.1}), point(0.5, 0, {value: 0.2})]);
  const active = identifier === 'join-areas' ? points : zones;
  const target = active === zones ? points : zones;
  const tool = vectorTools.find(candidate => candidate.id === identifier)!;
  const input = {layer: active, layers: [active, target], rows: [1, 0], kind: active.kind};
  const values = getToolDefaults(tool, input, {
    target: target.id,
    ...(identifier === 'distribution-by-zone' && {field: 'value'})
  });
  const signal = new AbortController().signal;
  const wire = structuredClone(projectWorkerInput(tool, {...input, values, signal}));
  const result = await tool.run({...restoreWorkerInput(wire), signal});
  expect(markedFields(result)).toEqual(['reading']);
  expect(result.summary).toContainEqual(grid);
  if (identifier === 'distribution-by-zone')
    expect(
      result.features.find(feature => feature.properties['reading'] === rounded)?.properties[
        'median'
      ]
    ).toBe(0.1);
  const published = createLayer(result, 'published');
  for (const field of ['reading', 'mixed']) {
    const filtered = await getExecution('filter', published, {
      field,
      operator: 'atMost',
      value: '0.1'
    }).run();
    expect(
      filtered.features
        .map(feature => Number(feature.properties['reading']))
        .sort((left, right) => left - right)
    ).toEqual(field === 'reading' ? [rounded] : [rounded, 0.2]);
  }
});

test('automatic CPU grid fallback checks occupied rows and cells before building polygons', async () => {
  const points = layer('wide', [point(0), point(0), point(0, 30)]);
  const tool = processingTools.find(candidate => candidate.id === 'grid')!;
  const input: ToolRun = {
    layer: points,
    layers: [points],
    rows: [0, 1, 2],
    kind: 'point',
    values: {meters: 10_000},
    signal: new AbortController().signal
  };
  const aggregate = vi.spyOn(mapFeatures, 'aggregateGrid');
  try {
    await expect(runTool(tool, {...input, outputLimits: {rows: 1}})).rejects.toThrow(
      /1-row output budget/
    );
    await expect(runTool(tool, {...input, outputLimits: {cells: 5}})).rejects.toThrow(
      /5-cell output budget/
    );
    expect(aggregate).not.toHaveBeenCalled();
    const result = await runTool(tool, {...input, outputLimits: {rows: 2, cells: 6}});
    expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
    expect(result.features.map(feature => feature.properties['count'])).toEqual([2, 1]);
  } finally {
    aggregate.mockRestore();
  }
});

test.each([
  'source',
  'target'
])('transfer budgets bound the %s partition even for disjoint areas', async denseSide => {
  const nested = layer(
    'annuli',
    Array.from({length: 708}, (_, row): MapFeature => {
      const halfWidth = 1 + row / 1000;
      return {
        ...area({value: 1}),
        geometry: {
          type: 'Polygon',
          coordinates: [square(halfWidth), square(halfWidth - 0.0005).reverse()]
        }
      };
    })
  );
  const simple = layer('center', [
    {...area({value: 1}), geometry: {type: 'Polygon', coordinates: [square(0.5)]}}
  ]);
  const [source, target] = denseSide === 'source' ? [nested, simple] : [simple, nested];
  const execution = getExecution('change-of-support', source, {target: target.id, field: 'value'}, [
    target
  ]);
  expect(execution.issue).toBeUndefined();
  await expect(execution.run()).rejects.toThrow(/500,000 partition candidates/);
});

test('distance counts include the verified 998 m pair and only the selected rows', async () => {
  const points = layer('points', [
    point(0),
    point(0.00893199910583217, 0.0008797251267183468),
    point(0.001)
  ]);
  const execution = getExecution('count-within-distance', points, {meters: 1000}, [], [0, 1]);
  expect(execution.issue).toBeUndefined();
  expect((await execution.run()).features.map(feature => feature.properties['count'])).toEqual([
    2, 2
  ]);
});

test('distance counts use an inclusive radius across the antimeridian and union multipart matches', async () => {
  const origins = layer('origins', [
    {
      ...point(179.999),
      geometry: {
        type: 'MultiPoint',
        coordinates: [
          [179.999, 0],
          [179.9999, 0]
        ]
      }
    }
  ]);
  const locations = layer('targets', [point(-179.999), point(179.9995), point(0)]);
  const radius = greatCircleDistance([179.9999, 0], [-179.999, 0]);
  for (const [meters, count] of [
    [radius, 2],
    [radius - 1e-9, 1]
  ]) {
    const result = await getExecution(
      'count-within-distance',
      origins,
      {meters, target: locations.id},
      [locations]
    ).run();
    expect(result.features[0].properties['count']).toBe(count);
  }
});

test('the shared sphere index permits cancellation within a multipart origin without candidates', async () => {
  const origins = layer('origins', [
    {
      ...point(0),
      geometry: {
        type: 'MultiPoint',
        coordinates: Array.from({length: 2050}, () => [0, 0])
      }
    }
  ]);
  const locations = layer('targets', [point(90)]);
  const controller = new AbortController();
  const execution = getExecution('count-within-distance', origins, {target: locations.id}, [
    locations
  ]);
  let time = 0;
  const clock = vi.spyOn(performance, 'now').mockImplementation(() => (time += 25));
  try {
    await expect(
      execution.run({
        signal: controller.signal,
        progress: fraction => {
          if (fraction > 0 && fraction < 1) controller.abort();
        }
      })
    ).rejects.toMatchObject({name: 'AbortError'});
  } finally {
    clock.mockRestore();
  }
});

test('CPU Filter keeps double controls and treats the rounded cutoff as equal', async () => {
  const threshold = 0.2;
  const rounded = Math.fround(threshold);
  const values = [
    point(0, 0, {value: threshold, exact: threshold}),
    point(1, 0, {value: rounded, exact: rounded}),
    point(2, 0, {value: 0.1, exact: 0.1}),
    point(3, 0, {value: 0.3, exact: 0.3})
  ];
  const summary = [{label: 'float32Fields', value: '["value"]'}];
  const source = createLayer({name: 'values', features: values, summary}, 'values');
  const extracted = await getExecution('extract', source).run();
  expect(extracted.summary).toEqual(summary);
  const extractedLayer = createLayer(extracted, 'extracted');
  for (const [operator, expected] of [
    ['above', [0.3]],
    ['below', [0.1]],
    ['atLeast', [threshold, rounded, 0.3]],
    ['atMost', [threshold, rounded, 0.1]]
  ] as const) {
    const filtered = await getExecution('filter', extractedLayer, {
      field: 'value',
      operator,
      value: String(threshold)
    }).run();
    expect(filtered.features.map(feature => feature.properties['value'])).toEqual(expected);
    expect(filtered.summary).toEqual(summary);
  }
  const exact = await getExecution('filter', extractedLayer, {
    field: 'exact',
    operator: 'above',
    value: String(threshold)
  }).run();
  expect(exact.features.map(feature => feature.properties['exact'])).toEqual([0.3]);
});

test.each([
  'rank',
  'standardize',
  'lag'
] as const)('CPU %s preserves the source lattice and decimal comparisons in a workflow', async type => {
  const limit = 0.1;
  const rounded = Math.fround(limit);
  const meters = 1000;
  const computed = getResultField({type, field: 'value', meters});
  const layout = {width: 2, height: 2, spacing: [0.001, 0.001], firstCenter: [0, 0.001]};
  const source = createLayer(
    {
      name: 'Marked measurements',
      features: [
        point(0, 0.001, {value: Math.fround(0.4), band: 1, mixed: 1}),
        point(0.001, 0.001, {value: rounded, band: 2, mixed: 2}),
        point(0, 0, {value: Math.fround(0.2), band: 3, mixed: 3}),
        point(0.001, 0, {value: Math.fround(0.3), band: 4, mixed: 4})
      ],
      summary: [
        {label: 'float32Fields', value: JSON.stringify(['value', computed])},
        {
          label: 'grid',
          value: JSON.stringify({
            ...layout,
            float32Bands: ['band', computed],
            float32Cells: {mixed: [1, 3], [computed]: [0]}
          })
        }
      ]
    },
    'measurement'
  );
  const model = emptyWorkflow();
  model.steps = [
    {
      id: 'step-1',
      toolId: type,
      name: 'Computed column',
      engine: 'CPU',
      source: 'active',
      keep: false,
      values: {field: 'value', ...(type === 'lag' && {meters})}
    },
    {
      id: 'step-2',
      toolId: 'filter',
      name: 'Boundary row',
      engine: 'CPU',
      source: 'step-1',
      keep: true,
      values: {field: 'value', operator: 'atMost', value: String(limit)}
    }
  ];
  const input = {layer: source, kind: source.kind, layers: [source], rows: [3, 1, 0]};
  const result = await runWorkflow(
    model,
    input,
    {processingTools, runTool},
    {
      signal: new AbortController().signal
    }
  );
  const [output] = workflowOutputs(model, result);
  expect(output.features.map(feature => feature.properties['value'])).toEqual([rounded]);
  expect(output.features[0].properties[computed]).toEqual(expect.any(Number));
  const grid = output.summary?.find(item => item.label === 'grid');
  expect(JSON.parse(String(grid?.value))).toEqual({
    ...layout,
    float32Bands: ['band'],
    float32Cells: {mixed: [1, 3]}
  });
  const precision = output.summary?.find(item => item.label === 'float32Fields');
  const markedFields: unknown = JSON.parse(String(precision?.value));
  expect(markedFields).toContain('value');
  expect(markedFields).not.toContain(computed);
});

test('CPU attribute joins check the remaining budget before materializing all-match rows', async () => {
  const source = layer('source', [point(0, 0, {key: 'same', payload: 10})]);
  const target = layer('target', [point(1, 0, {key: 'same'}), point(2, 0, {key: 'same'})]);
  let payloadReads = 0;
  Object.defineProperty(source.features[0].properties, 'payload', {
    get() {
      payloadReads++;
      return 10;
    }
  });
  const execution = getExecution(
    'join-attributes',
    source,
    {target: target.id, field: 'key', foreign: 'key', duplicates: 'all'},
    [target]
  );
  await expect(execution.run({outputLimits: {rows: 1}})).rejects.toThrow(/1-row output budget/);
  expect(payloadReads).toBe(0);
  const result = await execution.run({outputLimits: {rows: 2}});
  expect(result.features.map(feature => feature.properties['payload'])).toEqual([10, 10]);
});

test('CPU merge checks selected fields and resolves same-name input layers by ID', async () => {
  const source = createLayer(
    {
      name: 'Sites',
      features: [point(0, 0, {selected: 1}), point(1, 0, {omitted: 2, extra: 3})]
    },
    'source'
  );
  const target = createLayer({name: 'Sites', features: [point(2, 0, {target: 4})]}, 'target');
  const merge = getExecution('merge-layers', source, {target: target.id}, [target], [0]);
  const result = await merge.run({outputLimits: {cells: 22}});
  expect(result.features.map(feature => feature.geometry)).toEqual([
    source.features[0].geometry,
    target.features[0].geometry
  ]);
  await expect(merge.run({outputLimits: {cells: 21}})).rejects.toThrow(/21-cell output budget/);
});

test('attribute joins prefix lookup precision and retain source masks for one row per cell', async () => {
  const rounded = Math.fround(0.1);
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 1,
      spacing: [1, 1],
      firstCenter: [0, 0],
      float32Cells: {mixed: [0]}
    })
  };
  const source = createLayer(
    {
      name: 'Lattice',
      features: ['first', 'second'].map((key, index) =>
        point(index, 0, {key, reading: rounded, mixed: rounded, 'joined.measurement': 1})
      ),
      summary: [grid, {label: 'float32Fields', value: '["reading"]'}]
    },
    'lattice'
  );
  const target = createLayer(
    {
      name: 'Lookup',
      features: [
        point(0, 0, {key: 'first', measurement: rounded}),
        point(1, 0, {key: 'first', measurement: 0.2}),
        point(2, 0, {key: 'second', measurement: 0.3})
      ],
      summary: [{label: 'float32Fields', value: '["measurement"]'}]
    },
    'lookup'
  );
  const field = 'joined.joined.measurement';
  const join = (duplicates: string) =>
    getExecution(
      'join-attributes',
      source,
      {target: target.id, field: 'key', foreign: 'key', duplicates},
      [target]
    ).run();
  const joined = await join('first');
  expect(markedFields(joined)).toEqual(['reading', field]);
  expect(joined.summary).toContainEqual(grid);
  const published = createLayer(joined, 'joined');
  for (const filteredField of [field, 'mixed']) {
    const filtered = await getExecution('filter', published, {
      field: filteredField,
      operator: 'atMost',
      value: '0.1'
    }).run();
    expect(filtered.features.map(feature => feature.properties['key'])).toEqual(
      filteredField === 'mixed' ? ['first', 'second'] : ['first']
    );
  }
  const expanded = await join('all');
  expect(expanded.features).toHaveLength(3);
  expect(markedFields(expanded)).toEqual(['reading', field]);
  expect(expanded.summary).not.toContainEqual(grid);
});

test('merge retains whole-field precision where all contributing layers agree', async () => {
  const rounded = Math.fround(0.1);
  const source = createLayer(
    {
      name: 'Source',
      features: [point(0, 0, {shared: 0.1, sourceOnly: rounded})],
      summary: [{label: 'float32Fields', value: '["sourceOnly"]'}]
    },
    'source'
  );
  const target = createLayer(
    {
      name: 'Target',
      features: [point(1, 0, {shared: rounded, targetOnly: rounded})],
      summary: [{label: 'float32Fields', value: '["shared","targetOnly"]'}]
    },
    'target'
  );
  const merged = await getExecution('merge-layers', source, {target: target.id}, [target]).run();
  expect(markedFields(merged)).toEqual(['sourceOnly', 'targetOnly']);
});

test('transfer target and ledger outputs preserve precision from the layer they copy', async () => {
  const rounded = Math.fround(0.1);
  const source = createLayer(
    {
      name: 'Source',
      features: [area({amount: 5, sourceReading: rounded})],
      summary: [{label: 'float32Fields', value: '["sourceReading"]'}]
    },
    'source'
  );
  const target = createLayer(
    {
      name: 'Target',
      features: [area({targetReading: rounded})],
      summary: [{label: 'float32Fields', value: '["targetReading"]'}]
    },
    'target'
  );
  for (const [ledger, expected] of [
    [true, 'sourceReading'],
    [false, 'targetReading']
  ] as const) {
    const result = await getExecution(
      'change-of-support',
      source,
      {target: target.id, field: 'amount', ledger},
      [target]
    ).run();
    expect(markedFields(result)).toEqual([expected]);
  }
});

test('CPU explode and intersection honor an output cap before appending a second result', async () => {
  const source = layer('multipart', [
    {
      ...point(0),
      geometry: {
        type: 'MultiPoint',
        coordinates: [
          [0, 0],
          [1, 0]
        ]
      }
    }
  ]);
  const subject = layer('subject', [area()]);
  const target = layer('overlapping', [area(), area()]);
  const options = {outputLimits: {rows: 1}};
  await expect(getExecution('explode', source).run(options)).rejects.toThrow(/1-row output budget/);
  await expect(
    getExecution('intersection', subject, {target: target.id}, [target]).run(options)
  ).rejects.toThrow(/1-row output budget/);
});

test('a buffer tool run rejects generated rings spanning the antimeridian', async () => {
  const points = layer('date line', [point(179.999), point(0)]);
  await expect(getExecution('buffer', points, {meters: 1000}).run()).rejects.toThrow(
    /buffer.*crosses the antimeridian/
  );
  expect(
    (await getExecution('buffer', points, {meters: 1000}, [], [1]).run()).features[0].geometry.type
  ).toBe('Polygon');
});

test('vector fixed names reject collisions in validation and direct execution', async () => {
  const attributes = {lengthMeters: 42, invalid: 42, median: 42, value: 1, allocated: 42};
  const source = layer('source', [area(attributes)]);
  const targets = layer('targets', [area({transferred: 42})]);
  const observations = layer('observations', [
    point(0, 0, {value: 1, occupiedMean: 42}),
    point(0.2, 0.2, {value: 2})
  ]);
  const countSource = layer('with count', [point(0, 0, {count: 42})]);
  const cases = [
    [getExecution('measure', source), 'lengthMeters'],
    [getExecution('check-validity', source), 'invalid'],
    [
      getExecution('distribution-by-zone', source, {field: 'value', target: observations.id}, [
        observations
      ]),
      'median'
    ],
    [
      getExecution('straight-line-catchments', observations, {target: countSource.id}, [
        countSource
      ]),
      'occupiedMean'
    ],
    [getExecution('count-within-distance', countSource), 'count'],
    [getExecution('change-of-support', source, {target: targets.id}, [targets]), 'transferred'],
    [
      getExecution('change-of-support', source, {target: targets.id, ledger: true}, [targets]),
      'allocated'
    ]
  ] as const;
  for (const [execution, field] of cases) {
    expect(execution.issue).toContain(`"${field}"`);
    await expect(execution.run()).rejects.toThrow(`"${field}"`);
  }
  const surface = getExecution(
    'straight-line-catchments',
    observations,
    {target: countSource.id, surface: true},
    [countSource]
  );
  expect(surface.issue).toBeUndefined();
  expect((await surface.run()).features[0].properties).toHaveProperty('facilityNumber');
});
