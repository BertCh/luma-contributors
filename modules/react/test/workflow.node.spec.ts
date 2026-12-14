// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test, vi} from 'vitest';
import {countWithinDistance, parseMapFeatures, type MapFeature} from '../src/map/features';
import {createLayer, loadLayers, saveLayers, type MapLayer} from '../src/workspace/session';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {rasterSample} from '../src/workspace/processing/raster';
import {motionSamples} from '../src/workspace/processing/motion';
import {WorkflowGraph} from '../src/workspace/processing/workflow-graph';
import {parseWorkflow} from '../src/workspace/processing/workflow';
import {
  executePipeline,
  preparePipeline,
  workflowHistory
} from '../src/workspace/processing/pipeline';
import {getReplaySource} from '../src/workspace/processing/history';
import {workflowPresets} from '../src/workspace/processing/workflow-presets';
import {
  emptyWorkflow,
  getStepInputs,
  getWorkflowLayerReference,
  normalizeLinks,
  portableValues,
  prepareWorkflowInput,
  retainWorkflowResults,
  runWorkflow,
  setWorkflowLayerBindings,
  workflowOutputs,
  type WorkflowDocument,
  type WorkflowRuntime,
  type WorkflowStep
} from '../src/workspace/processing/workflow-model';

const runtime = {processingTools, runTool};
const layer = createLayer(
  {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,reading\n0,0,3\n0.001,0,6\n0.002,0,10\n1,1,42')
  },
  'session-local'
);
const signal = new AbortController().signal;
function projectFor(
  active: MapLayer,
  rows = active.features.map((_, row) => row),
  layers = [active]
) {
  return prepareWorkflowInput({layer: active, layers, rows, kind: active.kind});
}
const project = projectFor(layer, [0, 1, 3]);
const fork = workflowPresets(project).find(model => model.name === 'Rank and standardize')!;
const join = workflowPresets(project).find(model => model.name === 'Neighbors within 1 km')!;

test('workflow documents reject dangling, reordered and cyclic edges or injected values', () => {
  const parse = (model: WorkflowDocument) => parseWorkflow(JSON.stringify(model));
  expect(parse(join)).toEqual(join);
  const [points, counts] = join.steps;
  for (const steps of [
    [points, points],
    [counts, points],
    [points, {...counts, values: {target: 'step-2'}}],
    [points, {...counts, source: 'unknown'}],
    [{...points, toolId: 'eval'}],
    [{...points, values: {code: 'alert()'}}],
    [points, {...counts, values: {meters: 'not a number'}}]
  ]) {
    expect(() => parse({...join, steps})).toThrow();
  }
  expect(() => parseWorkflow(JSON.stringify({...join, features: []}))).toThrow();
});

test('the neighborhood preset counts the filtered source and keeps the declared result', async () => {
  const result = await runWorkflow(join, project, runtime, {signal});
  const [output] = workflowOutputs(join, result);
  expect(output.name).toBe('Counts including each origin');
  expect(output.features.map(feature => feature.properties['count'])).toEqual([2, 2, 1]);
  expect(result.size).toBe(2);
  expect(layer.features).toHaveLength(4);
  const markup = renderToStaticMarkup(
    createElement(WorkflowGraph, {
      model: join,
      project,
      tools: processingTools,
      selected: 'step-2',
      results: result,
      choose: () => {}
    })
  );
  expect(markup).toContain('Counts including each origin');
  expect(markup).toContain('aria-pressed="true"');
  expect(markup).toContain('CPU · 3 rows');
  expect(markup.match(/<g data-active=/g)).toHaveLength(2);
});

test('the 1 km preset includes each origin and its neighbor 998 meters away', async () => {
  const source = createLayer(
    {
      name: 'Boundary observations',
      features: parseMapFeatures('lon,lat\n0,0\n0.00893199910583217,0.0008797251267183468\n0.03,0')
    },
    'boundary'
  );
  const input = projectFor(source);
  const preset = workflowPresets(input).find(model => model.name === 'Neighbors within 1 km')!;
  const model: WorkflowDocument = {
    ...preset,
    steps: [preset.steps[0], {...preset.steps[1], engine: 'CPU'}]
  };
  const [output] = workflowOutputs(model, await runWorkflow(model, input, runtime, {signal}));
  expect(output.features.map(feature => feature.properties['count'])).toEqual([2, 2, 1]);
  expect(output.features).toEqual(countWithinDistance(source.features, source.features, 1000));
  expect(output.summary).toContainEqual({label: 'Engine', value: 'CPU'});
});

test.each([
  'point',
  'polygon'
] as const)('the 1 km preset excludes count collisions in selected %s features', async kind => {
  const features: MapFeature[] = Array.from({length: 3}, (_, row) => {
    const longitude = row * 0.001;
    return {
      type: 'Feature',
      properties: row === 2 ? {count: 0} : {},
      geometry:
        kind === 'point'
          ? {type: 'Point', coordinates: [longitude, 0]}
          : {
              type: 'Polygon',
              coordinates: [
                [
                  [longitude, 0],
                  [longitude + 0.0002, 0],
                  [longitude + 0.0002, 0.0002],
                  [longitude, 0.0002],
                  [longitude, 0]
                ]
              ]
            }
    };
  });
  const source = createLayer({name: 'Distance input', features}, 'distance-input');
  const name = 'Neighbors within 1 km';
  expect(workflowPresets(projectFor(source)).find(model => model.name === name)).toBeUndefined();
  const input = projectFor(source, [0, 1]);
  const model = workflowPresets(input).find(model => model.name === name)!;
  const [output] = workflowOutputs(model, await runWorkflow(model, input, runtime, {signal}));
  expect(output.features.map(feature => feature.properties['count'])).toEqual([2, 2]);
});

test.each([
  {kind: 'line', name: 'Length and rank'},
  {kind: 'polygon', name: 'Area and perimeter'}
] as const)('$name skips collisions and can measure a selection with clean attributes', async ({
  kind,
  name
}) => {
  const clean: MapFeature[] = Array.from({length: 3}, (_, row) => ({
    type: 'Feature',
    properties: {},
    geometry:
      kind === 'line'
        ? {
            type: 'LineString',
            coordinates: [
              [row, 0],
              [row, (row + 1) * 0.001]
            ]
          }
        : {
            type: 'Polygon',
            coordinates: [
              [
                [row, 0],
                [row + 0.001, 0],
                [row + 0.001, (row + 1) * 0.001],
                [row, (row + 1) * 0.001],
                [row, 0]
              ]
            ]
          }
  }));
  for (const property of ['areaSquareMeters', 'Rank · lengthMeters']) {
    const source = createLayer(
      {
        name: 'Measurement input',
        features: clean.map((feature, row) =>
          row === 2 ? {...feature, properties: {[property]: 0}} : feature
        )
      },
      'measure-input'
    );
    expect(workflowPresets(projectFor(source)).find(model => model.name === name)).toBeUndefined();
    const input = projectFor(source, [0, 1]);
    const model = workflowPresets(input).find(model => model.name === name)!;
    expect(model.steps[0].toolId).toBe(property === 'areaSquareMeters' ? 'extract' : 'measure');
    const outputs = workflowOutputs(model, await runWorkflow(model, input, runtime, {signal}));
    expect(outputs.map(output => output.features.length)).toEqual([2, 2]);
  }
});

test('rank and standardize chooses a varying selected field and skips a constant selection', async () => {
  const source = createLayer(
    {
      name: 'Scores',
      style: {field: 'constant'},
      features: parseMapFeatures('lon,lat,constant,score\n0,0,0,2\n1,1,0,3\n2,2,1,4')
    },
    'scores'
  );
  const input = projectFor(source, [0, 1]);
  const name = 'Rank and standardize';
  const model = workflowPresets(input).find(model => model.name === name)!;
  expect(model.steps.slice(1).map(step => step.values['field'])).toEqual(['score', 'score']);
  expect(workflowOutputs(model, await runWorkflow(model, input, runtime, {signal}))).toHaveLength(
    2
  );
  expect(workflowPresets(projectFor(source, [0])).some(model => model.name === name)).toBe(false);
});

test('rank and standardize ignores generated-field conflicts found only outside the selection', async () => {
  const source = createLayer(
    {
      name: 'Sparse scores',
      features: layer.features.slice(0, 3).map((feature, row) => ({
        ...feature,
        properties: {
          ...feature.properties,
          ...(row === 2 && {'Rank · reading': 9, 'Z-score · reading': 1})
        }
      }))
    },
    'sparse-scores'
  );
  const input = projectFor(source, [0, 1]);
  const model = workflowPresets(input).find(model => model.name === 'Rank and standardize')!;
  expect(model.steps.slice(1).map(step => step.values['field'])).toEqual(['reading', 'reading']);
  expect(workflowOutputs(model, await runWorkflow(model, input, runtime, {signal}))).toHaveLength(
    2
  );
});

test('the elevation interpolation preset requires eligible selected observations', () => {
  const valid = createLayer(
    {
      name: 'Elevation samples',
      features: parseMapFeatures(
        'lon,lat,Elevation\n0,0,10\n0.01,0.01,11\n0.02,0.01,12\n0.01,0.02,13\n0.02,0.02,14\n0.03,0.02,15'
      )
    },
    'elevation'
  );
  const partial = createLayer(
    {
      name: valid.name,
      features: valid.features.map((feature, row) =>
        row < 5 ? {...feature, properties: {}} : feature
      )
    },
    valid.id
  );
  const preset = (input: ReturnType<typeof projectFor>) =>
    workflowPresets(input).find(model => model.name === 'Interpolate elevation and shade relief');
  expect(preset(projectFor(valid, [0, 1, 2, 3, 4]))?.steps[0].toolId).toBe('idw-surface');
  expect(preset(projectFor(partial, [0, 1, 2, 3, 4]))).toBeUndefined();
});

test('targeted runs skip sibling branches, reuse inputs and block partial publication', async () => {
  const first = await runWorkflow(fork, project, runtime, {signal, target: 'step-2'});
  expect([...first.keys()]).toEqual(['step-1', 'step-2']);
  expect(() => workflowOutputs(fork, first)).toThrow(/all steps/);
  const result = await runWorkflow(fork, project, runtime, {signal, results: first});
  expect(result.get('step-1')).toBe(first.get('step-1'));
  expect(result.get('step-2')).toBe(first.get('step-2'));
  expect(workflowOutputs(fork, result).map(output => output.name)).toEqual([
    'Standardized reading',
    'Rank by reading'
  ]);
  const edited = structuredClone(fork);
  edited.steps[1].values['field'] = 'unknown';
  const retained = retainWorkflowResults(fork, edited, result, processingTools);
  expect([...retained.keys()]).toEqual(['step-1', 'step-3']);
  await expect(
    runWorkflow(edited, project, runtime, {signal, results: retained})
  ).rejects.toThrow();
  edited.steps[0].toolId = 'centers';
  expect(retainWorkflowResults(fork, edited, result, processingTools).size).toBe(0);
});

test('cancelling on the first result prevents execution of dependent steps', async () => {
  const controller = new AbortController();
  let completed = 0;
  await expect(
    runWorkflow(fork, project, runtime, {
      signal: controller.signal,
      onResult: results => {
        completed = results.size;
        controller.abort();
      }
    })
  ).rejects.toMatchObject({name: 'AbortError'});
  expect(completed).toBe(1);
});

test('named secondary layers can rebind after import without serializing session IDs', async () => {
  const other = createLayer(
    {name: 'Facilities', features: layer.features.slice(0, 2)},
    'ephemeral'
  );
  const tool = processingTools.find(tool => tool.id === 'nearest')!;
  const values = portableValues(tool, {target: other.id}, [layer, other]);
  const model = {...fork, steps: [{...fork.steps[0], toolId: tool.id, keep: true, values}]};
  expect(values).toEqual({target: 'layer:Facilities'});
  expect(JSON.stringify(model)).not.toContain(other.id);
  const restored = projectFor(layer, [3], [layer, {...other, id: 'fresh-id'}]);
  expect(
    workflowOutputs(model, await runWorkflow(model, restored, runtime, {signal}))[0].features
  ).toHaveLength(1);
  const duplicate = projectFor(layer, [0], [layer, other, {...other, id: 'another'}]);
  await expect(runWorkflow(model, duplicate, runtime, {signal})).rejects.toThrow(/replacement/);
});

test('terrain and fleet samples bind real catalog tools, including both downstream branches', async () => {
  const terrain = projectFor(createLayer(rasterSample, 'valley'));
  const model = workflowPresets(terrain)[0];
  const result = await runWorkflow(model, terrain, runtime, {signal, target: 'step-3'});
  expect(result.get('step-3')?.layer.count).toBe(terrain.rows.length);
  expect(result.has('step-2')).toBe(false);
  const tracks = projectFor(createLayer(motionSamples[0], 'fleet'));
  const fleet = workflowPresets(tracks)[0];
  expect(workflowOutputs(fleet, await runWorkflow(fleet, tracks, runtime, {signal}))).toHaveLength(
    3
  );
});

test('a multi-layer network workflow reuses explicit named bindings after map layer reordering', async () => {
  const {networkSamples} = await import('../src/workspace/processing/network');
  const layers = networkSamples.map((dataset, index) => createLayer(dataset, 'fixture-' + index));
  const project = projectFor(layers[0], undefined, layers);
  const model = workflowPresets(project)[0];
  expect(model.name).toBe('Bridge closure scenario');
  const reordered = projectFor(layers[0], undefined, [...layers].reverse());
  const result = await runWorkflow(model, reordered, runtime, {signal});
  expect(workflowOutputs(model, result).map(output => output.features.length)).toEqual([
    layers[2].count,
    layers[1].count
  ]);
});

test('same-input searches remain bound to a replacement selection and discard hidden inputs', async () => {
  const tool = processingTools.find(tool => tool.id === 'nearest')!;
  const values = normalizeLinks(tool, {target: project.layer.id}, project.layer.id);
  expect(values).toEqual({target: 'self'});
  const model = {...fork, steps: [{...fork.steps[0], toolId: 'nearest', keep: true, values}]};
  const replacement = projectFor({...layer, name: 'New locations'}, [0, 1]);
  const result = await runWorkflow(model, replacement, runtime, {signal});
  expect(workflowOutputs(model, result)[0].features).toHaveLength(2);
  const periods = processingTools.find(tool => tool.id === 'period-comparison')!;
  const settings = normalizeLinks(periods, {source: 'time', target: 'layer:Removed'});
  expect(settings['target']).toBe('');
});

test('a public run resolves named primary and secondary layers from raw or prepared input', async () => {
  const target = createLayer({name: 'Depots', features: layer.features.slice(2)}, 'target');
  const input = {layer, layers: [layer, target], kind: layer.kind, rows: [0]};
  const model = {
    ...emptyWorkflow(),
    steps: [
      {
        ...fork.steps[0],
        toolId: 'nearest',
        source: 'layer:Sites',
        keep: true,
        values: {target: 'layer:Depots'}
      }
    ]
  };
  for (const source of [input, prepareWorkflowInput(input)]) {
    const [output] = workflowOutputs(model, await runWorkflow(model, source, runtime, {signal}));
    expect(output.features).toHaveLength(layer.count);
    expect(output.features[2].properties['nearestMeters']).toBe(0);
  }
});

test('explicit layer IDs distinguish same-named targets for nearest and merge', async () => {
  const target = createLayer(
    {
      name: layer.name,
      features: parseMapFeatures('lon,lat,reading\n40,10,7\n41,11,8')
    },
    'different'
  );
  const input = {layer, layers: [layer, target], kind: layer.kind, rows: [0]};
  for (const toolId of ['nearest', 'merge-layers']) {
    const model = preparePipeline(input, [{toolId, engine: 'CPU', values: {target: target.id}}]);
    const results = await executePipeline(input, model, signal, () => {});
    const [output] = workflowOutputs(model, results);
    if (toolId === 'nearest')
      expect(output.features[0].properties['nearestMeters']).toBeGreaterThan(1_000_000);
    else
      expect(output.features.map(feature => feature.properties['reading'])).toEqual([
        '3',
        '7',
        '8'
      ]);
    const published = createLayer(output, 'published');
    const [record] = workflowHistory(model, results, input.layers, input, [published]);
    expect(record).toMatchObject({
      layerId: layer.id,
      outputId: published.id,
      engine: 'CPU',
      values: {target: target.id}
    });
    expect(getReplaySource(record, input.layers)).toBe(layer);
    const decoy = createLayer({...target, name: String(model.steps[0].values['target'])}, 'decoy');
    const reopened = parseWorkflow(JSON.stringify(model));
    expect(JSON.stringify(reopened)).not.toContain(target.id);
    await expect(
      runWorkflow(reopened, {...input, layers: [...input.layers, decoy]}, runtime, {signal})
    ).rejects.toThrow(/replacement for Sites/);
  }
  const nearest = processingTools.find(tool => tool.id === 'nearest')!;
  const self = portableValues(
    nearest,
    normalizeLinks(nearest, {target: layer.id}, layer.id),
    input.layers
  );
  expect(self).toEqual({target: 'self'});
  const model = {
    ...emptyWorkflow(),
    steps: [{...fork.steps[0], toolId: nearest.id, keep: true, values: self}]
  };
  const result = await runWorkflow(model, {...input, rows: [1, 2]}, runtime, {signal});
  expect(result.get('step-1')?.layer.count).toBe(2);
});

test('explicit same-name primary and secondary aliases resolve to distinct map IDs', async () => {
  const other = createLayer({name: layer.name, features: layer.features.slice(2)}, 'other-sites');
  const layers = [layer, other];
  const input = {layer, layers, kind: layer.kind, rows: [0]};
  const model = preparePipeline(input, [
    {toolId: 'merge-layers', source: other.id, values: {target: layer.id}}
  ]);
  expect(model.steps[0].values['target']).not.toBe(model.steps[0].source);
  const results = await executePipeline(input, model, signal, () => {});
  const [published] = workflowOutputs(model, results);
  const [record] = workflowHistory(model, results, layers, input, [
    createLayer(published, 'published')
  ]);
  expect(record).toMatchObject({
    layerId: other.id,
    source: other.name,
    inputCount: 2,
    values: {target: layer.id}
  });
  expect(getReplaySource(record, layers)).toBe(other);
});

test('adding primary and secondary bindings cannot reuse unresolved references in a reopened model', async () => {
  const other = createLayer(
    {name: layer.name, features: layer.features.slice(2)},
    'duplicate-sites'
  );
  const layers = [layer, other];
  const input = {layer, layers, kind: layer.kind, rows: [0]};
  const saved = preparePipeline(input, [
    {toolId: 'merge-layers', source: other.id, engine: 'CPU', values: {target: layer.id}}
  ]);
  const reopened = parseWorkflow(JSON.stringify(saved));
  const tool = processingTools.find(tool => tool.id === 'merge-layers')!;
  const reserved = new Set(getStepInputs(reopened.steps[0], tool));
  const bindings = new Map<string, string>();
  const source = getWorkflowLayerReference(layer, layers, bindings, reserved);
  const values = portableValues(tool, {target: other.id}, layers, bindings, reserved);
  const model = setWorkflowLayerBindings(
    {
      ...reopened,
      steps: [...reopened.steps, {...reopened.steps[0], id: 'step-2', source, values}]
    },
    bindings
  );
  expect(reserved.has(source)).toBe(false);
  expect(reserved.has(String(values['target']))).toBe(false);
  expect(model.steps[0]).toEqual(reopened.steps[0]);
  const preview = await runWorkflow(model, input, runtime, {signal, target: 'step-2'});
  expect(
    preview.get('step-2')?.layer.features.map(feature => feature.properties['reading'])
  ).toEqual(['3', '6', '10', '42', '10', '42']);
  await expect(runWorkflow(model, input, runtime, {signal})).rejects.toThrow(
    /replacement for Sites/
  );
});

test('float32 field metadata leaves cached and fresh threshold membership consistent', async () => {
  const source = createLayer(
    {
      name: 'Threshold samples',
      features: layer.features.slice(0, 2).map((feature, row) => ({
        ...feature,
        properties: {reading: row ? 1 : Math.fround(0.7)}
      }))
    },
    'threshold'
  );
  const marked = {...source, summary: [{label: 'float32Fields', value: '["reading"]'}]};
  const model: WorkflowDocument = {
    ...emptyWorkflow(),
    steps: [
      {
        ...fork.steps[0],
        toolId: 'filter',
        engine: 'CPU',
        keep: true,
        values: {field: 'reading', operator: 'atLeast', value: '0.7'}
      }
    ]
  };
  const first = await runWorkflow(model, projectFor(source), runtime, {signal});
  expect(first.get('step-1')?.layer.count).toBe(2);
  const second = await runWorkflow(model, projectFor(marked), runtime, {signal, results: first});
  expect(second.get('step-1')?.layer.count).toBe(2);
});

test('cached steps are invalidated by changed ordered rows and equal-sized source replacements', async () => {
  const input = {layer, layers: [layer], kind: layer.kind, rows: [0, 1]};
  const result = await runWorkflow(fork, input, runtime, {signal});
  const reordered = await runWorkflow(fork, {...input, rows: [1, 0]}, runtime, {
    signal,
    results: result
  });
  expect(
    reordered.get('step-1')?.layer.features.map(feature => feature.properties['reading'])
  ).toEqual(['6', '3']);
  expect(reordered.get('step-2')).not.toBe(result.get('step-2'));
  const replacement = createLayer(
    {
      name: layer.name,
      features: layer.features.map(feature => ({
        ...feature,
        properties: {reading: Number(feature.properties['reading']) + 10}
      }))
    },
    layer.id
  );
  const replaced = await runWorkflow(
    fork,
    {...input, layer: replacement, layers: [replacement]},
    runtime,
    {signal, results: result}
  );
  expect(
    replaced.get('step-1')?.layer.features.map(feature => feature.properties['reading'])
  ).toEqual([13, 16]);
});

test('cached results depend on resolved secondary layers even when their name and size match', async () => {
  const original = createLayer({name: 'Depots', features: layer.features.slice(0, 2)}, 'depots');
  const replacement = createLayer(
    {name: original.name, features: layer.features.slice(2)},
    original.id
  );
  const model = {
    ...emptyWorkflow(),
    steps: [{...fork.steps[0], toolId: 'nearest', keep: true, values: {target: 'layer:Depots'}}]
  };
  const input = {layer, layers: [layer, original], kind: layer.kind, rows: [0]};
  const first = await runWorkflow(model, input, runtime, {signal});
  const second = await runWorkflow(model, {...input, layers: [layer, replacement]}, runtime, {
    signal,
    results: first
  });
  expect(first.get('step-1')?.layer.features[0].properties['nearestMeters']).toBe(0);
  expect(second.get('step-1')?.layer.features[0].properties['nearestMeters']).toBeGreaterThan(0);
});

test('changed settings invalidate their own result and downstream consumers', async () => {
  const model = {
    ...join,
    steps: [...join.steps, {...join.steps[0], id: 'step-3', source: 'step-2', keep: true}]
  };
  const first = await runWorkflow(model, project, runtime, {signal});
  const edited = structuredClone(model);
  edited.steps[1].values['meters'] = 1;
  const second = await runWorkflow(edited, project, runtime, {signal, results: first});
  expect(second.get('step-1')).toBe(first.get('step-1'));
  expect(second.get('step-2')).not.toBe(first.get('step-2'));
  expect(second.get('step-3')?.layer.features.map(feature => feature.properties['count'])).toEqual([
    1, 1, 1
  ]);
});

test('the selected engine reaches the runtime and is part of cache provenance', async () => {
  const execute = vi.fn<typeof runTool>(async (_tool, run) => ({
    name: 'Engine result',
    features: run.rows.map(row => run.layer.features[row])
  }));
  const tracked = {...runtime, runTool: execute};
  const model = {...emptyWorkflow(), steps: [{...fork.steps[1], source: 'active'}]};
  const first = await runWorkflow(model, project, tracked, {signal});
  expect(execute.mock.calls[0][1]).not.toHaveProperty('engine');
  const cpu: WorkflowDocument = {...model, steps: [{...model.steps[0], engine: 'CPU'}]};
  const second = await runWorkflow(cpu, project, tracked, {signal, results: first});
  expect(execute.mock.calls[1][1].engine).toBe('CPU');
  expect(second.get('step-2')).not.toBe(first.get('step-2'));
  expect(retainWorkflowResults(model, cpu, first, processingTools).size).toBe(0);
  await runWorkflow(cpu, project, tracked, {signal, results: second});
  expect(execute).toHaveBeenCalledTimes(2);
});

test('automatic selection ignores an engine carried by a structurally compatible input', async () => {
  const execute = vi.fn<typeof runTool>(async (_tool, run) => ({
    name: run.engine ?? 'Automatic',
    features: run.rows.map(row => run.layer.features[row])
  }));
  const tracked = {...runtime, runTool: execute};
  const model = {...emptyWorkflow(), steps: [{...fork.steps[0], name: '', keep: true}]};
  const input = {layer, layers: [layer], kind: layer.kind, rows: [0]};
  const toolRun = {...input, signal, values: {}, engine: 'CPU' as const};
  const result = await runWorkflow(model, toolRun, tracked, {signal});
  expect(execute.mock.calls[0][1]).not.toHaveProperty('engine');
  expect(result.get('step-1')?.layer.name).toBe('Automatic');
  const reused = await runWorkflow(model, input, tracked, {signal, results: result});
  expect(reused.get('step-1')).toBe(result.get('step-1'));
  expect(execute).toHaveBeenCalledTimes(1);
});

test('cached report results are charged again without enumerating their rows', async () => {
  const enumerate = vi.fn(Reflect.ownKeys);
  const table = [{first: 1}, {second: 2}, {first: 3, second: 4}].map(
    row =>
      new Proxy<Record<string, number>>(Object.fromEntries(Object.entries(row)), {
        ownKeys: enumerate
      })
  );
  const execute = vi.fn<typeof runTool>(async (_tool, run) => ({
    name: 'Sparse report',
    features: run.rows.map(row => run.layer.features[row]),
    table
  }));
  const tracked = {...runtime, runTool: execute};
  const model = {...emptyWorkflow(), steps: [{...fork.steps[0], keep: true}]};
  const input = projectFor(layer, [0]);
  const first = await runWorkflow(model, input, tracked, {signal});
  expect(enumerate).toHaveBeenCalledTimes(3);
  const second = await runWorkflow(model, input, tracked, {signal, results: first});
  expect(second.get('step-1')).toBe(first.get('step-1'));
  await expect(
    runWorkflow(model, input, tracked, {signal, results: second, outputLimits: {cells: 11}})
  ).rejects.toThrow(/cell output budget/);
  expect(enumerate).toHaveBeenCalledTimes(3);
  expect(execute).toHaveBeenCalledTimes(1);
});

test.each([
  {outputLimits: {rows: 10}, permittedSteps: 4, message: /row output budget/},
  {outputLimits: {cells: 23}, permittedSteps: 2, message: /cell output budget/},
  {
    outputLimits: {estimatedBytes: 500},
    permittedSteps: 2,
    message: /estimated output memory budget/
  }
])('rejects a growing merge before allocation ($outputLimits)', async ({
  outputLimits,
  permittedSteps,
  message
}) => {
  const execute = vi.fn(runTool);
  const model = {
    ...emptyWorkflow(),
    steps: Array.from(
      {length: 5},
      (_, index): WorkflowStep => ({
        ...fork.steps[0],
        id: 'step-' + (index + 1),
        toolId: index < 2 ? 'extract' : 'merge-layers',
        source: index < 2 ? 'active' : 'step-' + index,
        values: index < 2 ? {} : {target: 'step-' + (index - 1)},
        keep: index === 4
      })
    )
  };
  await expect(
    runWorkflow(
      model,
      projectFor(layer, [0]),
      {...runtime, runTool: execute},
      {signal, outputLimits}
    )
  ).rejects.toThrow(message);
  expect(execute).toHaveBeenCalledTimes(permittedSteps);
});

test.each([
  'CPU',
  'WebGPU'
] as const)('exploding a MultiPoint rejects excess output before %s dispatch', async engine => {
  const execute = vi.fn(runTool);
  const source = createLayer(
    {
      name: 'Multipart',
      features: [
        {
          type: 'Feature',
          properties: {},
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [1, 1],
              [2, 2]
            ]
          }
        }
      ]
    },
    'multipart'
  );
  const model = {
    ...emptyWorkflow(),
    steps: [{...fork.steps[0], toolId: 'explode', engine, keep: true}]
  };
  await expect(
    runWorkflow(
      model,
      projectFor(source),
      {...runtime, runTool: execute},
      {signal, outputLimits: {rows: 2}}
    )
  ).rejects.toThrow(/2-row output budget/);
  expect(execute).not.toHaveBeenCalled();
});

test('merge preflight ignores fields found only in unselected source rows', async () => {
  const source = createLayer(
    {
      name: 'Sparse source',
      features: layer.features.slice(0, 2).map((feature, row) => ({
        ...feature,
        properties: row ? {unused: 1, extra: 2} : {reading: 3}
      }))
    },
    'merge-source'
  );
  const target = createLayer(
    {
      name: 'Lookup',
      features: layer.features.slice(2, 3).map(feature => ({
        ...feature,
        properties: {lookup: 4}
      }))
    },
    'merge-target'
  );
  const model: WorkflowDocument = {
    ...emptyWorkflow(),
    steps: [
      {
        ...fork.steps[0],
        toolId: 'merge-layers',
        engine: 'CPU',
        keep: true,
        values: {target: 'layer:Lookup'}
      }
    ]
  };
  const result = await runWorkflow(model, projectFor(source, [0], [source, target]), runtime, {
    signal,
    outputLimits: {cells: 22}
  });
  expect(result.get('step-1')?.layer.count).toBe(2);
  expect(result.get('step-1')?.layer.keys).toEqual([
    'reading',
    'source.layer',
    'source.row',
    'source.id',
    'lookup'
  ]);
});

test('a data-dependent join checks the remaining workflow limit before allocating output', async () => {
  const source = createLayer(
    {
      name: 'Join source',
      features: layer.features.slice(0, 1).map(feature => ({
        ...feature,
        properties: {key: 'a'}
      }))
    },
    'join-source'
  );
  const lookup = createLayer(
    {
      name: 'Join lookup',
      features: layer.features.slice(1).map(feature => ({
        ...feature,
        properties: {key: 'a'}
      }))
    },
    'join-lookup'
  );
  const model: WorkflowDocument = {
    ...emptyWorkflow(),
    steps: [
      fork.steps[0],
      {
        ...fork.steps[1],
        toolId: 'join-attributes',
        engine: 'CPU',
        keep: true,
        values: {field: 'key', foreign: 'key', target: 'layer:Join lookup', duplicates: 'all'}
      }
    ]
  };
  const materialized = vi.fn();
  const execute = vi.fn<WorkflowRuntime['runTool']>(async (tool, run) => {
    const dataset = await runTool(tool, run);
    materialized(tool.id);
    return dataset;
  });
  await expect(
    runWorkflow(
      model,
      projectFor(source, [0], [source, lookup]),
      {...runtime, runTool: execute},
      {
        signal,
        outputLimits: {rows: 3}
      }
    )
  ).rejects.toThrow(/2-row output budget/);
  expect(execute.mock.calls[1][1].outputLimits?.rows).toBe(2);
  expect(materialized.mock.calls).toEqual([['extract']]);
});

test('a published and reopened raster step preserves gaps in the next focal calculation', async () => {
  const source = createLayer(
    {
      name: 'Lattice',
      features: parseMapFeatures('lon,lat,value\n0,1,1\n1,1,5\n2,1,9\n0,0,1\n1,0,5\n2,0,9')
    },
    'lattice'
  );
  const fill: WorkflowStep = {
    ...fork.steps[0],
    toolId: 'raster-fill',
    engine: 'CPU',
    keep: true,
    values: {field: 'value'}
  };
  const focal: WorkflowStep = {
    ...fork.steps[1],
    toolId: 'raster-focal',
    engine: 'CPU',
    keep: true,
    values: {field: 'Filled'}
  };
  const model = {...emptyWorkflow(), steps: [fill, focal]};
  const result = await runWorkflow(model, projectFor(source, [0, 2, 3, 5]), runtime, {signal});
  const [focalOutput, filledOutput] = workflowOutputs(model, result);
  const focalValues = (output: typeof focalOutput) =>
    output.features.map(feature => feature.properties['Focal mean']);
  expect(focalValues(focalOutput)).toEqual([1, 9, 1, 9]);
  const [reopened] = loadLayers(saveLayers([createLayer(filledOutput, 'published')]));
  expect(reopened.summary?.find(item => item.label === 'grid')?.value).toContain('"width":3');
  const extractThenFocal = {...model, steps: [fork.steps[0], focal]};
  const extracted = await runWorkflow(extractThenFocal, projectFor(reopened), runtime, {signal});
  expect(focalValues(workflowOutputs(extractThenFocal, extracted)[0])).toEqual([1, 9, 1, 9]);

  const extractOriginal = {...model, steps: [fork.steps[0], {...focal, values: {field: 'value'}}]};
  const fromOriginal = await runWorkflow(
    extractOriginal,
    projectFor(source, [0, 2, 3, 5]),
    runtime,
    {signal}
  );
  expect(focalValues(workflowOutputs(extractOriginal, fromOriginal)[0])).toEqual([1, 9, 1, 9]);
  const grid = reopened.summary!.find(item => item.label === 'grid')!;
  const precision = {
    ...grid,
    value: JSON.stringify({...JSON.parse(String(grid.value)), float32Bands: ['Filled']})
  };
  const precise = createLayer({...reopened, summary: [precision]}, reopened.id);
  const intermediates: WorkflowStep[] = [
    {...fork.steps[0], toolId: 'rank', values: {field: 'Filled'}},
    {...fork.steps[0], toolId: 'filter', values: {field: 'Filled', operator: 'above', value: '0'}}
  ];
  for (const intermediate of intermediates) {
    const chained: WorkflowDocument = {
      ...model,
      steps: [
        fill,
        {...intermediate, id: 'step-2', source: 'step-1', engine: 'CPU'},
        {...focal, id: 'step-3', source: 'step-2'}
      ]
    };
    const result = await runWorkflow(chained, projectFor(source, [0, 2, 3, 5]), runtime, {signal});
    expect(focalValues(workflowOutputs(chained, result)[0])).toEqual([1, 9, 1, 9]);
    const fromPublished: WorkflowDocument = {
      ...model,
      steps: [{...intermediate, engine: 'CPU'}, focal]
    };
    const continued = await runWorkflow(fromPublished, projectFor(precise), runtime, {signal});
    expect(continued.get('step-1')?.layer.summary).toContainEqual(precision);
    expect(focalValues(workflowOutputs(fromPublished, continued)[0])).toEqual([1, 9, 1, 9]);
  }
});

test('extracting from an incomplete point grid does not declare a complete source lattice', async () => {
  const source = createLayer(
    {name: 'Scattered samples', features: parseMapFeatures('lon,lat,value\n0,1,1\n1,1,5\n0,0,9')},
    'scattered'
  );
  const model = {...emptyWorkflow(), steps: [{...fork.steps[0], keep: true}]};
  const result = await runWorkflow(model, projectFor(source, [0, 1]), runtime, {signal});
  expect(workflowOutputs(model, result)[0].summary?.some(item => item.label === 'grid')).toBe(
    false
  );
});
