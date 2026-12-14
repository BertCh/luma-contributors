// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, test, vi} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {cpuEngines} from '../src/workspace/processing/cpu';
import {loadNativeCpuTool} from '../src/workspace/processing/cpu/native';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {gpuEngines} from '../src/workspace/processing/gpu';
import {acquireSharedDevice, provideSharedDevice} from '../src/workspace/processing/gpu/device';
import {
  checkStatusWord,
  isAtMostFloat32,
  packLineVertices,
  packNumericColumn,
  packPointPositions,
  packPolygonRings,
  packRegularGrid,
  readFloat32Buffer,
  readUint32Buffer
} from '../src/workspace/processing/gpu/pack';
import {
  captureRunInputs,
  getReplaySource,
  getRequestedRunEngine,
  getSourceRevision,
  readProcessing,
  recordRuns,
  saveProcessing,
  type RunRecord
} from '../src/workspace/processing/history';
import {
  executePipeline,
  preparePipeline,
  workflowHistory
} from '../src/workspace/processing/pipeline';
import {
  getResultEngine,
  getToolIssue,
  processingTools,
  runTool
} from '../src/workspace/processing/registry';
import {nativeProcessingTools} from '../src/workspace/processing/tools';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';

const sites = createLayer(
  {
    name: 'Sites',
    features: [0, 0.000000001, 0.01].map((offset, row) => ({
      type: 'Feature',
      id: row,
      geometry: {type: 'Point', coordinates: [150 + offset, 10]},
      properties: row === 1 ? {} : {reading: row + 1}
    }))
  },
  'sites'
);

function toolById(id: string) {
  const tool = processingTools.find(item => item.id === id);
  if (!tool) throw new Error('Expected a registered tool ' + id);
  return tool;
}

function input(rows = [0, 1, 2]): ToolRun {
  return {
    layer: sites,
    rows,
    kind: sites.kind,
    layers: [sites],
    values: {},
    signal: new AbortController().signal
  };
}

test('each registered tool has an engine and exactly one corresponding alternate module', async () => {
  const gpu = Object.keys(gpuEngines);
  const cpu = Object.keys(cpuEngines);
  expect(gpu.sort()).toEqual(
    nativeProcessingTools
      .filter(tool => tool.engine === 'CPU')
      .map(tool => tool.id)
      .sort()
  );
  expect(cpu.sort()).toEqual(
    nativeProcessingTools
      .filter(tool => tool.engine === 'WebGPU')
      .map(tool => tool.id)
      .sort()
  );
  expect(new Set([...gpu, ...cpu]).size).toBe(processingTools.length);
  expect([...gpu, ...cpu].sort()).toEqual(processingTools.map(tool => tool.id).sort());
  for (const native of nativeProcessingTools) {
    const tool = toolById(native.id);
    expect(tool.engines?.[native.engine]?.run, tool.id).toBe(native.run);
    if (native.engine === 'CPU') expect(await loadNativeCpuTool(native.id), native.id).toBe(native);
    expect(tool.engine, tool.id).toBe('WebGPU');
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const implementation = tool.engines?.[engine];
      expect(implementation?.run, tool.id + ' ' + engine).toBeTypeOf('function');
      if (!implementation?.load) continue;
      const loaded = await implementation.load();
      expect(loaded.run, tool.id + ' ' + engine).toBeTypeOf('function');
      expect(implementation.contributors).toEqual(loaded.contributors);
      expect(implementation.difference).toEqual(loaded.difference);
      expect(Boolean(implementation.resident)).toBe(Boolean(loaded.resident));
    }
  }
  const extract = toolById('extract');
  await expect(extract.run({...input([2]), engine: 'CPU'})).resolves.toMatchObject({
    features: [sites.features[2]]
  });
});

test('history keeps automatic selection distinct from the engine which actually ran', () => {
  const record: RunRecord = {
    id: 'engine-mode',
    toolId: 'extract',
    source: sites.name,
    layerId: sites.id,
    inputCount: sites.count,
    outputCount: sites.count,
    values: {},
    milliseconds: 1,
    date: 5,
    requestedEngine: 'Automatic',
    engine: 'CPU'
  };
  const restored = (requestedEngine: RunRecord['requestedEngine'], engine: RunRecord['engine']) => {
    const saved = saveProcessing({pinned: [], history: [{...record, requestedEngine, engine}]}, [
      sites
    ]);
    return readProcessing(JSON.parse(JSON.stringify(saved)), [sites]).history[0];
  };
  expect(getRequestedRunEngine(restored('Automatic', 'CPU'))).toBeUndefined();
  expect(getRequestedRunEngine(restored('Automatic', 'WebGPU'))).toBeUndefined();
  expect(restored('Automatic', 'CPU').engine).toBe('CPU');
  expect(getRequestedRunEngine(restored('CPU', 'CPU'))).toBe('CPU');
  expect(getRequestedRunEngine(restored('WebGPU', 'WebGPU'))).toBe('WebGPU');
});

test('a reopened point join cannot replay with generated-field claims from JSON', () => {
  const polygon = {
    type: 'Feature' as const,
    geometry: {
      type: 'Polygon' as const,
      coordinates: [
        [
          [0, 0],
          [1, 0],
          [0, 1],
          [0, 0]
        ]
      ]
    },
    properties: {count: 1},
    lumaPointJoinFields: new Set(['count'])
  };
  const areas = createLayer({name: 'Counted areas', features: [polygon]}, 'areas');
  const record: RunRecord = {
    id: 'refresh',
    toolId: 'join-areas',
    source: sites.name,
    layerId: sites.id,
    inputCount: sites.count,
    outputCount: 1,
    values: {target: areas.id},
    milliseconds: 1,
    date: 1,
    inputVersions: captureRunInputs(toolById('join-areas'), sites, {target: areas.id}, () => areas)
  };
  const layers = [sites, areas];
  const saved = saveProcessing({pinned: [], history: [record]}, layers);
  expect(readProcessing(saved, layers).history[0].layerId).toBe(sites.id);
  const forged = {...polygon, lumaPointJoinFields: ['count']};
  const claims = createLayer({name: areas.name, features: [forged]}, areas.id);
  expect(getSourceRevision(claims)).toBe(getSourceRevision(areas));
  expect(readProcessing(saved, [sites, claims]).history[0].layerId).toBe('');
  const legacy = {...saved, history: [{...saved.history[0], bindingRevisions: undefined}]};
  expect(readProcessing(legacy, layers).history[0].layerId).toBe(sites.id);
  expect(readProcessing(legacy, [sites, claims]).history[0].layerId).toBe('');
});

test('zone packing retains an exact shared edge for perturbed centers and accepts omitted optional density', () => {
  const boundary = 0.1000003;
  const layer = createLayer(
    {
      name: 'Perturbed point grid',
      features: [1, 0].flatMap(latitude =>
        [0, boundary, 0.2].map(longitude => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [longitude, latitude]},
          properties: {value: 1}
        }))
      )
    },
    'grid'
  );
  const zones = createLayer(
    {
      name: 'Adjacent zones',
      features: [
        [boundary, 0.3],
        [-0.1, boundary]
      ].map(([west, east]) => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [west, -0.5],
              [east, -0.5],
              [east, 1.5],
              [west, 1.5],
              [west, -0.5]
            ]
          ]
        },
        properties: {}
      }))
    },
    'zones'
  );
  const raster = {layer, layers: [layer, zones], rows: [0, 1, 2, 3, 4, 5], kind: layer.kind};
  const {origin} = packRegularGrid(raster);
  const packed = packPolygonRings(
    {layer: zones, layers: [zones], rows: [0, 1], kind: zones.kind},
    origin
  );
  expect(packed.vertices[0]).toBe(packed.vertices[12]);
  expect(
    getToolIssue(toolById('raster-zones'), raster, {field: 'value', zones: zones.id, threshold: 1})
  ).toBeUndefined();
});

test('the runner dispatches explicitly, lends the shared device, and reports automatic fallback', async () => {
  const cpu = vi.fn(() => sites);
  const webgpu = vi.fn(() => sites);
  const tool: ProcessingTool = {
    ...toolById('extract'),
    engine: 'WebGPU',
    engines: {CPU: {run: cpu}, WebGPU: {run: webgpu}}
  };
  const destroy = vi.fn();
  const device = {type: 'webgpu', isLost: false, destroy} as unknown as Device;
  provideSharedDevice(device);
  try {
    const leases = await Promise.all([acquireSharedDevice(), acquireSharedDevice()]);
    expect(leases.map(lease => lease.device)).toEqual([device, device]);
    leases.forEach(lease => lease.release());
    expect(getResultEngine(await runTool(tool, input()))).toBe('WebGPU');
    expect(webgpu).toHaveBeenCalledWith(expect.objectContaining({device, engine: 'WebGPU'}));
    expect(getResultEngine(await runTool(tool, {...input(), engine: 'CPU'}))).toBe('CPU');
    expect(cpu).toHaveBeenCalledWith(expect.objectContaining({device: undefined, engine: 'CPU'}));
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    provideSharedDevice(null);
  }
  vi.stubGlobal('navigator', {});
  try {
    const fallback = await runTool(tool, input());
    expect(fallback.summary).toContainEqual({label: 'Engine', value: 'CPU'});
    expect(fallback.summary).toContainEqual({
      label: 'Engine selection',
      value: 'WebGPU unavailable. Ran on CPU.'
    });
    await expect(runTool(tool, {...input(), engine: 'WebGPU'})).rejects.toThrow(
      /WebGPU is unavailable/
    );
  } finally {
    vi.unstubAllGlobals();
  }
  expect(webgpu).toHaveBeenCalledTimes(1);
});

test('run history persists an explicit engine when the source gets a fresh session ID', () => {
  const processing = {
    pinned: [],
    history: [
      {
        id: 'run',
        toolId: 'extract',
        layerId: sites.id,
        source: sites.name,
        sourceRevision: getSourceRevision(sites),
        engine: 'WebGPU' as const,
        inputCount: 3,
        outputCount: 3,
        milliseconds: 2,
        date: 5,
        values: {}
      }
    ]
  };
  const saved = JSON.parse(JSON.stringify(saveProcessing(processing, [sites])));
  const restored = readProcessing(saved, [createLayer(sites, 'reopened')]);
  expect(restored.history[0]).toMatchObject({layerId: 'reopened', engine: 'WebGPU'});
});

test('worker messages carry selected source rows and only active secondary bindings', () => {
  const joined = {...sites.features[0], lumaPointJoinFields: new Set(['count'])};
  const bound = createLayer({...sites, features: [joined, ...sites.features.slice(1)]}, 'bound');
  const unrelated = createLayer(sites, 'unrelated');
  const request = structuredClone(
    projectWorkerInput(toolById('nearest'), {
      ...input([2]),
      layers: [sites, bound, unrelated],
      values: {target: 'bound'},
      outputLimits: {rows: 10, cells: 100, estimatedBytes: 5000}
    })
  );
  expect(request.layers).toEqual([request.layer, expect.objectContaining({id: 'bound'})]);
  expect(request.layers[0]).toBe(request.layer);
  expect(request.layer.features).toEqual([sites.features[2]]);
  expect(request.layer.columns[0].values).toEqual([sites.columns[0].values[2]]);
  expect(request.layer.labels).toEqual([sites.labels[2]]);
  expect(request.layer).not.toHaveProperty('encoding');
  expect(request.layers[1].features).toHaveLength(sites.count);
  expect(request.layers[1].features[0]).toHaveProperty('lumaPointJoinFields', new Set(['count']));
  const restored = restoreWorkerInput(request);
  expect(restored.outputLimits).toEqual({rows: 10, cells: 100, estimatedBytes: 5000});
  expect(Object.keys(restored.layer.features)).toEqual(['2']);
  expect(restored.layer.features).toHaveLength(sites.count);
  expect(restored.layer.labels[2]).toBe(sites.labels[2]);

  const inactive = projectWorkerInput(toolById('period-comparison'), {
    ...input([2]),
    layers: [sites, bound],
    values: {target: 'bound', source: 'time'}
  });
  expect(inactive.layers.map(layer => layer.id)).toEqual(['sites']);

  const lattice = createLayer(
    {
      name: 'Grid',
      features: [
        [0, 1],
        [1, 1],
        [0, 0],
        [1, 0]
      ].map(coordinates => ({
        type: 'Feature' as const,
        geometry: {type: 'Point' as const, coordinates},
        properties: {height: 3}
      }))
    },
    'lattice'
  );
  const rasterInput = {...input([1]), layer: lattice, layers: [lattice], kind: lattice.kind};
  const projected = projectWorkerInput(toolById('raster-focal'), rasterInput);
  expect(projected.layer.features).toEqual([lattice.features[1]]);
  expect(projected.pointLattice).toEqual([
    [0, 1],
    [1, 1],
    [0, 0],
    [1, 0]
  ]);
  const restoredRaster = restoreWorkerInput(structuredClone(projected));
  expect(restoredRaster.layer.features[0].properties).toEqual({});
  expect(packRegularGrid(restoredRaster)).toMatchObject({
    width: 2,
    height: 2,
    rows: Int32Array.of(-2, 1, -2, -2)
  });
  const mixed = createLayer(
    {
      ...lattice,
      features: [
        ...lattice.features,
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          },
          properties: {height: 900}
        }
      ]
    },
    'mixed'
  );
  const mixedInput = {...rasterInput, layer: mixed, layers: [mixed]};
  const mixedMessage = projectWorkerInput(toolById('raster-focal'), mixedInput);
  expect(mixedMessage.pointLattice?.[4]).toBeNull();
  expect(packRegularGrid(restoreWorkerInput(structuredClone(mixedMessage))).rows).toEqual(
    Int32Array.of(-2, 1, -2, -2)
  );

  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 2,
      height: 2,
      spacing: [1, 1],
      firstCenter: [0, 1]
    })
  };
  const fieldPrecision = {label: 'float32Fields', value: '["height"]'};
  const rowPrecision = {label: 'float32Rows', value: '{"height":[1]}'};
  const published = {
    ...lattice,
    summary: [grid, fieldPrecision, rowPrecision, {label: 'Extra report', value: 'Details'}]
  };
  const publishedInput = {...rasterInput, layer: published, layers: [published]};
  const publishedMessage = projectWorkerInput(toolById('raster-focal'), publishedInput);
  expect(publishedMessage.layer.summary).toEqual([grid, fieldPrecision, rowPrecision]);
  expect(publishedMessage.pointLattice).toBeUndefined();
  expect(publishedMessage.layer.features).toHaveLength(1);
  const restoredPublication = restoreWorkerInput(structuredClone(publishedMessage));
  expect(restoredPublication.layer.summary).toContainEqual(rowPrecision);
  expect(packRegularGrid(restoredPublication).rows).toEqual(Int32Array.of(-1, 1, -1, -1));
  const inference = projectWorkerInput(toolById('raster-focal'), {
    ...rasterInput,
    layer: {...lattice, summary: [fieldPrecision]}
  });
  expect(inference.pointLattice).toEqual(projected.pointLattice);
});

test('raster change can use the primary layer as its earlier input with ambiguous layer names', async () => {
  const layer = createLayer(
    {
      name: 'Survey',
      features: [
        [0, 1],
        [1, 1],
        [0, 0],
        [1, 0]
      ].map((coordinates, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {after: row + 10, before: row + 3}
      }))
    },
    'survey'
  );
  const duplicate = createLayer(layer, 'duplicate');
  const source = {...input([0, 1, 2, 3]), layer, layers: [layer, duplicate]};
  const model = preparePipeline(source, [
    {
      toolId: 'raster-change',
      engine: 'CPU',
      values: {before: layer.id, field: 'after', earlier: 'before', threshold: 2}
    }
  ]);
  expect(model.steps[0].values['before']).toBe('self');
  const result = await executePipeline(source, model, source.signal, () => {});
  expect(result.get('step-1')?.layer.features.map(feature => feature.properties['Change'])).toEqual(
    [7, 7, 7, 7]
  );
});

test('raster revisions include canonical grid layout and float32 bands across feature copies', () => {
  const grid = {
    width: 3,
    height: 2,
    spacing: [1, 1],
    firstCenter: [150, 10],
    float32Bands: ['height'],
    float32Cells: {reading: [1, 0]}
  };
  const layer = {...sites, summary: [{label: 'grid', value: JSON.stringify(grid)}]};
  const clone = createLayer(
    {
      ...layer,
      features: structuredClone(layer.features),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            float32Bands: ['height'],
            float32Cells: {reading: [0, 1]},
            firstCenter: [150, 10],
            height: 2,
            width: 3,
            spacing: [1, 1]
          })
        }
      ]
    },
    layer.id
  );
  const spacing = {
    ...layer,
    summary: [{label: 'grid', value: JSON.stringify({...grid, width: 2, spacing: [2, 1]})}]
  };
  const bands = {
    ...clone,
    summary: [{label: 'grid', value: JSON.stringify({...grid, float32Bands: ['reading']})}]
  };
  const precisionMask = {
    ...layer,
    summary: [{label: 'grid', value: JSON.stringify({...grid, float32Cells: {reading: [1, 2]}})}]
  };
  const record: RunRecord = {
    id: 'grid-run',
    toolId: 'raster-focal',
    source: layer.name,
    layerId: layer.id,
    inputCount: 1,
    outputCount: 1,
    rows: [0],
    values: {},
    milliseconds: 1,
    date: 1,
    inputVersions: captureRunInputs(toolById('raster-focal'), layer, {}, () => undefined)
  };
  const saved = saveProcessing({pinned: [], history: [record]}, [layer]);
  expect(getSourceRevision(clone)).toBe(getSourceRevision(layer));
  expect(getSourceRevision(spacing)).not.toBe(getSourceRevision(layer));
  expect(getSourceRevision(bands)).not.toBe(getSourceRevision(layer));
  expect(getReplaySource(record, [spacing])).toBeUndefined();
  expect(readProcessing(saved, [clone]).history[0].layerId).toBe(clone.id);
  expect(readProcessing(saved, [spacing]).history[0].layerId).toBe('');
  expect(readProcessing(saved, [bands]).history[0].layerId).toBe('');
  expect(getReplaySource(record, [precisionMask])).toBeUndefined();
  expect(readProcessing(saved, [precisionMask]).history[0].layerId).toBe('');
});

test('row precision participates in live and saved replay keys', () => {
  const withPrecision = (value: string) => ({
    ...sites,
    summary: [{label: 'float32Rows', value}]
  });
  const layer = withPrecision('{"reading":[2,0,0],"other":[1]}');
  const reordered = withPrecision('{"other":[1],"reading":[0,2]}');
  const changed = withPrecision('{"other":[1],"reading":[0]}');
  const record: RunRecord = {
    id: 'row-precision-run',
    toolId: 'extract',
    source: layer.name,
    layerId: layer.id,
    inputCount: 3,
    outputCount: 3,
    values: {},
    milliseconds: 1,
    date: 1,
    inputVersions: captureRunInputs(toolById('extract'), layer, {}, () => undefined)
  };
  const saved = saveProcessing({pinned: [], history: [record]}, [layer]);
  expect(getSourceRevision(reordered)).toBe(getSourceRevision(layer));
  expect(getSourceRevision(changed)).not.toBe(getSourceRevision(layer));
  expect(getReplaySource(record, [reordered])).toBe(reordered);
  expect(getReplaySource(record, [changed])).toBeUndefined();
  expect(readProcessing(saved, [reordered]).history[0].layerId).toBe(reordered.id);
  expect(readProcessing(saved, [changed]).history[0].layerId).toBe('');
});

test('capturing a filtered WebGPU run defers reading unselected features until project save', () => {
  const layer = createLayer({...sites, features: structuredClone(sites.features)}, sites.id);
  const feature = layer.features[2];
  const geometry = feature.geometry;
  const readGeometry = vi.fn(() => geometry);
  Object.defineProperty(feature, 'geometry', {get: readGeometry});
  const record: RunRecord = {
    id: 'filtered-run',
    toolId: 'extract',
    source: layer.name,
    layerId: layer.id,
    inputCount: 1,
    outputCount: 1,
    rows: [0],
    values: {},
    milliseconds: 1,
    date: 1,
    engine: 'WebGPU',
    inputVersions: captureRunInputs(toolById('extract'), layer, {}, () => undefined)
  };
  expect(getReplaySource(record, [layer])).toBe(layer);
  expect(readGeometry).not.toHaveBeenCalled();
  const edited = createLayer(
    {...sites, features: [sites.features[0], sites.features[1]]},
    layer.id
  );
  expect(getReplaySource(record, [edited])).toBeUndefined();
  expect(
    saveProcessing({pinned: [], history: [record]}, [layer]).history[0].sourceRevision
  ).toMatch(/^[0-9a-f]{16}$/);
  expect(readGeometry).toHaveBeenCalledTimes(1);
});

test('id-bound pipelines distinguish self, external targets and primary sources with the same name', async () => {
  const duplicate = createLayer(sites, 'duplicate');
  const source = {...input([0, 2]), layers: [sites, duplicate]};
  const model = preparePipeline(source, [{toolId: 'nearest', values: {target: sites.id}}]);
  expect(model.steps[0].values['target']).toBe('self');
  const result = await executePipeline(source, model, source.signal, () => {});
  expect(result.get('step-1')?.layer.features).toHaveLength(2);
  const external = preparePipeline(source, [
    {toolId: 'nearest', engine: 'CPU', values: {target: duplicate.id}}
  ]);
  expect(external.steps[0].values['target']).toMatch(/^session-layer:/);
  const externalResult = await executePipeline(source, external, source.signal, () => {});
  expect(
    externalResult.get('step-1')?.layer.features.map(feature => feature.properties['nearestIndex'])
  ).toEqual([0, 2]);
  expect(
    workflowHistory(external, externalResult, source.layers, source, [])[0].values['target']
  ).toBe(duplicate.id);
  await expect(
    executePipeline(source, JSON.parse(JSON.stringify(external)), source.signal, () => {})
  ).rejects.toThrow(/unique replacement for Sites/);
  const merge = preparePipeline(source, [
    {toolId: 'merge-layers', engine: 'CPU', values: {target: duplicate.id}}
  ]);
  expect(
    (await executePipeline(source, merge, source.signal, () => {})).get('step-1')?.layer.count
  ).toBe(5);
  const primary = preparePipeline(source, [
    {toolId: 'extract', engine: 'CPU', source: duplicate.id}
  ]);
  const primaryResult = await executePipeline(source, primary, source.signal, () => {});
  expect(primaryResult.get('step-1')?.layer.count).toBe(3);
  expect(workflowHistory(primary, primaryResult, source.layers, source, [])[0].layerId).toBe(
    duplicate.id
  );
});

test('explicit unsupported WebGPU explains the engine limits and automatic selection still runs CPU', async () => {
  const tool = toolById('dbscan');
  const run = {...input(), values: {radius: 0.01, minimum: 1}};
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /4,000 locations.*17 m.*Choose the CPU engine/
  );
  await expect(tool.run({...run, engine: 'WebGPU'})).rejects.toThrow(/Choose the CPU engine/);
  expect(getResultEngine(await runTool(tool, run))).toBe('CPU');
});

test('a deferred engine still checks admission before automatic fallback or an explicit run', async () => {
  const tool = toolById('buffer');
  const layer = createLayer(
    {
      name: 'Multipart sites',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [1, 0]
            ]
          },
          properties: {}
        }
      ]
    },
    'multipart'
  );
  const source = {...input([0]), layer, layers: [layer], values: {meters: 20}};
  expect(tool.engines?.WebGPU?.supports?.(source)).toBe(false);
  await expect(runTool(tool, {...source, engine: 'WebGPU'})).rejects.toThrow(
    /individual points.*Choose CPU/
  );
  expect(getResultEngine(await runTool(tool, source))).toBe('CPU');
});

test('lightweight geometry engines refuse unsupported selections before loading', () => {
  const ring = Array.from({length: 600}, (_, vertex) => {
    const angle = (2 * Math.PI * vertex) / 600;
    return [0.01 * Math.cos(angle), 0.01 * Math.sin(angle)];
  });
  ring.push(ring[0]);
  const polygon = createLayer(
    {
      name: 'Detailed surface',
      features: [
        {type: 'Feature', geometry: {type: 'Polygon', coordinates: [ring]}, properties: {}}
      ]
    },
    'detailed-surface'
  );
  const buffer = toolById('buffer').engines?.WebGPU;
  const bufferInput: ToolRun = {
    ...input([0]),
    layer: polygon,
    layers: [polygon],
    values: {meters: 20}
  };
  expect(buffer?.supports?.(bufferInput)).toBe(false);
  const explicitBuffer: ToolRun = {...bufferInput, engine: 'WebGPU'};
  expect(() => buffer?.supports?.(explicitBuffer)).toThrow(/64 MiB.*choose CPU/);

  const line = createLayer(
    {
      name: 'Closed line',
      features: [
        {type: 'Feature', geometry: {type: 'LineString', coordinates: ring}, properties: {}}
      ]
    },
    'closed-line'
  );
  const simplify = toolById('simplify').engines?.WebGPU;
  const simplifyInput: ToolRun = {...input([0]), layer: line, layers: [line]};
  expect(simplify?.supports?.(simplifyInput)).toBe(false);
  const explicitSimplify: ToolRun = {...simplifyInput, engine: 'WebGPU'};
  expect(() => simplify?.supports?.(explicitSimplify)).toThrow(/closed or multipart lines/);
});

test('retained findings survive eviction in memory and are discarded from saved history', () => {
  const record: RunRecord = {
    id: 'finding',
    toolId: 'global-spatial',
    source: sites.name,
    layerId: sites.id,
    inputCount: 3,
    outputCount: 180001,
    values: {},
    milliseconds: 1,
    date: 1,
    dataset: {
      ...sites,
      summary: [{label: 'Moran statistic', value: 0.25}],
      table: Array.from({length: 20}, () => ({length: 'x'.repeat(200)}))
    }
  };
  const [evicted] = recordRuns([], [record]);
  expect(evicted.dataset).toBeUndefined();
  expect(evicted.retainedFindings?.summary).toEqual([{label: 'Moran statistic', value: 0.25}]);
  expect(evicted.retainedFindings?.tests).toHaveLength(16);
  expect(evicted.retainedFindings?.tests?.[0]['length']).toHaveLength(120);
  const saved = saveProcessing({history: [evicted], pinned: []}, [sites]);
  expect(saved.history[0]).not.toHaveProperty('retainedFindings');
  const injected = {
    ...saved,
    history: [{...saved.history[0], retainedFindings: evicted.retainedFindings}]
  };
  expect(readProcessing(injected, [sites]).history[0]).not.toHaveProperty('retainedFindings');
});

test('planar point packing includes poles and line callbacks reset at each path with shared collision checks', () => {
  const poles = createLayer(
    {
      ...sites,
      features: [
        {type: 'Feature', geometry: {type: 'Point', coordinates: [0, 90]}, properties: {}},
        {type: 'Feature', geometry: {type: 'Point', coordinates: [0, -90]}, properties: {}}
      ]
    },
    'poles'
  );
  const source = {...input([0, 1]), layer: poles};
  const originals = new Map<string, readonly number[]>();
  expect(() => packPointPositions(source)).toThrow(/Web Mercator/);
  expect(packPointPositions(source, [0, 0], originals, {planar: true}).positions).toEqual(
    Float32Array.of(0, 90, 0, -90)
  );
  const lineLayer = createLayer(
    {
      ...sites,
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'MultiLineString',
            coordinates: [
              [
                [0, 90],
                [1, 90]
              ],
              [
                [0, -90],
                [1, -90]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'lines'
  );
  const visit = vi.fn();
  packLineVertices({...source, layer: lineLayer, rows: [0]}, [0, 0], originals, visit);
  expect(visit.mock.calls).toEqual([
    [0, [0, 90], [0, 90], undefined],
    [0, [1, 90], [1, 90], [0, 90]],
    [0, [0, -90], [0, -90], undefined],
    [0, [1, -90], [1, -90], [0, -90]]
  ]);
  const collision = createLayer(
    {
      ...lineLayer,
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [1 + 1e-9, 90],
              [2, 90]
            ]
          },
          properties: {}
        }
      ]
    },
    'collision'
  );
  expect(() =>
    packLineVertices({...source, layer: collision, rows: [0]}, [0, 0], originals)
  ).toThrow(/coincide/);
});

test('GPU packing preserves local precision, row masks, multipart offsets and float32 comparisons', async () => {
  const packed = packPointPositions(input([1, 0]));
  expect(packed.origin).toEqual([150.000000001, 10]);
  expect([...packed.rows]).toEqual([1, 0]);
  expect(packed.positions[2]).toBeLessThan(0);
  expect(() => packPointPositions(input([0, 1]), [0, 0])).toThrow(/coincide/);
  expect(packNumericColumn(input(), 'reading')).toEqual({
    values: Float32Array.of(1, 0, 3),
    missing: Uint32Array.of(0, 1, 0)
  });
  const overflow = createLayer(
    {
      ...sites,
      features: [{...sites.features[0], properties: {reading: Number.MAX_VALUE}}]
    },
    'overflow'
  );
  expect(() => packNumericColumn({...input([0]), layer: overflow}, 'reading')).toThrow(
    /float32 range/
  );

  const ring = [
    [150, 10],
    [151, 10],
    [150, 11],
    [150, 10]
  ];
  const polygon = createLayer(
    {
      name: 'Regions',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'MultiPolygon', coordinates: [[[...ring]], [[...ring]]]},
          properties: {}
        }
      ]
    },
    'regions'
  );
  expect(packPolygonRings({...input([0]), layer: polygon})).toMatchObject({
    origin: [150, 10],
    ringOffsets: Uint32Array.of(0, 4, 8),
    polygonOffsets: Uint32Array.of(0, 1, 2),
    featureOffsets: Uint32Array.of(0, 2)
  });
  const line = createLayer(
    {
      name: 'Lines',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'MultiLineString', coordinates: [ring.slice(0, 2), ring.slice(1)]},
          properties: {}
        }
      ]
    },
    'lines'
  );
  expect(packLineVertices({...input([0]), layer: line})).toMatchObject({
    origin: [150, 10],
    lineOffsets: Uint32Array.of(0, 2, 5),
    featureOffsets: Uint32Array.of(0, 2)
  });
  const signal = new AbortController().signal;
  expect(isAtMostFloat32(Math.fround(0.1), 0.1)).toBe(true);
  expect(isAtMostFloat32(Math.fround(0.100001), 0.1)).toBe(false);
  expect(() => checkStatusWord(Uint32Array.of(3), 'Join')).toThrow(/Join.*status 3/);
  const words = {readAsync: async () => new Uint8Array(Uint32Array.of(7).buffer)};
  await expect(readUint32Buffer(words, signal, 1)).resolves.toEqual(Uint32Array.of(7));
  const values = {readAsync: async () => new Uint8Array(Float32Array.of(1.5).buffer)};
  await expect(readFloat32Buffer(values, signal, 1)).resolves.toEqual(Float32Array.of(1.5));
  await expect(readFloat32Buffer(values, AbortSignal.abort())).rejects.toMatchObject({
    name: 'AbortError'
  });
});
