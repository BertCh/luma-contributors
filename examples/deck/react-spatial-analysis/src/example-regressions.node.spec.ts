// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {strict as assert} from 'node:assert';
import {readFileSync} from 'node:fs';
import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {test, vi} from 'vitest';
import {
  createMapLayer,
  filterMapRows,
  loadMapProject,
  saveMapProject
} from '@luma-contributors/react/workspace';
import {
  getInlinePrecisionSummary,
  getStatisticOutputIssue,
  runInlineAnalysis
} from './inline-analysis';
import {Buffer as AnalysisBuffer} from '@luma.gl/core';
import {readSurfaceProfile} from './surface-profile';
import {formatChicagoBoundary} from './explorer-boundaries';
import {parsePipelinePlan} from '@luma-contributors/react/planner';
import {PointSurface} from './point-surface';
import {publishInlineStatistics} from './spatial-tools';
import {getCatalogSceneStartup} from './catalog-startup';
import {appendPipelineStage, type PlanState} from './plan-append';
import type {GpuSceneContext, GpuSceneLoader} from '../../../../website/src/gpu/types';
import type {MapFeature} from '@luma-contributors/react/map';
import {
  type CountedPolygonLayer,
  getMoranQuadrant,
  MORAN_QUADRANT_LABELS,
  readLayerSeries
} from '../../../../website/src/gpu/runs/chart-series.ts';
import type {RunRead} from '../../../../website/src/gpu/runs/run-readbacks.ts';
import {
  describeGrid,
  hasDistinctCenters,
  inspectSamples,
  packSamples,
  preparePointRows
} from './point-samples.ts';

test('the example HTML declares its license and copyright', () => {
  const html = readFileSync(new URL('../index.html', import.meta.url), 'utf8');
  assert.match(html, /<!-- SPDX-License-Identifier: MIT -->/);
  assert.match(html, /<!-- SPDX-FileCopyrightText: Copyright \(c\) vis\.gl contributors -->/);
});

test('packed earthquake calendar days match UTC across the shifted archive midnight', () => {
  const packed = JSON.parse(
    readFileSync(
      new URL('../../../../website/src/gpu/data/japan-earthquakes.json', import.meta.url),
      'utf8'
    )
  );
  const archive = new URL(
    '../../spatial-analysis-showcase/public/data/poopdeck-earthquakes/',
    import.meta.url
  );
  const {
    properties: {timeOriginMs}
  } = JSON.parse(readFileSync(new URL('manifest.json', archive), 'utf8'));
  const time = readFileSync(new URL('time.bin', archive));
  const positions = readFileSync(new URL('position.bin', archive));
  const magnitude = readFileSync(new URL('magnitude.bin', archive));
  const eventType = readFileSync(new URL('type.bin', archive));
  const observations = Buffer.from(packed.data, 'base64');
  const {utcDays} = JSON.parse(
    readFileSync(new URL('./japan-earthquakes-utc-days.json', import.meta.url), 'utf8')
  );
  assert.deepEqual(Object.keys(packed).sort(), ['bounds', 'data']);
  const days = Buffer.from(utcDays, 'base64');
  const [west, south, east, north] = packed.bounds;
  let count = 0;
  let differentDays = 0;
  for (let row = 0; row < eventType.length; row++) {
    const longitude = positions.readFloatLE(row * 8);
    const latitude = positions.readFloatLE(row * 8 + 4);
    if (
      eventType[row] !== 0 ||
      magnitude.readFloatLE(row * 4) < 4 ||
      longitude < west ||
      longitude > east ||
      latitude < south ||
      latitude > north
    )
      continue;
    const seconds = time.readUInt32LE(row * 4);
    const elapsedDay = observations.readUInt16LE(count * 8 + 6);
    const actual = new Date(timeOriginMs + seconds * 1000).toISOString().slice(0, 10);
    const decoded = new Date(days.readUInt16LE(count * 2) * 86_400_000).toISOString().slice(0, 10);
    assert.equal(decoded, actual);
    assert.equal(elapsedDay, Math.floor(seconds / 86400));
    if (decoded !== new Date(Date.UTC(2020, 0, 1 + elapsedDay)).toISOString().slice(0, 10)) {
      differentDays++;
    }
    count++;
  }
  assert.equal(count, 3930);
  assert.equal(differentDays, 74);
  assert.equal(count, days.length / 2);
});

test('catalog and discovery append proposals preserve the last accepted pipeline on rejection', () => {
  const operator = {
    package: '@luma-contributors/analysis/gpu-spatial-analysis',
    exportName: 'GPUKernelDensity'
  } as const;
  const initial: PlanState = {plan: {version: 1, stages: []}};
  const draft = {operator, overload: 0, values: {}, bindings: {}, missing: ['positions']};
  const fromCatalog = appendPipelineStage(initial, {operator, draft}, parsePipelinePlan);
  assert.equal(fromCatalog.error, undefined);
  assert.deepEqual(fromCatalog.plan.stages[0].draft, draft);
  assert.notStrictEqual(fromCatalog.plan.stages[0].draft, draft);

  const fromDiscovery = appendPipelineStage(fromCatalog, {operator}, parsePipelinePlan);
  assert.equal(fromDiscovery.error, undefined);
  assert.equal(fromDiscovery.plan.stages.length, 2);
  assert.equal(fromDiscovery.plan.stages[1].draft, undefined);

  const invalid = appendPipelineStage(
    fromDiscovery,
    {operator, draft: {...draft, overload: -1}},
    parsePipelinePlan
  );
  assert.strictEqual(invalid.plan, fromDiscovery.plan);
  assert.match(invalid.error ?? '', /Stage 3 has an invalid draft/);
  const full: PlanState = {
    plan: {version: 1, stages: Array.from({length: 128}, () => ({operator}))}
  };
  const tooLong = appendPipelineStage(full, {operator}, parsePipelinePlan);
  assert.strictEqual(tooLong.plan, full.plan);
  assert.match(tooLong.error ?? '', /128 stages/);
});

test('a recalled catalog scene starts with saved controls in manual mode and keeps later edits', async () => {
  const parameters = [
    {id: 'iterations', label: 'Iterations', min: 0, max: 12, step: 1, default: 6}
  ];
  const started = vi.fn((_context: GpuSceneContext) => ({render() {}, destroy() {}}));
  const loader: GpuSceneLoader = async () => ({default: started, parameters});
  assert.strictEqual(getCatalogSceneStartup(loader, parameters).scene, loader);
  const startup = getCatalogSceneStartup(loader, parameters, {iterations: 0});
  assert.equal(startup.parameters[0].default, 0);
  assert.equal(parameters[0].default, 6);
  assert.equal(startup.recallsValues, true);

  const loaded = await startup.scene();
  const context: GpuSceneContext = {
    device: {} as GpuSceneContext['device'],
    canvas: {} as HTMLCanvasElement,
    width: 800,
    height: 450,
    seed: 501,
    theme: 'light',
    reducedMotion: true,
    parameters: {iterations: startup.parameters[0].default}
  };
  await loaded.default(context);
  await loaded.default({...context, parameters: {iterations: 3}});
  assert.deepEqual(
    started.mock.calls.map(([input]) => [input.parameters.iterations, input.controlsEdited]),
    [
      [0, true],
      [3, true]
    ]
  );
});

test('isochrone charts read the published prefix and reject incomplete results', async () => {
  const count = {buffer: {}};
  const overflow = {buffer: {}};
  const converged = {buffer: {}};
  const values = {buffer: {}, id: 'triangle-bands', format: 'uint32', length: 5};
  const layer = {
    layer: 'polygons',
    owners: {buffer: {}},
    values,
    triangleCount: 5,
    valueStatus: {count, overflow, converged}
  } as unknown as CountedPolygonLayer;
  const status = new Map<object, number>([
    [count.buffer, 5],
    [overflow.buffer, 0],
    [converged.buffer, 1]
  ]);
  const bandReads: number[] = [];
  const read: RunRead = async ({buffer}, offset, size) => {
    assert.equal(offset, 0);
    if (buffer === values.buffer) {
      bandReads.push(size!);
      return new Uint8Array(Uint32Array.of(1, 2, 3, 4, 4).buffer, 0, size);
    }
    assert.equal(size, 4);
    return new Uint8Array(Uint32Array.of(status.get(buffer)!).buffer);
  };
  assert.equal((await readLayerSeries([layer], read))[0].validCount, 5);
  status.set(count.buffer, 2);
  const [short] = await readLayerSeries([layer], read);
  assert.deepEqual([...short.values], [1, 2]);
  assert.equal(short.validCount, 2);
  assert.equal(short.totalCount, 2);
  status.set(count.buffer, 0);
  const [empty] = await readLayerSeries([layer], read);
  assert.equal(empty.values.length, 0);
  assert.equal(empty.validCount, 0);
  status.set(overflow.buffer, 1);
  await assert.rejects(readLayerSeries([layer], read), /exceeded output capacity/);
  status.set(overflow.buffer, 0);
  status.set(count.buffer, 6);
  await assert.rejects(readLayerSeries([layer], read), /exceeded output capacity/);
  status.set(converged.buffer, 0);
  await assert.rejects(readLayerSeries([layer], read), /did not converge/);
  assert.deepEqual(bandReads, [20, 8]);
});

test('Local Moran category zero separates tested rows from stations without inference', () => {
  assert.equal(MORAN_QUADRANT_LABELS[getMoranQuadrant(0, NaN)], 'Untested');
  assert.equal(MORAN_QUADRANT_LABELS[getMoranQuadrant(0, 0)], 'Not significant');
  assert.equal(MORAN_QUADRANT_LABELS[getMoranQuadrant(1, 4)], 'High–high');
});

function point(longitude: number, latitude: number): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {}
  };
}

test('point interpolation checks the source extent and reports float32 rounding and overflow separately', () => {
  const latitude = 85.0511287798066;
  const selected = [0, 1, 2, 3];
  const observations = [16_777_216, 16_777_217, 1e39, NaN];
  const features = [point(0, 0), point(1, latitude), point(2, 2), point(3, 3)];
  const rows = preparePointRows(features, selected);
  const summary = inspectSamples(rows, observations);
  assert.equal(summary.issue, '');
  assert.equal(summary.count, 2);
  assert.equal(summary.rounded, 1);
  assert.equal(summary.overflow, 1);
  assert.equal(summary.missing, 1);
  const samples = packSamples(rows, observations, summary.count);
  assert.deepEqual([...samples.values], [16_777_216, 16_777_216]);
  assert.equal(samples.positions[3], Math.fround(latitude));
  features[1] = point(1, latitude + 0.0000001);
  assert.match(
    inspectSamples(preparePointRows(features, selected), observations).issue,
    /Web Mercator/
  );
});

test('the point panel inspects only its selected sparse field and skips missing geometries', () => {
  let geometryReads = 0;
  const length = 25_002;
  const features = Array.from(
    {length},
    (_, row): MapFeature => ({
      type: 'Feature',
      get geometry(): MapFeature['geometry'] {
        geometryReads++;
        return {type: 'MultiPoint', coordinates: [[row % 2, row % 2]]};
      },
      properties: {}
    })
  );
  const rows = Array.from(features.keys());
  const valueReads = new Map<string, number>();
  const columns = ['Rain', 'Humidity', 'Pressure', 'Temperature'].map(key => {
    const values = Array<number>(length).fill(NaN);
    if (key === 'Temperature') {
      values[length - 2] = 1;
      values[length - 1] = 2;
    }
    return {
      key,
      values: new Proxy(values, {
        get(target, property, receiver) {
          if (typeof property === 'string' && /^\d+$/.test(property)) {
            valueReads.set(key, (valueReads.get(key) ?? 0) + 1);
          }
          return Reflect.get(target, property, receiver);
        }
      })
    };
  });
  vi.stubGlobal('navigator', {gpu: {}});
  try {
    const render = (field: string) =>
      renderToStaticMarkup(
        createElement(PointSurface, {
          layer: {
            features,
            columns,
            style: {field},
            name: 'Sparse gauge fixture',
            source: undefined
          },
          rows,
          add: () => {}
        })
      );
    assert.match(render('Rain'), /<option value="Rain" selected="">Rain<\/option>/);
    assert.deepEqual([...valueReads], [['Rain', length]]);
    assert.equal(geometryReads, 0);
    valueReads.clear();
    assert.match(
      render('Temperature'),
      /<option value="Temperature" selected="">Temperature<\/option>/
    );
    assert.deepEqual([...valueReads], [['Temperature', length]]);
    assert.equal(geometryReads, 2);
  } finally {
    vi.unstubAllGlobals();
  }
});

test('point interpolation rejects geographic cell centers that collapse at GPU precision', () => {
  const tiny = describeGrid([100, 32, 100 + 2 ** -17, 32 + 2 ** -18], 2, 48);
  assert.equal(hasDistinctCenters(tiny), false);
  const wider = describeGrid([100, 32, 100.1, 32.1], 2, 48);
  assert.equal(hasDistinctCenters(wider), true);
});

test('published inline statistics preserve whole-field and mixed-cell precision after restoration', () => {
  const inferred = Math.fround(0.1);
  const original = (0.1 + inferred) / 2;
  // Source order differs from the lattice. Center cell 4 is input row 1 and output row 0.
  const features = [point(0.5, 2.5), point(1.5, 1.5), point(2.5, 0.5)].map((feature, row) => ({
    ...feature,
    properties: {
      inherited: inferred,
      Filled: row === 1 ? inferred : original
    }
  }));
  const grid = {
    label: 'grid',
    value: JSON.stringify({
      width: 3,
      height: 3,
      spacing: [1, 1],
      firstCenter: [0.5, 2.5],
      float32Cells: {Filled: [4]}
    })
  };
  const source = createMapLayer(
    {name: 'Source', features, summary: [...getInlinePrecisionSummary(['inherited']), grid]},
    'source'
  );
  const metric = 'Local Moran’s I';
  const probability = Math.fround(0.05);
  const published = createMapLayer(
    publishInlineStatistics(
      source,
      [features[1], features[0]].map(feature => ({
        ...feature,
        properties: {...feature.properties, [metric]: inferred, 'BH adjusted p': probability}
      })),
      metric,
      'Filled',
      'queen'
    ),
    'published'
  );
  const filters = {
    range: null,
    time: null,
    timeField: '',
    spatial: null,
    category: null,
    query: '',
    attributes: {
      match: 'all' as const,
      rules: [
        {field: 'inherited', operator: 'atMost' as const, value: 0.1},
        {field: 'BH adjusted p', operator: 'atMost' as const, value: 0.05},
        {field: metric, operator: 'atMost' as const, value: 0.1}
      ]
    }
  };
  const mixedFilters = {
    ...filters,
    attributes: {
      ...filters.attributes,
      rules: [
        ...filters.attributes.rules,
        {field: 'Filled', operator: 'atMost' as const, value: 0.1}
      ]
    }
  };
  assert.ok(original > 0.1 && original < inferred);
  assert.deepEqual(
    published.summary?.find(entry => entry.label === 'grid'),
    grid
  );
  assert.deepEqual(filterMapRows(published, filters), [0, 1]);
  assert.deepEqual(filterMapRows(published, mixedFilters), [0]);
  const document = saveMapProject(
    {layers: [published], active: published.id, selected: null, filters: mixedFilters},
    {
      camera: {longitude: 1, latitude: 1, zoom: 5},
      basemap: 'None',
      showLabels: false,
      showGrid: false,
      comparison: '',
      split: 0.5
    }
  );
  const restored = loadMapProject(document);
  assert.deepEqual(filterMapRows(restored.layers[0], filters), [0, 1]);
  assert.deepEqual(filterMapRows(restored.layers[0], restored.filters), [0]);
  assert.match(
    getStatisticOutputIssue(published, 'Gi* z-score') ?? '',
    /already has the “BH adjusted p”/
  );
});

test('Chicago legend and histogram labels retain the represented endpoints and units', () => {
  assert.equal(formatChicagoBoundary('medianHouseholdIncome', 13585), '$13585');
  const breakValue = 11.32857;
  const displayed = formatChicagoBoundary('diabetes', breakValue);
  assert.equal(Number(displayed.slice(0, -1)), breakValue);
  assert.ok(11.30000019 < Number(displayed.slice(0, -1)));
});

test('isoband count and overflow are sufficient without a convergence word', async () => {
  const count = {buffer: {}};
  const overflow = {buffer: {}};
  const bands = {buffer: {}, id: 'triangle-bands', format: 'uint32', length: 16};
  const layer = {
    layer: 'polygons',
    owners: {buffer: {}},
    values: bands,
    valueStatus: {count, overflow}
  } as unknown as CountedPolygonLayer;
  let emitted = 3;
  let incomplete = false;
  const read = vi.fn<RunRead>(async ({buffer}, _offset, size) => {
    if (buffer === count.buffer) return new Uint8Array(Uint32Array.of(emitted).buffer);
    if (buffer === overflow.buffer)
      return new Uint8Array(Uint32Array.of(Number(incomplete)).buffer);
    assert.equal(buffer, bands.buffer);
    assert.equal(size, 12);
    return new Uint8Array(Uint32Array.of(1, 2, 3).buffer);
  });
  const [short] = await readLayerSeries([layer], read);
  assert.deepEqual([...short.values], [1, 2, 3]);
  assert.equal(short.validCount, 3);
  emitted = 0;
  assert.equal((await readLayerSeries([layer], read))[0].values.length, 0);
  assert.equal(read.mock.calls.length, 5);
  incomplete = true;
  await assert.rejects(readLayerSeries([layer], read), /exceeded output capacity/);
  assert.equal(read.mock.calls.length, 7);
});

test.each([
  'initialization',
  'readback'
])('device withdrawal ends the UI wait during %s and cleans up late work', async phase => {
  const withdrawal = new AbortController();
  const request = new AbortController();
  const cleaned = vi.fn();
  const release = vi.fn();
  const publish = vi.fn();
  let finish!: () => void;
  const pending = new Promise<void>(resolve => {
    finish = resolve;
  });
  const ready = vi.fn();
  const running = runInlineAnalysis(
    request.signal,
    async () => ({device: {} as GpuSceneContext['device'], signal: withdrawal.signal, release}),
    async (_device, _signal, own) => {
      if (phase === 'readback') own({destroy: cleaned});
      ready();
      await pending;
      if (phase === 'initialization') own({destroy: cleaned});
      return 1;
    },
    publish
  );
  await vi.waitFor(() => assert.equal(ready.mock.calls.length, 1));
  withdrawal.abort(new Error('Device withdrawn'));
  await assert.rejects(running, /Device withdrawn/);
  assert.equal(publish.mock.calls.length, 0);
  assert.equal(release.mock.calls.length, 0);
  finish();
  await vi.waitFor(() => assert.equal(release.mock.calls.length, 1));
  assert.equal(cleaned.mock.calls.length, 1);
  assert.equal(publish.mock.calls.length, 0);
});

test('inline resource cleanup attempts every release and preserves the operation error', async () => {
  const requested = new AbortController();
  const release = vi.fn();
  const cleaned = vi.fn();
  await assert.rejects(
    runInlineAnalysis(
      requested.signal,
      async () => ({device: {} as GpuSceneContext['device'], release}),
      async (_device, _signal, own) => {
        own({destroy: cleaned});
        own({
          destroy: () => {
            throw new Error('Destructor failed');
          }
        });
        throw new Error('Readback failed');
      },
      () => assert.fail('A failed job must not publish.')
    ),
    /Readback failed/
  );
  assert.equal(cleaned.mock.calls.length, 1);
  assert.equal(release.mock.calls.length, 1);
});

test.each([
  'canopy',
  'variance'
] as const)('surface profile discards a stale %s source after mapping', async field => {
  let current = true;
  const destroy = vi.fn();
  let finish!: (bytes: Uint8Array) => void;
  const staging = {
    destroy,
    readAsync: () =>
      new Promise<Uint8Array>(resolve => {
        finish = resolve;
      })
  };
  const device = {
    createBuffer: () => staging,
    createCommandEncoder: () => ({copyBufferToBuffer() {}, finish() {}}),
    submit() {}
  };
  const buffer = {
    device,
    usage: AnalysisBuffer.COPY_SRC,
    byteLength: 8
  } as unknown as AnalysisBuffer;
  const result = {
    source: {canopy: buffer, variance: buffer, isCurrent: () => current},
    terrain: {
      elevation: buffer,
      slope: buffer,
      aspect: buffer,
      hillshade: buffer,
      isCurrent: () => true,
      noDataValue: -9999
    }
  };
  const reading = readSurfaceProfile(result, field, {
    width: 2,
    height: 1,
    cellSize: 1,
    start: {column: 0, row: 0},
    end: {column: 1, row: 0}
  });
  current = false;
  finish(new Uint8Array(new Float32Array([1, 2]).buffer));
  await assert.rejects(reading, /result is stale/);
  assert.equal(destroy.mock.calls.length, 1);
});
