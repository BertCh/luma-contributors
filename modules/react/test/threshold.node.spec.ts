// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getRelationshipSeries} from '../src/inspection';
import {
  getDistributionSelection,
  isInDistributionSelection,
  isSameDistributionSelection
} from '../src/charts/distribution';
import {getPlaybackWindow} from '../src/temporal';
import {
  createWorkspaceState,
  indexWorkspaceTimeRows,
  reduceWorkspace
} from '../src/workspace/controller';
import {mapRangeBounds, packMapRangeValues} from '../src/workspace/gpu-filter-values';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {createFilter, querySchema} from '../src/workspace/processing/query-schema';
import {runQuery} from '../src/workspace/processing/query-engine';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {residentInterpolationPipeline} from '../src/workspace/resident-interpolation';
import {createLayer, filterRows, loadLayers, saveLayers} from '../src/workspace/session';
import {
  compareWithThreshold,
  isWithinThresholdRange,
  roundFloat32Threshold,
  type ThresholdOperator
} from '../src/workspace/threshold';

const comparisons = {
  '<': (value, threshold) => value < threshold,
  '<=': (value, threshold) => value <= threshold,
  '=': (value, threshold) => value === threshold,
  '<>': (value, threshold) => value !== threshold,
  '>=': (value, threshold) => value >= threshold,
  '>': (value, threshold) => value > threshold
} satisfies Record<ThresholdOperator, (value: number, threshold: number) => boolean>;
const operators = Object.keys(comparisons) as ThresholdOperator[];

function float32Neighbors(threshold: number) {
  if (Math.fround(threshold) === 0) return [-2, -1, 0, 1, 2].map(offset => offset * 2 ** -149);
  const bits = new DataView(new ArrayBuffer(4));
  bits.setFloat32(0, threshold);
  const word = bits.getUint32(0);
  return [-2, -1, 0, 1, 2]
    .map(offset => {
      bits.setUint32(0, word + offset);
      return bits.getFloat32(0);
    })
    .filter(Number.isFinite);
}

test('agrees with float32 comparisons at decimal cutoffs and neighboring float32 values', () => {
  let mismatches = 0;
  for (let numerator = -997; numerator <= 997; numerator++) {
    const threshold = numerator / 1000;
    const rounded = Math.fround(threshold);
    for (const value of float32Neighbors(threshold)) {
      for (const operator of operators) {
        if (
          compareWithThreshold(value, operator, threshold) !== comparisons[operator](value, rounded)
        )
          mismatches++;
      }
      if (isWithinThresholdRange(value, threshold, threshold) !== (value === rounded)) mismatches++;
    }
  }
  expect(mismatches).toBe(0);
  expect(roundFloat32Threshold(1e40)).toBe(Number.MAX_VALUE);
  expect(roundFloat32Threshold(-1e40)).toBe(-Number.MAX_VALUE);
  expect(compareWithThreshold(3e39, '<=', 1e40)).toBe(true);
  expect(compareWithThreshold(3e39, '<=', 1e38)).toBe(false);
});

test('preserves ordinary double comparisons, including doubles between the rounded value and the cutoff', () => {
  let state = 412;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  let mismatches = 0;
  for (let index = 0; index < 5000; index++) {
    const threshold = random() - random();
    const neighbor = Math.fround(threshold);
    for (const value of [
      random() - random(),
      threshold,
      threshold + (neighbor - threshold) * random()
    ]) {
      if (neighbor !== threshold && value === neighbor) continue;
      for (const operator of operators) {
        if (
          compareWithThreshold(value, operator, threshold) !==
          comparisons[operator](value, threshold)
        )
          mismatches++;
      }
    }
  }
  expect(mismatches).toBe(0);
});

test('GPU rectangles include or exclude the exact float32 neighbor without swallowing intervening doubles', () => {
  const values = [NaN, -Infinity, Infinity, -1, -0, 0, 1];
  const thresholds = [-0.7, -0.1, -1e-50, 0, 1e-50, 0.1, 0.7, 1 + Number.EPSILON];
  for (const threshold of thresholds) {
    const rounded = Math.fround(threshold);
    values.push(threshold, ...float32Neighbors(threshold), (rounded + threshold) / 2);
  }
  const {upper, lower} = packMapRangeValues(values);
  for (const minimum of thresholds) {
    for (const maximum of thresholds) {
      if (minimum > maximum) continue;
      for (const excludeMinimum of [false, true]) {
        for (const excludeMaximum of [false, true]) {
          const rectangles = mapRangeBounds({minimum, maximum, excludeMinimum, excludeMaximum});
          const selected = values.filter((_, index) =>
            rectangles.some(
              ([left, bottom, right, top]) =>
                upper[index] >= left &&
                upper[index] <= right &&
                lower[index] >= bottom &&
                lower[index] <= top
            )
          );
          expect(selected).toEqual(
            values.filter(
              value =>
                Number.isFinite(value) &&
                compareWithThreshold(value, excludeMinimum ? '>' : '>=', minimum) &&
                compareWithThreshold(value, excludeMaximum ? '<' : '<=', maximum)
            )
          );
        }
      }
    }
  }
});

function createObservations(field: string, values: readonly number[]) {
  return createLayer(
    {
      name: 'Observations',
      features: values.map((value, row) => ({
        type: 'Feature',
        id: row,
        geometry: {type: 'Point', coordinates: [row, 0]},
        properties: {[field]: value}
      }))
    },
    'observations'
  );
}

test('keeps a float32 p-value from an unmarked field in generated SQL', () => {
  const threshold = 0.05;
  const boundary = Math.fround(threshold);
  const layer = createObservations('Selected p', [
    0.06,
    boundary,
    threshold,
    (threshold + boundary) / 2
  ]);
  const [{key, name, type}] = querySchema(layer);
  for (const [operator, matches] of [
    ['<=', [2, 1]],
    ['=', [2, 1]],
    ['>', [3, 0]],
    ['<>', [3, 0]]
  ] as const) {
    const condition = createFilter(name, type, operator, '0.05', {layer, key});
    const result = runQuery({
      layer,
      rows: [3, 2, 1, 0],
      query: 'SELECT * FROM active WHERE ' + condition
    });
    expect(result.features.map(feature => feature.id)).toEqual(matches);
  }
});

test('worker projection and reopen preserve comparison semantics without precision records', async () => {
  const boundary = Math.fround(0.7);
  const layer = createObservations('Filled', [boundary, 0.6, 0.8]);
  const tool = processingTools.find(candidate => candidate.id === 'filter')!;
  const run = {
    layer: loadLayers(saveLayers([layer]))[0],
    layers: [layer],
    kind: layer.kind,
    rows: [2, 0, 0, 1],
    values: {field: 'Filled', operator: 'atLeast', value: '0.7'},
    signal: new AbortController().signal,
    engine: 'CPU' as const
  };
  const projected = restoreWorkerInput(projectWorkerInput(tool, run));
  const result = await tool.engines!.CPU!.run({...run, ...projected});
  expect(result.features.map(feature => feature.id)).toEqual([2, 0, 0]);
  expect((await runTool(tool, run)).features.map(feature => feature.id)).toEqual([2, 0, 0]);
});

test('an unmarked chart and restored decimal playback select the same boundary observations', () => {
  const packed = Math.fround(0.7);
  const next = Math.fround(0.8);
  const steps = [0, Math.fround(0.2), packed, next, 1];
  const layer = createObservations('step', steps);
  const rows = [0, 1, 2, 3, 4];
  const window = [0.7, 0.7] as const;
  const selected = getDistributionSelection(steps, window);
  expect(isInDistributionSelection(packed, 2, selected)).toBe(true);
  expect(isSameDistributionSelection(steps, rows, selected, {bounds: [packed, packed]})).toBe(true);
  expect(
    getRelationshipSeries(steps, {rows, colors: ['low', 'high'], breaks: [0.7]}).fills
  ).toEqual(['low', 'low', 'high', 'high', 'high']);
  expect(filterRows(layer, {time: window, timeField: 'step'})).toEqual([2]);
  const indexed = indexWorkspaceTimeRows(layer, rows, 'step');
  expect(indexed(window)).toEqual([2]);
  const playback = getPlaybackWindow(steps, window);
  expect(playback.resize(1)).toEqual([packed, packed]);
  expect(playback.advance()).toEqual([next, next]);
  expect(indexed(playback.advance()!)).toEqual([3]);

  const upperSteps = [0, Math.fround(0.1), Math.fround(0.2), Math.fround(0.3)];
  expect(getPlaybackWindow(upperSteps, [0, 0.1]).advance()).toEqual(upperSteps.slice(1, 3));
});

test('CPU DBSCAN and polygon boundaries retain rounded measurements after reopening', async () => {
  const boundary = Math.fround(0.7);
  const between = (boundary + 0.7) / 2;
  const source = createObservations('reading', [boundary, between, 0.8]);
  const polygons = createLayer(
    {
      ...source,
      features: source.features.map((feature, row) => ({
        ...feature,
        geometry: gridPolygon([0, 0, 3, 1], 3, 1, row)
      }))
    },
    'polygons'
  );
  const tool = (id: string) => processingTools.find(candidate => candidate.id === id)!;
  const signal = new AbortController().signal;
  for (const [id, layer, values] of [
    ['dbscan', source, {radius: 200, minimum: 2}],
    ['boundaries', polygons, {}]
  ] as const) {
    const output = await runTool(tool(id), {
      layer,
      layers: [layer],
      rows: [2, 0, 1],
      kind: layer.kind,
      values,
      signal,
      engine: 'CPU'
    });
    const [published] = loadLayers(saveLayers([createLayer(output, 'published')]));
    const filtered = await runTool(tool('filter'), {
      layer: published,
      layers: [published],
      rows: [0, 1, 2],
      kind: published.kind,
      values: {field: 'reading', operator: 'atLeast', value: '0.7'},
      signal,
      engine: 'CPU'
    });
    expect(filtered.features.map(feature => feature.properties['reading'])).toEqual([
      0.8,
      boundary
    ]);
  }
});

test('committed playback windows stay the same width and round-trip exact observation bounds', () => {
  const packed = Math.fround(0.7);
  const next = Math.fround(0.8);
  const steps = [0, packed, 0.7, next, 1];
  let state = createWorkspaceState([createObservations('step', steps)]);
  const [layer] = state.present.layers;
  const commit = (window: readonly [number, number], timeExact?: boolean) => {
    state = reduceWorkspace(state, {
      type: 'filter',
      id: layer.id,
      change: {time: window, timeField: 'step', timeExact}
    });
    return state.present.rows;
  };
  expect(commit([0.7, 0.7])).toEqual([1, 2]);
  const advance = () => {
    const {time, timeExact} = state.present.filters;
    const window = getPlaybackWindow(steps, time, timeExact);
    expect(window.size).toBe(2);
    return commit(window.advance()!, true);
  };
  expect(advance()).toEqual([2, 3]);
  expect(advance()).toEqual([3, 4]);
  expect(advance()).toEqual([0, 1]);
  const restored = loadMapProject(
    saveMapProject(state.present, {
      camera: {longitude: 0, latitude: 0, zoom: 1},
      basemap: 'None',
      showLabels: false,
      showGrid: false,
      comparison: '',
      split: 0.5
    })
  );
  expect(restored.filters.timeExact).toBe(true);
  expect(restored.rows).toEqual([0, 1]);
  expect(commit([0.7, 0.7])).toEqual([1, 2]);

  const resizeSteps = [0, 0.1, Math.fround(0.1), 0.2, 0.3];
  const resized = getPlaybackWindow(resizeSteps, [0, 0.1]).resize(2)!;
  const resizeLayer = createObservations('step', resizeSteps);
  const index = indexWorkspaceTimeRows(resizeLayer, [0, 1, 2, 3, 4], 'step');
  expect(index(resized, true)).toEqual([0, 1]);
  expect(index(resized)).toEqual([0, 1, 2]);
});

test('changing only either resident range comparison mode invalidates its pipeline input key', () => {
  const key = residentInterpolationPipeline.inputKey!;
  const bounds = {minimum: 0.7, maximum: 0.7, exact: false};
  const input = {settings: {searchRadius: 10}, range: {...bounds, secondary: bounds}};
  expect(key({...input, range: {...input.range, exact: true}})).not.toEqual(key(input));
  expect(key({...input, range: {...input.range, secondary: {...bounds, exact: true}}})).not.toEqual(
    key(input)
  );
});

test('overflowed float32 cutoffs keep ordinary comparisons for the largest finite doubles', () => {
  const maximum = Number.MAX_VALUE;
  const values = [-maximum, maximum];
  const {upper, lower} = packMapRangeValues(values);
  for (const threshold of [-1e40, 1e40]) {
    for (const value of values) {
      for (const operator of operators) {
        expect(compareWithThreshold(value, operator, threshold)).toBe(
          comparisons[operator](value, threshold)
        );
      }
    }
    const rectangles = mapRangeBounds({minimum: threshold, maximum: threshold});
    expect(
      values.filter((_, index) =>
        rectangles.some(
          ([left, bottom, right, top]) =>
            upper[index] >= left &&
            upper[index] <= right &&
            lower[index] >= bottom &&
            lower[index] <= top
        )
      )
    ).toEqual([]);
  }
});
