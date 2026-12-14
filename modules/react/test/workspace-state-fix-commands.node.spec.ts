// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, onTestFinished, test, vi} from 'vitest';
import {
  createWorkspaceCommands,
  createWorkspaceState,
  reduceWorkspace
} from '../src/workspace/controller';
import type {MapFeature} from '../src/map/features';
import {createMapBrush} from '../src/workspace/gpu-filter-brush';
import type {MapRangeSettings} from '../src/workspace/gpu-filter';
import {loadMapProject, saveMapProject, type MapViewSettings} from '../src/workspace/project';
import {saveLayers, type MapDataset} from '../src/workspace/session';
import {isWithinThresholdRange} from '../src/workspace/threshold';
import {resolveTimeRange} from '../src/workspace/time-column';

type WorkspaceAction = Parameters<typeof reduceWorkspace>[1];

const feature: MapFeature = {
  type: 'Feature',
  properties: {score: 1},
  geometry: {type: 'Point', coordinates: [0, 0]}
};
const view: MapViewSettings = {
  camera: {longitude: 0, latitude: 0, zoom: 4},
  basemap: 'Light',
  showLabels: true,
  showGrid: false,
  comparison: '',
  split: 0.5
};
const datasets = [{name: 'Survey', features: [feature, {...feature, properties: {score: 2}}]}];

// Queue actions until the next render to exercise the command boundary before React reduces them.
function createCommandHarness(
  initialLayers: readonly MapDataset[] = datasets,
  brush?: Parameters<typeof createWorkspaceCommands>[2]
) {
  let history = createWorkspaceState(initialLayers);
  const pending: WorkspaceAction[] = [];
  return {
    commands: createWorkspaceCommands(action => pending.push(action), initialLayers.length, brush),
    render() {
      history = pending.splice(0).reduce(reduceWorkspace, history);
      return history;
    }
  };
}

function delayRead(text: string) {
  let finish = () => {};
  const read = new Promise<string>(resolve => {
    finish = () => resolve(text);
  });
  return {file: {size: text.length, text: () => read}, finish};
}

test('a drawing and undo cancel pending project and layer stack replacements before commit', async () => {
  const {commands, render} = createCommandHarness();
  const workspace = render().present;
  const projectText = saveMapProject(workspace, view);
  const stackText = saveLayers(workspace.layers);
  const projectRead = delayRead(projectText);
  const openingProject = commands.restoreProjectFromFile(projectRead.file);
  commands.drawFeature(feature);
  projectRead.finish();
  await expect(openingProject).rejects.toThrow(/workspace changed/);
  const drawn = render().present;
  expect(drawn.layers[0].name).toBe('Sketches');
  expect(drawn.projectGeneration).toBe(workspace.projectGeneration);

  const stackRead = delayRead(stackText);
  const openingStack = commands.restoreLayersFromFile(stackRead.file);
  commands.undo();
  stackRead.finish();
  await expect(openingStack).rejects.toThrow(/workspace changed/);
  const undone = render();
  expect(undone.present.layers[0].name).toBe('Survey');
  expect(undone.present.projectGeneration).toBe(workspace.projectGeneration);
  expect(undone.future).toHaveLength(1);

  await expect(
    commands.restoreProjectFromFile({size: projectText.length, text: async () => projectText})
  ).resolves.toEqual(view);
  const replacement = render().present;
  expect(replacement.projectGeneration).not.toBe(workspace.projectGeneration);
  await commands.restoreLayersFromFile({size: stackText.length, text: async () => stackText});
  const stack = render().present;
  expect(stack.projectGeneration).not.toBe(replacement.projectGeneration);
  commands.undo();
  expect(render().present.projectGeneration).toBe(replacement.projectGeneration);
  commands.redo();
  expect(render().present.projectGeneration).toBe(stack.projectGeneration);
});

test('an oversized project file is rejected before reading text', async () => {
  const text = vi.fn(async () => '');
  const {commands} = createCommandHarness();
  await expect(commands.restoreProjectFromFile({size: 65 * 1024 * 1024, text})).rejects.toThrow(
    /64 MiB/
  );
  expect(text).not.toHaveBeenCalled();
});

test('updateFilters takes ownership before React reduces the queued command', () => {
  const {commands, render} = createCommandHarness();
  const spatial = new Set([0]);
  const range: [number, number] = [1, 1];
  const rule = {field: 'score', operator: 'between' as const, value: [1, 1] as [number, number]};
  commands.updateFilters('1', {range, spatial, attributes: {match: 'all', rules: [rule]}});
  spatial.clear();
  range[0] = 2;
  rule.value[0] = 2;
  const filtered = render().present;
  expect(filtered.rows).toEqual([0]);
  expect([...filtered.filters.spatial!]).toEqual([0]);
});

test('style commands snapshot valid host settings before dispatch reduction', () => {
  const {commands, render} = createCommandHarness();
  const layer = render().present.layers[0];
  const style = {...layer.style, opacity: 0.5};
  commands.setLayerStyle(layer.id, style);
  style.opacity = 2;
  const changed = render().present.layers[0];
  expect(changed.style.opacity).toBe(0.5);
  expect(changed.encoding).toBe(layer.encoding);
});

test('a rounded numeric GPU timeline survives an unrelated edit, selection, and project reopen', async () => {
  const rounded = Math.fround(0.1);
  const read = vi.fn(async ({minimum, maximum, secondary}: MapRangeSettings) =>
    isWithinThresholdRange(rounded, minimum ?? -Infinity, maximum ?? Infinity) &&
    isWithinThresholdRange(rounded, secondary?.minimum ?? -Infinity, secondary?.maximum ?? Infinity)
      ? [0]
      : []
  );
  const brush = createMapBrush(async () => ({read, destroy() {}}));
  onTestFinished(brush.destroy);
  const features = Array<MapFeature>(65536).fill(feature);
  features[0] = {...feature, properties: {score: rounded, name: 'Boundary'}};
  const {commands, render} = createCommandHarness(
    [
      {
        ...datasets[0],
        summary: [{label: 'float32Fields', value: '["score"]'}],
        features
      }
    ],
    brush
  );
  const layer = render().present.layers[0];
  const range = [0, 0.1] as const;
  commands.brushFilters(layer, render().present.filters, {range});
  await vi.waitFor(() => expect(render().present.filters.range).toEqual(range));
  const filtered = render().present;
  expect(filtered.rows).toEqual([0]);
  expect(read).toHaveBeenNthCalledWith(
    1,
    {minimum: 0, maximum: 0.1, secondary: undefined},
    expect.any(AbortSignal)
  );
  commands.brushFilters(layer, filtered.filters, {timeField: 'score', time: [0, 0.1]});
  await vi.waitFor(() => expect(render().present.filters.time).toEqual([0, 0.1]));
  expect(render().present.rows).toEqual([0]);
  expect(read).toHaveBeenNthCalledWith(
    2,
    {
      minimum: 0,
      maximum: 0.1,
      secondary: {minimum: 0, maximum: 0.1}
    },
    expect.any(AbortSignal)
  );
  commands.selectRow(layer.id, 0);
  commands.updateFilters(layer.id, {query: 'Boundary'});
  const changed = render().present;
  expect(changed.rows).toEqual([0]);
  expect(changed.selected).toBe(0);
  const restored = loadMapProject(saveMapProject(changed, view));
  expect(restored.filters.time).toEqual(range);
  expect(restored.filters.range).toEqual(range);
  expect(restored.rows).toEqual([0]);
  expect(restored.selected).toBe(0);
});

test('date playback keeps exact milliseconds when a numeric marker shares the field name', () => {
  const observed = '2024-07-01T00:00:00.123Z';
  const timestamp = Date.parse(observed);
  const window = [timestamp, timestamp] as const;
  const brush: NonNullable<Parameters<typeof createWorkspaceCommands>[2]> = {
    update(layer, _filters, change, commit) {
      const resolved = resolveTimeRange(layer, 'observed', window)!;
      const [minimum, maximum] = resolved.bounds;
      commit(
        change,
        resolved.values.flatMap((value, row) => (value >= minimum && value <= maximum ? [row] : []))
      );
    },
    flush() {},
    destroy() {}
  };
  const {commands, render} = createCommandHarness(
    [
      {
        name: 'Dated observations',
        summary: [{label: 'float32Fields', value: '["observed"]'}],
        features: [
          {...feature, properties: {observed}},
          {...feature, properties: {observed: '2024-07-01T00:00:00.124Z'}},
          {...feature, properties: {observed: 0}}
        ]
      }
    ],
    brush
  );
  const {layers, filters} = render().present;
  commands.brushFilters(layers[0], filters, {timeField: 'observed', time: window});
  expect(render().present.rows).toEqual([0]);
});
