// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {parseMapFeatures, type MapFeature} from '../src/map/features';
import {createLayer, type MapLayer} from '../src/workspace/session';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {rasterSample, rasterTools} from '../src/workspace/processing/raster';
import {getGrid, gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolValues} from '../src/workspace/processing/types';

function layerOf(values: (number | null)[], id = 'grid', shift = 0) {
  const features = values.map(
    (value, index): MapFeature => ({
      type: 'Feature',
      id: index,
      properties: {value, residents: index + 1},
      geometry: gridPolygon([shift, 0, shift + 3, 3], 3, 3, index)
    })
  );
  return createLayer({name: id, features}, id);
}
function setup(
  layer: MapLayer,
  targets: MapLayer[] = [],
  rows: readonly number[] = layer.features.map((_, index) => index)
) {
  return {layer, layers: [layer, ...targets], kind: layer.kind, rows};
}

async function run(id: string, input: ReturnType<typeof setup>, settings: ToolValues = {}) {
  const tool = rasterTools.find(item => item.id === id)!;
  const values = {...getToolDefaults(tool, input), ...settings};
  const issue = getToolIssue(tool, input, values);
  if (issue) throw new Error(issue);
  const output = await tool.run({...input, values, signal: new AbortController().signal});
  return output.features.map(feature => feature.properties);
}

const smallGrid = layerOf([1, 2, 3, 4, null, 6, 7, 8, 9]);

it('recovers a geographic grid in spatial order from unordered cells, preserving filtered gaps', async () => {
  const grid = getGrid(setup(smallGrid, [], [8, 0, 5]));
  expect(grid.spacing).toEqual([1, 1]);
  expect(grid.origin).toEqual([0, 3]);
  expect([...grid.rows]).toEqual([0, -1, -1, -1, -1, 5, -1, -1, 8]);
  const rows = await run('raster-fill', setup(smallGrid, [], [8, 0, 5]));
  expect(rows.map(row => row['Filled'])).toEqual([1, 6, 9]);
  expect(smallGrid.features[0].properties).not.toHaveProperty('Filled');
  const repeated = setup(smallGrid, [], [0, 0, 1]);
  expect(() => getGrid(repeated)).toThrow(/regular/);
  const pointGrid = createLayer(
    {
      name: 'grid',
      features: parseMapFeatures(
        'longitude,latitude,height\n1,20,1\n2,20,2\n3,20,3\n1,19,4\n2,19,5\n3,19,6'
      )
    },
    'grid'
  );
  const filtered = setup(pointGrid, [], [0, 2, 3, 5]);
  const points = getGrid(filtered);
  expect(points.width).toBe(3);
  expect(points.rows[1]).toBeLessThan(0);
  expect((await run('raster-focal', filtered)).map(row => row['Focal mean'])).toEqual([
    2.5, 4.5, 2.5, 4.5
  ]);
});

it('rasterizes samples into complete cells, counts missing measurements only for counts', async () => {
  const points = createLayer(
    {name: 'samples', features: parseMapFeatures('lon,lat,amount\n0,0,1\n2,2,3\n0.1,0,3\n0,2,')},
    'points'
  );
  const input = setup(points);
  const counts = await run('rasterize-points', input, {width: 2, height: 2});
  expect(counts.map(row => row['Cell value'])).toEqual([1, 1, 2, 0]);
  const means = await run('rasterize-points', input, {
    width: 2,
    height: 2,
    statistic: 'mean',
    field: 'amount'
  });
  expect(means.map(row => row['Cell value'])).toEqual([null, 3, 2, null]);
  await expect(run('rasterize-points', input, {width: 300})).rejects.toThrow(/256/);
});

it('fills gaps one simultaneous pass at a time and leaves original values unchanged', async () => {
  const grid = layerOf([8, null, null, null, null, null, null, null, null]);
  const once = await run('raster-fill', setup(grid), {passes: 1, minimum: 1});
  expect(once.map(row => row['Fill pass'])).toEqual([0, 1, null, 1, 1, null, null, null, null]);
  expect(once[8]['Still missing']).toBe(1);
  const twice = await run('raster-fill', setup(grid), {passes: 2, minimum: 1});
  expect(twice[8]).toMatchObject({Filled: 8, 'Still missing': 0, 'Fill pass': 2});
  const original = await run('raster-focal', setup(smallGrid), {statistic: 'Median'});
  expect(original[0]['Focal median']).toBe(2);
  expect(original[0]['Relative position']).toBe(-2);
  expect(original[4]['Focal median']).toBeNull();
});

it('computes contributing areas, outlet basins and Strahler orders, and fills a depression to its spill level', async () => {
  const pit = layerOf([2, 2, 2, 2, -1, 2, 2, 2, 1]);
  const natural = await run('drainage-network', setup(pit), {fill: false, threshold: 1});
  expect(natural[4]).toMatchObject({
    'Contributing cells': 9,
    'Stream order': 2,
    'Direction (°)': null,
    Basin: 5
  });
  const filled = await run('drainage-network', setup(pit), {fill: true, threshold: 3});
  expect(filled[4]).toMatchObject({
    'Filled elevation': 1,
    'Fill depth': 2,
    'Direction (°)': 135,
    Basin: 9
  });
  expect(filled[8]).toMatchObject({
    'Contributing cells': 9,
    'Direction (°)': null,
    Basin: 9,
    Stream: 1
  });
  expect(filled[8]['Upstream km²']).toBeGreaterThan(110000);
  expect(filled[0]['Reach ID']).toBeNull();
  const missing = await run('drainage-network', setup(smallGrid));
  expect(missing[4]['Contributing cells']).toBeNull();
  expect(missing[0]['Contributing cells']).toBe(8);
});

it('connects equal class values, respects diagonal adjacency, and reports areas and perimeter', async () => {
  const grid = layerOf([1, null, 1, null, 1, null, 1, null, 1]);
  const separate = await run('raster-patches', setup(grid));
  expect(separate[0]).toMatchObject({'Patch cells': 1, 'Patches in class': 5});
  expect(separate[0]['Patch edge km']).toBeGreaterThan(440);
  const connected = await run('raster-patches', setup(grid), {diagonal: true});
  expect(connected[0]).toMatchObject({'Patch cells': 5, 'Patches in class': 1});
  expect(connected[0]['Patch km²']).toBeGreaterThan(60000);
  expect(connected[1]['Patch cells']).toBeNull();
});

it('aligns grid differences, rejects a subcell shift, and assigns boundary centers to the first zone once', async () => {
  const zones = createLayer(
    {
      name: 'zones',
      features: [0, 1].map(
        (_, index): MapFeature => ({
          type: 'Feature',
          properties: {},
          geometry: gridPolygon([0, 0, 3, 3], 2, 1, index)
        })
      )
    },
    'zones'
  );
  const earlier = layerOf(Array(9).fill(1), 'earlier');
  const input = setup(smallGrid, [zones, earlier]);
  const summary = await run('raster-zones', input, {
    zones: 'zones',
    threshold: 7,
    population: 'residents'
  });
  expect(summary[0]).toMatchObject({
    'Assigned cells': 6,
    'Observed cells': 5,
    'Observed population': 22,
    'Exposed population': 15,
    'Total population': 27,
    'Zone sum': 22
  });
  expect(summary[1]).toMatchObject({'Assigned cells': 3, 'Observed cells': 3, 'Zone mean': 6});
  const changes = {before: 'earlier', earlier: 'value', threshold: 6, zones: ''};
  const differences = await run('raster-change', input, changes);
  expect(differences.map(row => row['Change'])).toEqual([0, 1, 2, 3, null, 5, 6, 7, 8]);
  const regional = await run('raster-change', input, {...changes, zones: 'zones'});
  expect(regional[0]).toMatchObject({'Mean change': 3.4, 'Above threshold': 2});
  const shifted = setup(smallGrid, [layerOf(Array(9).fill(1), 'earlier', 0.1)]);
  await expect(run('raster-change', shifted, changes)).rejects.toThrow(/aligned edges/);
});

it('runs the terrain sample through drainage and accounts for every source cell at an outlet', async () => {
  const layer = createLayer(rasterSample, 'valley');
  const input = setup(layer);
  expect(getGrid(input)).toMatchObject({width: 52, height: 40});
  const rows = await run('drainage-network', input);
  const outlets = rows.filter(row => row['Direction (°)'] === null);
  expect(outlets.reduce((sum, row) => sum + Number(row['Contributing cells']), 0)).toBe(
    layer.count
  );
  for (const id of ['terrain-derivatives', 'band-math']) {
    const tool = rasterTools.find(item => item.id === id)!;
    expect(getToolIssue(tool, input, getToolDefaults(tool, input))).toBeUndefined();
  }
});

it('traces downstream reaches from source cells and applies a strict stream threshold', async () => {
  const slope = layerOf([3, 3, 3, 2, 2, 2, 1, 1, 1]);
  const input = setup(slope);
  const streams = await run('stream-reaches', input, {threshold: 1});
  expect(streams).toHaveLength(3);
  expect(streams[0]).toMatchObject({'Stream order': 1, 'Drop (m)': 2, Basin: 7});
  expect(Number(streams[0]['Length (m)'])).toBeCloseTo(222390, -1);
  await expect(run('stream-reaches', input, {threshold: 4})).rejects.toThrow(/No stream segments/);
});

it('traces a linear threshold through exact vertices and breaks at missing triangles', async () => {
  const slope = layerOf([1, 2, 3, 1, 2, 3, 1, 2, 3]);
  const full = await run('raster-contours', setup(slope), {mode: 'single', level: 2});
  expect(full).toHaveLength(1);
  expect(full[0]).toMatchObject({Level: 2, Segments: 2});
  expect(Number(full[0]['Length (m)'])).toBeCloseTo(222390, -1);
  const partial = await run('raster-contours', setup(slope, [], [0, 1, 2, 3, 4, 5]), {
    mode: 'single',
    level: 2.5
  });
  expect(partial[0]).toMatchObject({Level: 2.5, Segments: 2});
  expect(Number(partial[0]['Length (m)'])).toBeCloseTo(111195, -1);
  await expect(run('raster-contours', setup(slope), {mode: 'single', level: 4})).rejects.toThrow(
    /No contour/
  );
});

it('keeps cancellation atomic and reports gaps in the sample grid through the recipe interface', async () => {
  const layer = createLayer(rasterSample, 'sample');
  const input = setup(layer);
  const tool = rasterTools.find(candidate => candidate.id === 'raster-fill')!;
  const values = getToolDefaults(tool, input);
  expect(values['field']).toBe('Elevation with gaps');
  const controller = new AbortController();
  await expect(
    tool.run({...input, values, signal: controller.signal, progress: () => controller.abort()})
  ).rejects.toMatchObject({name: 'AbortError'});
  const differences = await run('raster-change', input);
  expect(differences.some(row => Number(row['Change']) > 0)).toBe(true);
  expect(differences.some(row => Number(row['Change']) < 0)).toBe(true);
  const filled = await run('raster-fill', input);
  expect(filled.some(row => Number(row['Fill pass']) > 0)).toBe(true);
  expect(filled.every(row => row['Still missing'] === 0)).toBe(true);
  expect(layer.keys).not.toContain('Fill pass');
});
