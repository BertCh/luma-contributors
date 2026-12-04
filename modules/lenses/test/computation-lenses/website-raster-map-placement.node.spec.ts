// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getGPUComputationRasterSamplePosition} from '@luma-contributors/analysis/computation-record';
import {extractLensViewModel} from '../../../../website/src/lens/extract-lens-view-model';
import type {LensRaster} from '../../../../website/src/lens/types';
import {
  makeRasterCapture,
  makeRasterFixtureRecord,
  RASTER_PLACEMENT_FIXTURES
} from './raster-map-placement-fixtures';

const SCENARIO_ID = 'lens.raster-map-placement';
const MISSING_PLACEMENT = {kind: 'raster', shape: [2, 2]} as const;

function readGrid(raster: LensRaster | undefined): number[] {
  if (!raster) throw new Error('Expected a placed raster');
  return Array.from(Buffer.from(raster.grid, 'base64'));
}

test.each(RASTER_PLACEMENT_FIXTURES)('$name places samples at the captured centres', fixture => {
  const capture = makeRasterCapture(fixture.geometry);
  const map = extractLensViewModel(
    SCENARIO_ID,
    makeRasterFixtureRecord([capture], fixture.centres)
  ).map;
  const [width, height] = fixture.previewShape ?? [2, 2];
  expect(map?.aspectRatio).toBeCloseTo(fixture.aspectRatio, 12);
  expect(map?.raster).toMatchObject({name: 'result', width, height, min: 12, max: 48});
  expect(map?.layers).toEqual([
    {
      name: 'pixel centres',
      positions: fixture.positions.map(value => Number(value.toFixed(4)))
    }
  ]);
  expect(readGrid(map?.raster)).toEqual(fixture.bytes);
  expect(Array.from(capture.values)).toEqual([12, 24, 36, 48]);
});

test('new axis-aligned previews preserve the ground ratio and legacy previews keep the clamp', () => {
  const wide = makeRasterCapture({...MISSING_PLACEMENT, affine: [4, 0, 10, 0, -1, 2]});
  const wideRecord = makeRasterFixtureRecord([wide], [12, 1.5, 16, 0.5]);
  const wideModel = extractLensViewModel(SCENARIO_ID, wideRecord).map;
  expect(wideModel?.aspectRatio).toBe(4);
  expect(wideModel?.layers[0].positions).toEqual([0.25, 0.25, 0.75, 0.75]);
  expect(readGrid(wideModel?.raster)).toEqual([0, 85, 170, 255]);

  const legacy = makeRasterCapture({kind: 'raster', shape: [4, 1], origin: [10, 2], cellSize: 1});
  const legacyModel = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([legacy])).map;
  expect(legacyModel?.aspectRatio).toBe(2);
  expect(readGrid(legacyModel?.raster)).toEqual([0, 85, 170, 255]);
});

test('legacy and affine placement agree on the northward grid', () => {
  const centres = [31, 45, 33, 45, 31, 47, 33, 47];
  const legacy = makeRasterCapture({
    ...MISSING_PLACEMENT,
    origin: [30, 44],
    cellSize: 2,
    rowDirection: 'north'
  });
  const affine = makeRasterCapture({...MISSING_PLACEMENT, affine: [2, 0, 30, 0, 2, 44]});
  const legacyModel = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([legacy], centres));
  const affineModel = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([affine], centres));
  expect(JSON.stringify(affineModel)).toBe(JSON.stringify(legacyModel));
  expect(legacyModel.map?.layers[0].positions).toEqual(RASTER_PLACEMENT_FIXTURES[1].positions);
  expect(readGrid(legacyModel.map?.raster)).toEqual([170, 255, 0, 85]);
});

test('a legacy interleaved raster preserves the committed DEM preview bytes', () => {
  // Output capture and complete map copied from the pre-change terrain-dem-coregistration JSON.
  const capture = makeRasterCapture(
    {
      kind: 'raster',
      shape: [3, 3],
      affine: [1, 0, 0, 0, 1, 0],
      origin: [0, 0],
      cellSize: 1,
      rowDirection: 'north',
      pixelInterpretation: 'area',
      unit: 'm'
    },
    {
      name: 'differences',
      components: 2,
      values: [0, 1, 0, 1, 0, 1, 98, 1, 3, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }
  );
  const map = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([capture])).map;
  const expected = {
    title: 'differences',
    aspectRatio: 1,
    raster: {
      name: 'differences',
      width: 3,
      height: 3,
      grid: '/wMIAwADAAMA',
      min: 0,
      max: 98,
      png:
        'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAMAAAADCAYAAABWKLW/' +
        'AAAAIElEQVR4nGP486znPw+fLoOAgDEjA4jBxasJpuEMEA0ApIgFnvTBCjYAAAAASUVORK5CYII='
    },
    layers: []
  };
  expect(JSON.stringify(map)).toBe(JSON.stringify(expected));
});

test('an unplaced output can inherit an affine from a same-record raster on the same grid', () => {
  const fixture = RASTER_PLACEMENT_FIXTURES[1];
  const output = makeRasterCapture(MISSING_PLACEMENT);
  const input = makeRasterCapture(fixture.geometry, {
    id: 'input',
    name: 'input',
    role: 'input',
    values: [9, 9, 9, 9]
  });
  const map = extractLensViewModel(
    SCENARIO_ID,
    makeRasterFixtureRecord([input, output], fixture.centres)
  ).map;
  expect(map?.raster?.name).toBe('result');
  expect(readGrid(map?.raster)).toEqual(fixture.bytes);
  expect(map?.layers[0].positions).toEqual(fixture.positions);
});

test('recorded scale and a matching 2D key space use the documented local top edge', () => {
  const output = makeRasterCapture({...MISSING_PLACEMENT, cellSize: 4});
  const centres = [2, 6, 6, 6, 2, 2, 6, 2];
  const map = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([output], centres)).map;
  expect(readGrid(map?.raster)).toEqual([0, 85, 170, 255]);
  expect(map?.layers[0].positions).toEqual(RASTER_PLACEMENT_FIXTURES[0].positions);
});

test('a local grid established by the input places the distinct output values', () => {
  const input = makeRasterCapture(
    {...MISSING_PLACEMENT, cellSize: 4},
    {
      id: 'input',
      name: 'input',
      role: 'input',
      values: [70, 70, 70, 70]
    }
  );
  const output = makeRasterCapture(MISSING_PLACEMENT);
  const centres = [2, 6, 6, 6, 2, 2, 6, 2];
  const localRecord = makeRasterFixtureRecord([input, output], centres);
  const model = extractLensViewModel(SCENARIO_ID, localRecord);
  expect(model.map?.title).toBe('result');
  expect(readGrid(model.map?.raster)).toEqual([0, 85, 170, 255]);
  expect(model.map?.layers[0].positions).toEqual(RASTER_PLACEMENT_FIXTURES[0].positions);

  const anchoredInput = {
    ...input,
    geometry: {
      ...MISSING_PLACEMENT,
      coordinateModel: 'projected',
      affine: [4, 0, 30, 0, -4, 50] as const
    }
  };
  const scaleOnlyOutput = makeRasterCapture({...MISSING_PLACEMENT, cellSize: 4});
  const anchoredRecord = makeRasterFixtureRecord([anchoredInput, scaleOnlyOutput], [32, 48]);
  const anchoredMap = extractLensViewModel(SCENARIO_ID, anchoredRecord).map;
  expect(anchoredMap?.title).toBe('result');
  expect(anchoredMap?.layers[0].positions).toEqual([0.25, 0.25]);
});

test('an explicit origin on a declared grid uses the record unit cell-size default', () => {
  const geometry = {...MISSING_PLACEMENT, origin: [30, 50], rowDirection: 'south'} as const;
  expect(getGPUComputationRasterSamplePosition(geometry, 0, 0)).toEqual([30.5, 49.5]);
  const record = makeRasterFixtureRecord([makeRasterCapture(geometry)], [30.5, 49.5]);
  const map = extractLensViewModel(SCENARIO_ID, record).map;
  expect(readGrid(map?.raster)).toEqual([0, 85, 170, 255]);
  expect(map?.layers[0].positions).toEqual([0.25, 0.25]);
  const unlinked = makeRasterCapture(geometry, {keySpace: 'undeclared'});
  expect(
    extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([unlinked])).map
  ).toBeUndefined();
});

test('shape alone, incompatible key spaces and ambiguous peers cannot place an output', () => {
  const output = makeRasterCapture(MISSING_PLACEMENT);
  const unrelated = makeRasterCapture(RASTER_PLACEMENT_FIXTURES[0].geometry, {
    id: 'unrelated',
    name: 'unrelated',
    role: 'input',
    keySpace: 'other-cells'
  });
  const first = {...unrelated, id: 'first', name: 'first', keySpace: 'cells'};
  const second = makeRasterCapture(RASTER_PLACEMENT_FIXTURES[1].geometry, {
    id: 'second',
    name: 'second',
    role: 'input'
  });
  const differentShape = {
    ...first,
    geometry: {...RASTER_PLACEMENT_FIXTURES[0].geometry, shape: [4, 1] as const}
  };
  const extractMap = (captures: readonly (typeof output)[]) =>
    extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord(captures)).map;
  expect(extractMap([output])).toBeUndefined();
  expect(extractMap([output, unrelated])?.raster?.name).toBe('unrelated');
  expect(extractMap([output, first, second])?.raster?.name).toBe('first');
  expect(extractMap([output, differentShape])?.raster?.name).toBe('first');
});

test('scale alone cannot locate a named world grid', () => {
  const geometry = {...MISSING_PLACEMENT, cellSize: 4, crs: 'EPSG:32610'};
  const output = makeRasterCapture(geometry);
  expect(extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([output])).map).toBeUndefined();
  const matchingFrame = makeRasterCapture(
    {...MISSING_PLACEMENT, affine: [4, 0, 30, 0, -4, 50], crs: 'EPSG:32610'},
    {id: 'input', name: 'input', role: 'input'}
  );
  const otherFrame = {
    ...matchingFrame,
    geometry: {...matchingFrame.geometry, kind: 'raster', crs: 'EPSG:32611'}
  };
  const extractRasterName = (input: typeof matchingFrame) =>
    extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([output, input])).map?.raster?.name;
  expect(extractRasterName(matchingFrame)).toBe('result');
  expect(extractRasterName(otherFrame)).toBe('input');
});

test('a singular affine and a truncated capture are skipped in favour of a placed input', () => {
  const input = makeRasterCapture(RASTER_PLACEMENT_FIXTURES[0].geometry, {
    id: 'input',
    name: 'input',
    role: 'input'
  });
  const singular = makeRasterCapture({
    ...MISSING_PLACEMENT,
    origin: [30, 50],
    cellSize: 2,
    affine: [2, 1, 30, 2, 1, 50]
  });
  const truncated = makeRasterCapture(RASTER_PLACEMENT_FIXTURES[0].geometry, {values: [12, 24]});
  for (const output of [singular, truncated]) {
    const map = extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([output, input])).map;
    expect(map?.raster?.name).toBe('input');
    expect(readGrid(map?.raster)).toEqual([0, 85, 170, 255]);
  }
});

test('an oblique determinant below the normal Float64 range leaves the capture unplaced', () => {
  const transposed = (step: number) =>
    makeRasterCapture({
      ...MISSING_PLACEMENT,
      affine: [0, step, 0, step, 0, 0]
    });
  const mapOf = (step: number) =>
    extractLensViewModel(SCENARIO_ID, makeRasterFixtureRecord([transposed(step)])).map;
  expect(mapOf(1e-200)).toBeUndefined();
  const supported = mapOf(1e-100);
  expect(supported?.raster).toMatchObject({width: 4, height: 4, min: 12, max: 48});
  expect(readGrid(supported?.raster)).toContain(255);
});

test('cell-centre overlays use the graph grid, while unrelated units and grids are omitted', () => {
  const raster = makeRasterCapture({
    ...MISSING_PLACEMENT,
    affine: [120, 0, 670120, 0, -120, 4448720],
    unit: 'm'
  });
  const cell = {
    id: 'observers',
    name: 'observers',
    graph: 'graph',
    role: 'input',
    elementType: 'f32',
    components: 2,
    values: [1, 0, 0, 1],
    keySpace: 'observers',
    geometry: {kind: 'points', coordinateModel: 'projected', unit: 'cell'}
  };
  const foreignCell = {...cell, id: 'foreign', name: 'foreign', graph: 'other-graph'};
  const kilometres = {
    ...cell,
    id: 'kilometres',
    name: 'kilometres',
    values: [670.3, 4448.66],
    geometry: {...cell.geometry, unit: 'km'}
  };
  const metres = {
    ...cell,
    id: 'metres',
    name: 'metres',
    values: [670300, 4448660],
    geometry: {...cell.geometry, unit: 'm'}
  };
  const record = makeRasterFixtureRecord([raster, foreignCell, kilometres, cell, metres]);
  expect(extractLensViewModel(SCENARIO_ID, record).map?.layers).toEqual([
    {name: 'observers', positions: [0.75, 0.25, 0.25, 0.75]},
    {name: 'metres', positions: [0.75, 0.25]}
  ]);
  const otherGrid = makeRasterCapture(
    {
      ...MISSING_PLACEMENT,
      affine: [120, 0, 670240, 0, -120, 4448720],
      unit: 'm'
    },
    {id: 'other-grid', keySpace: 'other-cells', role: 'input'}
  );
  const ambiguous = makeRasterFixtureRecord([raster, otherGrid, cell]);
  expect(extractLensViewModel(SCENARIO_ID, ambiguous).map?.layers).toEqual([]);
});

test('an overlay naming another declared grid cannot borrow the only placed grid', () => {
  const raster = makeRasterCapture({
    ...MISSING_PLACEMENT,
    affine: [120, 0, 670120, 0, -120, 4448720],
    unit: 'm'
  });
  const observer = {
    id: 'observer',
    name: 'observer',
    graph: 'graph',
    role: 'input',
    elementType: 'f32',
    components: 2,
    values: [1, 0],
    keySpace: 'ridge-observers',
    geometry: {kind: 'points', coordinateModel: 'projected', unit: 'cell'}
  };
  const otherGridPoint = {
    ...observer,
    id: 'grid-b-point',
    name: 'grid B point',
    keySpace: 'grid-b'
  };
  const record = makeRasterFixtureRecord([raster, otherGridPoint, observer]);
  record.axes = {
    keySpaces: [
      ...record.axes!.keySpaces,
      {id: 'grid-b', indexSpace: '2d', shape: [2, 2], size: 4},
      {id: 'ridge-observers', indexSpace: '1d', size: 1}
    ]
  };
  expect(extractLensViewModel(SCENARIO_ID, record).map?.layers).toEqual([
    {name: 'observer', positions: [0.75, 0.25]}
  ]);
});

test.each([false, true])('odd-width raster aligns the final blocks (legacy=%s)', legacy => {
  const shape = [65, 32] as const;
  const values = Float32Array.from({length: 65 * 32}, (_, index) => {
    const column = index % 65;
    return column === 64 ? 200 : column === 63 ? 100 : 0;
  });
  const raster = makeRasterCapture(
    {
      kind: 'raster',
      shape,
      affine: [1, 0, 0, 0, -1, 32],
      ...(legacy ? {cellSize: 1, origin: [0, 32] as const} : {})
    },
    {values}
  );
  const record = makeRasterFixtureRecord([raster], [63.5, 31.5, 64.5, 31.5]);
  const {map} = extractLensViewModel(SCENARIO_ID, record);
  expect(map?.raster).toMatchObject({width: 33, height: 16, max: legacy ? 200 : 150});
  const bytes = readGrid(map?.raster);
  expect(bytes.slice(31, 33)).toEqual(legacy ? [64, 255] : [0, 255]);
  const positions = map?.layers[0].positions;
  expect(positions?.[0]).toBeCloseTo(legacy ? 31.75 / 33 : 63.5 / 65, 4);
  expect(positions?.[2]).toBeCloseTo(legacy ? 32.5 / 33 : 64.5 / 65, 4);
  expect(Math.floor((positions?.[0] ?? NaN) * 33)).toBe(legacy ? 31 : 32);
});

test('a newly placed interleaved raster has one correctly strided sample per cell', () => {
  const fixture = RASTER_PLACEMENT_FIXTURES[0];
  const output = makeRasterCapture(fixture.geometry, {
    components: 2,
    values: [12, 100, 24, -100, 36, 200, 48, -200]
  });
  const map = extractLensViewModel(
    SCENARIO_ID,
    makeRasterFixtureRecord([output], fixture.centres)
  ).map;
  expect(readGrid(map?.raster)).toEqual([0, 85, 170, 255]);
  expect(map?.layers[0].positions).toEqual(fixture.positions);
});
