// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import {runCatalogOperationAsync} from '../../src/analysis/catalog-bindings';
import {
  parseCatalogTableInput,
  serializeCatalogTableInput
} from '../../src/analysis/catalog-data-input';
import {
  MAXIMUM_CATALOG_SPLAT_ROWS,
  runCatalogResidentSplatSelection,
  SPLAT_SELECTION_BINDING,
  type CatalogResidentSplatScene,
  type CatalogSplatSphere
} from '../../src/analysis/catalog-splat-selection/index';
import {getWorkflowCatalogInput} from '../../src/workflows/workflow-data';
import {makeWorkflowTableSourceOperation} from '../../src/workflows/workflow-table-source-operation';
import {makeFixtureHost} from '../workflows/workflow-fixtures';
import {
  makeSplatFixtureTable,
  SCENE_METERS_PER_UNIT,
  selectSplatFixtureOnCpu,
  SPHERE_CENTER,
  SPHERE_RADIUS_METERS
} from './splat-selection-reference';

const createBuffer = vi.fn(() => {
  throw new Error('Unexpected GPU allocation');
});
const device = {createBuffer, limits: {maxStorageBufferBindingSize: 128}} as unknown as Device;
const sphere = {center: SPHERE_CENTER, radiusMeters: SPHERE_RADIUS_METERS};
// Preserve the luma.gl prototype while controlling the metadata used by preflight.
const makeBuffer = (byteLength: number, overrides: Partial<Buffer> = {}): Buffer =>
  Object.setPrototypeOf(
    {byteLength, device, usage: Buffer.STORAGE, destroyed: false, ...overrides},
    Buffer.prototype
  );
const scene: CatalogResidentSplatScene = {
  rowCount: 1,
  metersPerUnit: 2.5,
  positions: makeBuffer(12),
  scales: makeBuffer(12),
  rotations: makeBuffer(16),
  opacities: makeBuffer(4),
  sourceIds: makeBuffer(4)
};

test('CPU metric sphere includes the boundary and reports only unmasked invalid rows', () => {
  expect(selectSplatFixtureOnCpu(SPHERE_CENTER, SPHERE_RADIUS_METERS)).toEqual({
    rows: [1, 3, 6],
    mask: [0, 1, 0, 1, 0, 0, 1, 0, 0, 0],
    count: 3,
    invalidCount: 2
  });
  expect(selectSplatFixtureOnCpu(SPHERE_CENTER, SPHERE_RADIUS_METERS, false)).toEqual({
    rows: [1, 3, 6, 9],
    mask: [0, 1, 0, 1, 0, 0, 1, 0, 0, 1],
    count: 4,
    invalidCount: 3
  });
  expect(selectSplatFixtureOnCpu([20, 20, 20], SPHERE_RADIUS_METERS)).toMatchObject({
    count: 0,
    invalidCount: 2
  });
});

test('resident selection refuses absent inputs, unsupported row counts, scale and sphere definitions', async () => {
  const run = (input: unknown, region: unknown = sphere) =>
    runCatalogResidentSplatSelection(
      {device},
      input as CatalogResidentSplatScene,
      region as CatalogSplatSphere
    );
  await expect(run(undefined)).rejects.toThrow(/^splat-select-sphere scene must be given/);
  await expect(run(scene, null)).rejects.toThrow(/^splat-select-sphere sphere must be given/);
  for (const rowCount of [0, 1.5, MAXIMUM_CATALOG_SPLAT_ROWS + 1]) {
    await expect(run({...scene, rowCount})).rejects.toThrow(
      /^splat-select-sphere scene\.rowCount must be an integer in \[1, 4096\]/
    );
  }
  for (const metersPerUnit of [undefined, 0, -1, Infinity]) {
    await expect(run({...scene, metersPerUnit})).rejects.toThrow(
      /^splat-select-sphere scene\.metersPerUnit must be finite and greater than 0/
    );
  }
  await expect(run({...scene, metersPerUnit: Number.MAX_VALUE})).rejects.toThrow(
    /^splat-select-sphere scene\.metersPerUnit must keep.*finite in meters/
  );
  await expect(run(scene, {...sphere, center: [0, 1]})).rejects.toThrow(
    /^splat-select-sphere sphere\.center must have exactly 3/
  );
  await expect(run(scene, {...sphere, center: [0, 1, Number.MAX_VALUE]})).rejects.toThrow(
    /^splat-select-sphere sphere\.center\[2\] must be a finite number/
  );
  for (const radiusMeters of [-1, 0, Infinity]) {
    await expect(run(scene, {...sphere, radiusMeters})).rejects.toThrow(
      /^splat-select-sphere sphere\.radiusMeters must be finite and greater than 0/
    );
  }
  for (const radiusMeters of [Number.MIN_VALUE, Number.MAX_VALUE]) {
    await expect(run(scene, {...sphere, radiusMeters})).rejects.toThrow(
      /^splat-select-sphere sphere\.radiusMeters \/ scene\.metersPerUnit must be a finite number/
    );
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

test('resident selection refuses absent, foreign, destroyed, non-storage and short scene columns', async () => {
  const run = (columns: object) =>
    runCatalogResidentSplatSelection({device}, {...scene, ...columns}, sphere);
  for (const name of ['positions', 'scales', 'rotations', 'opacities', 'sourceIds']) {
    await expect(run({[name]: undefined})).rejects.toThrow(
      `splat-select-sphere scene.${name} must be given as a luma.gl Buffer`
    );
  }
  await expect(
    run({positions: {device, usage: Buffer.STORAGE, byteLength: 12, destroyed: false}})
  ).rejects.toThrow('splat-select-sphere scene.positions must be given as a luma.gl Buffer');
  await expect(run({positions: makeBuffer(12, {device: {} as Device})})).rejects.toThrow(
    'splat-select-sphere scene.positions must be a live buffer on context.device'
  );
  await expect(run({positions: makeBuffer(12, {destroyed: true})})).rejects.toThrow(
    'splat-select-sphere scene.positions must be a live buffer on context.device'
  );
  await expect(run({rotations: makeBuffer(16, {usage: Buffer.VERTEX})})).rejects.toThrow(
    'splat-select-sphere scene.rotations must have STORAGE usage'
  );
  await expect(run({scales: makeBuffer(8)})).rejects.toThrow(
    'splat-select-sphere scene.scales must contain at least 12 packed bytes for scene.rowCount'
  );
  await expect(run({mask: makeBuffer(0)})).rejects.toThrow(
    'splat-select-sphere scene.mask must contain at least 4 packed bytes for scene.rowCount'
  );
  await expect(run({rowCount: 12, positions: makeBuffer(144)})).rejects.toThrow(
    'splat-select-sphere scene.positions needs 144 bytes in one binding (limit 128)'
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

test('catalog runner refuses explicitly geographic scene columns before upload', async () => {
  const {table} = makeSplatFixtureTable();
  await expect(
    runCatalogOperationAsync(
      SPLAT_SELECTION_BINDING,
      {center: [180, 0, 0], radiusMeters: 1, metersPerUnit: SCENE_METERS_PER_UNIT},
      {
        scene: {
          type: 'table',
          table: {
            ...table,
            coordinateSystem: 'EPSG:4326',
            columns: {
              ...table.columns,
              x: [-180, ...table.columns['x'].slice(1)],
              y: [0, ...table.columns['y'].slice(1)],
              z: [0, ...table.columns['z'].slice(1)]
            }
          }
        }
      },
      {device}
    )
  ).rejects.toThrow(
    /^splat-select-sphere scene\.table\.coordinateSystem must be planar or omitted/
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

test('a serialized geographic scene is still refused after workflow table decoding', async () => {
  const {table} = makeSplatFixtureTable();
  const text = serializeCatalogTableInput({
    type: 'table',
    table: {
      ...table,
      coordinateSystem: 'EPSG:4326',
      columns: {
        ...table.columns,
        x: [0.001, ...table.columns['x'].slice(1)],
        y: [0, ...table.columns['y'].slice(1)],
        z: [0, ...table.columns['z'].slice(1)]
      }
    }
  });
  const source = makeWorkflowTableSourceOperation();
  const {outputs} = await source.run(
    {
      device: null,
      engine: 'auto',
      host: makeFixtureHost(),
      signal: new AbortController().signal,
      workflowId: 'splat-selection',
      stepId: 'scene'
    },
    {},
    source.normalizeParameters({text})
  );
  const decoded = outputs['data'];
  expect(decoded.table.coordinateSystem).toBe('EPSG:4326');
  await expect(
    runCatalogOperationAsync(
      SPLAT_SELECTION_BINDING,
      {center: [0, 0, 0], radiusMeters: 1, metersPerUnit: 1},
      {scene: getWorkflowCatalogInput(decoded, MAXIMUM_CATALOG_SPLAT_ROWS)},
      {device}
    )
  ).rejects.toThrow(
    /^splat-select-sphere scene\.table\.coordinateSystem must be planar or omitted/
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

test('scalar table decoding preserves planar declarations and leaves omitted ones absent', () => {
  const input = makeSplatFixtureTable();
  const planar = serializeCatalogTableInput({
    ...input,
    table: {...input.table, coordinateSystem: 'planar'}
  });
  expect(parseCatalogTableInput(planar, MAXIMUM_CATALOG_SPLAT_ROWS).table.coordinateSystem).toBe(
    'planar'
  );
  const omitted = parseCatalogTableInput(
    serializeCatalogTableInput(input),
    MAXIMUM_CATALOG_SPLAT_ROWS
  );
  expect(Object.hasOwn(omitted.table, 'coordinateSystem')).toBe(false);
});

test.each([
  'EPSG:3857',
  4326,
  null
])('scalar table decoding refuses coordinateSystem %j', coordinateSystem => {
  const input = makeSplatFixtureTable();
  const text = JSON.stringify({...input, table: {...input.table, coordinateSystem}});
  expect(() => parseCatalogTableInput(text, MAXIMUM_CATALOG_SPLAT_ROWS)).toThrow(
    "catalog-table-input table.coordinateSystem must be 'planar', 'EPSG:4326', or omitted"
  );
});

test('zero-radius catalog queries reject a scene with a distinct subnormal centre', async () => {
  const centerOffset = Math.fround(2 ** -140);
  expect(centerOffset).toBeGreaterThan(0);
  const {table} = makeSplatFixtureTable();
  await expect(
    runCatalogOperationAsync(
      SPLAT_SELECTION_BINDING,
      {center: [0, 0, 0], radiusMeters: 0, metersPerUnit: SCENE_METERS_PER_UNIT},
      {
        scene: {
          type: 'table',
          table: {
            ...table,
            columns: {
              ...table.columns,
              x: [centerOffset, ...table.columns['x'].slice(1)],
              y: [0, ...table.columns['y'].slice(1)],
              z: [0, ...table.columns['z'].slice(1)]
            }
          }
        }
      },
      {device}
    )
  ).rejects.toThrow(/^splat-select-sphere: radiusMeters must be nonzero/);
  expect(createBuffer).not.toHaveBeenCalled();
});

test('table ingress names absent or malformed columns and will neither wrap nor round IDs', async () => {
  const run = (input: ReturnType<typeof makeSplatFixtureTable>) =>
    SPLAT_SELECTION_BINDING.runDataGpu!({device}, {scene: input}, {...sphere, metersPerUnit: 2.5});
  const {table} = makeSplatFixtureTable();
  const {rotation_w: _rotation, ...columns} = table.columns;
  const {rotation_w: _rotationType, ...columnTypes} = table.columnTypes;
  await expect(run({type: 'table', table: {...table, columns, columnTypes}})).rejects.toThrow(
    'splat-select-sphere scene.columns.rotation_w must be a numeric column with scene.rowCount values'
  );
  await expect(
    run({type: 'table', table: {...table, columns: {...table.columns, x: [1]}}})
  ).rejects.toThrow('splat-select-sphere table.columns.x length must equal table.rowCount');
  for (const [name, value] of [
    ['source_id', 0x100000000],
    ['mask', 0.5]
  ] as const) {
    const values = [value, ...table.columns[name].slice(1)];
    await expect(
      run({type: 'table', table: {...table, columns: {...table.columns, [name]: values}}})
    ).rejects.toThrow(`splat-select-sphere scene.columns.${name}[0] must be an integer`);
  }
  await expect(SPLAT_SELECTION_BINDING.runDataGpu!({device}, {}, {})).rejects.toThrow(
    'splat-select-sphere scene must be a geometry-free table'
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

test('an already aborted request skips validation and allocation on both routes', async () => {
  const reason = new Error('Superseded');
  const context = {device, signal: AbortSignal.abort(reason)};
  await expect(runCatalogResidentSplatSelection(context, scene, sphere)).rejects.toBe(reason);
  await expect(SPLAT_SELECTION_BINDING.runDataGpu!(context, {}, {})).rejects.toBe(reason);
  expect(createBuffer).not.toHaveBeenCalled();
});
