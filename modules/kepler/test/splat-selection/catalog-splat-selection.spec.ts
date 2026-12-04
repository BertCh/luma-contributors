// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatSelectionParameterValues,
  GPUSplatSelection
} from '@luma-contributors/analysis/splat-analysis';
import {expect, test, vi} from 'vitest';
import {prepareAnalysisResultPublication} from '../../../../examples/deck/kepler-compute/src/analysis-result-publication';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {runCatalogOperationAsync} from '../../src/analysis/catalog-bindings';
import type {CatalogOutputTable} from '../../src/analysis/catalog-geojson';
import {CatalogGpuSession, withCatalogGpuSession} from '../../src/analysis/catalog-gpu-session';
import {
  runCatalogResidentSplatSelection,
  SPLAT_SELECTION_BINDING,
  type CatalogResidentSplatScene
} from '../../src/analysis/catalog-splat-selection/index';
import {
  makeSplatFixtureTable,
  SCENE_METERS_PER_UNIT,
  selectSplatFixtureOnCpu,
  SPHERE_CENTER,
  SPHERE_RADIUS_METERS,
  SPLAT_FIXTURE
} from './splat-selection-reference';

const FIXTURE_COLUMNS = {
  positions: new Float32Array(SPLAT_FIXTURE.flatMap(gaussian => gaussian.position)),
  scales: new Float32Array(SPLAT_FIXTURE.flatMap(gaussian => gaussian.scales)),
  rotations: new Float32Array(SPLAT_FIXTURE.flatMap(gaussian => gaussian.rotation)),
  opacities: new Float32Array(SPLAT_FIXTURE.map(gaussian => gaussian.opacity)),
  sourceIds: new Uint32Array(SPLAT_FIXTURE.map(gaussian => gaussian.sourceId)),
  mask: new Uint32Array(SPLAT_FIXTURE.map(gaussian => gaussian.mask))
};

const SPHERE = {center: SPHERE_CENTER, radiusMeters: SPHERE_RADIUS_METERS};

function expectPublishedStatus(status: CatalogOutputTable, count: number, invalidCount: number) {
  const {table, analysisResult} = prepareAnalysisResultPublication(status);
  expect(analysisResult.destination).toBe('report');
  expect(table.numRows).toBe(1);
  expect(table.getChild('row_count')?.get(0)).toBe(SPLAT_FIXTURE.length);
  expect(table.getChild('count')?.get(0)).toBe(count);
  expect(table.getChild('invalid_count')?.get(0)).toBe(invalidCount);
  expect(table.getChild('meters_per_unit')?.get(0)).toBe(SCENE_METERS_PER_UNIT);
}

function makeGate() {
  let release!: () => void;
  const promise = new Promise<void>(resolve => {
    release = resolve;
  });
  return {promise, release};
}

async function withResidentScene(
  device: Device,
  run: (scene: CatalogResidentSplatScene, buffers: readonly Buffer[]) => Promise<void>
) {
  const buffers: Buffer[] = [];
  const upload = (data: Float32Array | Uint32Array) => {
    // Resident input columns need no readback or update usage.
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE});
    buffers.push(buffer);
    return buffer;
  };
  try {
    await run(
      {
        rowCount: SPLAT_FIXTURE.length,
        metersPerUnit: SCENE_METERS_PER_UNIT,
        positions: upload(FIXTURE_COLUMNS.positions),
        scales: upload(FIXTURE_COLUMNS.scales),
        rotations: upload(FIXTURE_COLUMNS.rotations),
        opacities: upload(FIXTURE_COLUMNS.opacities),
        sourceIds: upload(FIXTURE_COLUMNS.sourceIds),
        mask: upload(FIXTURE_COLUMNS.mask)
      },
      buffers
    );
  } finally {
    buffers.forEach(buffer => buffer.destroy());
  }
}

function runDirectSelection(device: Device) {
  return withCatalogGpuSession(device, 'direct-splat-selection', async session => {
    const rowCount = SPLAT_FIXTURE.length;
    const scene = {
      positions: session.input('positions', FIXTURE_COLUMNS.positions, 'float32x3'),
      scales: session.input('scales', FIXTURE_COLUMNS.scales, 'float32x3'),
      rotations: session.input('rotations', FIXTURE_COLUMNS.rotations, 'float32x4'),
      opacities: session.input('opacities', FIXTURE_COLUMNS.opacities, 'float32'),
      mask: session.input('mask', FIXTURE_COLUMNS.mask, 'uint32')
    };
    const criteria = {sphere: true};
    const parameters = session.input(
      'sphere',
      getGPUSplatSelectionParameterValues(criteria, {
        // Five metres at 2.5 metres per scene unit is exactly two scene units.
        sphere: {center: SPHERE_CENTER, radius: 2}
      }),
      'uint32'
    );
    const selection = session.output('selection', 'uint32', rowCount);
    const keptCount = session.output('kept-count', 'uint32', 1);
    const invalidCount = session.output('invalid-count', 'uint32', 1);
    session.graph.add(
      new GPUSplatSelection({
        scene,
        criteria,
        parameters,
        output: {
          mask: selection.view,
          status: {keptCount: keptCount.view, invalidCount: invalidCount.view}
        }
      })
    );
    session.run();
    return {
      mask: Array.from(await session.readUint32(selection)),
      count: await session.readScalar(keptCount),
      invalidCount: await session.readScalar(invalidCount)
    };
  });
}

test('resident and catalog selection publish direct GPU identities, counts, validity and coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const expected = selectSplatFixtureOnCpu(SPHERE_CENTER, SPHERE_RADIUS_METERS);
  const direct = await runDirectSelection(device);
  expect(direct).toEqual({
    mask: expected.mask,
    count: expected.count,
    invalidCount: expected.invalidCount
  });
  const directRows = direct.mask.flatMap((selected, row) => (selected ? [row] : []));

  await withResidentScene(device, async (scene, buffers) => {
    const result = await runCatalogResidentSplatSelection({device}, scene, SPHERE);
    expect(result.engine).toBe('gpu');
    expect(result.dispatchedContributors).toEqual(['GPUSplatSelection']);
    const [selected, status] = result.tables;
    expect(selected.geometryColumn).toBeUndefined();
    expect(selected.rowCount).toBe(direct.count);
    expect(selected.columns['source_row']).toEqual(directRows);
    expect(selected.columns['source_id']).toEqual([4294967294, 0, null]);
    expect(selected.columns['validity']).toEqual(directRows.map(row => direct.mask[row]));
    for (const [axis, name] of ['x', 'y', 'z'].entries()) {
      const coordinates = directRows.map(row => FIXTURE_COLUMNS.positions[row * 3 + axis]);
      expect(selected.columns[name]).toEqual(coordinates);
      expect(selected.columns[`${name}_meters`]).toEqual(
        coordinates.map(coordinate => coordinate * SCENE_METERS_PER_UNIT)
      );
    }
    expectPublishedStatus(status, direct.count, direct.invalidCount);
    expect(result.diagnostics).toMatchObject([{code: 'invalid-splat-rows', count: 2}]);
    const {table: arrow, analysisResult} = prepareAnalysisResultPublication(selected);
    expect(analysisResult.destination).toBe('report');
    expect(arrow.numRows).toBe(3);
    expect(Array.from(arrow.getChild('source_id')!)).toEqual([4294967294, 0, null]);
    expect(Array.from(arrow.getChild('z_meters')!)).toEqual([10, 5, 5]);
    expect(buffers.every(buffer => !buffer.destroyed)).toBe(true);

    const tableRoute = await runCatalogOperationAsync(
      SPLAT_SELECTION_BINDING,
      {...SPHERE, metersPerUnit: SCENE_METERS_PER_UNIT},
      {scene: makeSplatFixtureTable()},
      {device}
    );
    expect(tableRoute).toEqual(result);

    const {mask: _mask, ...unmaskedScene} = scene;
    const unmasked = await runCatalogResidentSplatSelection({device}, unmaskedScene, SPHERE);
    const expectedUnmasked = selectSplatFixtureOnCpu(SPHERE_CENTER, SPHERE_RADIUS_METERS, false);
    expect(unmasked.tables[0].columns['source_row']).toEqual(expectedUnmasked.rows);
    expect(unmasked.tables[0].columns['source_id']).toEqual([4294967294, 0, null, 63]);
    expectPublishedStatus(
      unmasked.tables[1],
      expectedUnmasked.count,
      expectedUnmasked.invalidCount
    );
  });
});

test('cancellation waits for the submitted fence before destroying run buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withResidentScene(device, async (scene, buffers) => {
    const cancellation = new AbortController();
    const reason = new Error('Superseded selection');
    const readbackEntered = makeGate();
    const completion = makeGate();
    const createFence = device.createFence.bind(device);
    const fence = vi.spyOn(device, 'createFence').mockImplementationOnce(() => {
      const actual = createFence();
      Object.defineProperty(actual, 'signaled', {
        value: Promise.all([actual.signaled, completion.promise]).then(() => undefined)
      });
      return actual;
    });
    const outputs = vi.spyOn(CatalogGpuSession.prototype, 'output');
    const intercept = vi
      .spyOn(CatalogGpuSession.prototype, 'readScalar')
      .mockImplementationOnce(async () => {
        cancellation.abort(reason);
        readbackEntered.release();
        return 0;
      });
    const execution = runCatalogResidentSplatSelection(
      {device, signal: cancellation.signal},
      scene,
      SPHERE
    );
    let settled = false;
    const settlement = execution.then(
      () => {
        settled = true;
      },
      () => {
        settled = true;
      }
    );
    try {
      const reachedReadback = await Promise.race([
        readbackEntered.promise.then(() => true),
        settlement.then(() => false)
      ]);
      expect(reachedReadback).toBe(true);
      // Let cancellation and disposal advance with the GPU completion gate still closed.
      await new Promise<void>(resolve => setTimeout(resolve, 0));
      const runBuffers = outputs.mock.results.flatMap(result =>
        result.type === 'return' ? [result.value.buffer] : []
      );
      expect(fence).toHaveBeenCalledOnce();
      expect(runBuffers.length).toBeGreaterThan(0);
      expect(runBuffers.every(buffer => !buffer.destroyed)).toBe(true);
      expect(settled).toBe(false);
      completion.release();
      await expect(execution).rejects.toBe(reason);
      expect(intercept).toHaveBeenCalledTimes(1);
      expect(runBuffers.every(buffer => buffer.destroyed)).toBe(true);
    } finally {
      completion.release();
      await settlement;
      intercept.mockRestore();
      outputs.mockRestore();
      fence.mockRestore();
    }
    expect(buffers.every(buffer => !buffer.destroyed)).toBe(true);
    const reused = await runCatalogResidentSplatSelection({device}, scene, SPHERE);
    expect(reused.tables[0].columns['source_row']).toEqual([1, 3, 6]);
  });
});

test('an empty selection publishes the exact calibration and counts in Arrow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withResidentScene(device, async scene => {
    const empty = await runCatalogResidentSplatSelection({device}, scene, {
      ...SPHERE,
      center: [20, 20, 20]
    });
    expect(empty.tables[0].rowCount).toBe(0);
    expect(empty.tables[0].columns['source_row']).toEqual([]);
    expectPublishedStatus(empty.tables[1], 0, 2);
  });
});
