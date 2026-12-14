// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {StrictMode, createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis} from '../src/core/analysis';
import {
  createResidentInterpolationSession,
  residentInterpolationPipeline,
  useResidentInterpolation
} from '../src/workspace/resident-interpolation';

const POINT = new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false));
const START = 1735689600000;
const GRID = {width: 5, height: 5, bounds: [0, 0, 5, 5]} as const;

function samples() {
  const rows = Array.from({length: 25}, (_, index) => index);
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [...rows.map(index => [0.5 + (index % 5), 4.5 - Math.floor(index / 5)]), [2.5, 2.5], null],
      POINT
    ),
    height: arrow.vectorFromArray([...rows.map(index => index % 5), 90, 100], new arrow.Float32()),
    observed: arrow.vectorFromArray(
      [...rows.map(index => START + index), START, START],
      new arrow.Float64()
    ),
    enabled: arrow.vectorFromArray([...rows.map(() => true), false, true], new arrow.Bool())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  return table;
}

async function readWord(buffer: Buffer) {
  const bytes = await buffer.readAsync(0, 4);
  return new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true);
}

async function readCenterSlope(buffer: Buffer) {
  const bytes = await buffer.readAsync(12 * 4, 4);
  return new DataView(bytes.buffer, bytes.byteOffset).getFloat32(0, true);
}

it('submits a brush, IDW and terrain together, preserving Arrow validity and GPU allocations', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident interpolation requires WebGPU.');
  const session = await createResidentInterpolationSession(device, {
    ...GRID,
    table: samples(),
    valueColumn: 'height',
    rangeColumn: 'observed',
    secondaryRangeColumn: 'height',
    maskColumn: 'enabled',
    terrain: true
  });
  const settings = {searchRadius: 10};
  try {
    const submit = vi.spyOn(device, 'submit');
    const initial = session.run({settings});
    expect(submit).toHaveBeenCalledOnce();
    expect(initial.terrain!.elevation).toBe(initial.values);
    expect(await readWord(initial.selection!.count)).toBe(25);
    expect(await readCenterSlope(initial.terrain!.slope)).toBeCloseTo(45, 2);
    const readMask = vi.spyOn(initial.selection!.mask, 'readAsync');
    const readPrediction = vi.spyOn(initial.values, 'readAsync');
    const encoder = device.createCommandEncoder();
    submit.mockClear();
    const brushed = session.encode(encoder, {
      settings: {...settings, power: 1},
      range: {minimum: START + 1, secondary: {maximum: 0}},
      terrain: {azimuthDegrees: 120}
    });
    expect(submit).not.toHaveBeenCalled();
    device.submit(encoder.finish());
    expect(initial.isCurrent()).toBe(false);
    expect(initial.terrain!.isCurrent()).toBe(false);
    expect(brushed.isCurrent()).toBe(true);
    expect(brushed.values).toBe(initial.values);
    expect(brushed.selection!.mask).toBe(initial.selection!.mask);
    expect(brushed.terrain!.slope).toBe(initial.terrain!.slope);
    expect(await readWord(brushed.selection!.count)).toBe(4);
    expect(await readCenterSlope(brushed.terrain!.slope)).toBeCloseTo(0, 3);
    expect(readMask).not.toHaveBeenCalled();
    expect(readPrediction).not.toHaveBeenCalled();

    expect(() => session.run({settings, range: {minimum: 1, maximum: 0}})).toThrow('ordered');
    expect(brushed.isCurrent()).toBe(false);
    const recovered = session.run({settings});
    expect(await readWord(recovered.selection!.count)).toBe(25);
    const release = recovered.retain();
    session.destroy();
    expect(recovered.isCurrent()).toBe(false);
    expect(await readCenterSlope(recovered.terrain!.slope)).toBeCloseTo(45, 2);
    expect(recovered.values.destroyed).toBe(false);
    expect(recovered.selection!.rows.destroyed).toBe(false);
    release();
    release();
    expect(recovered.terrain!.slope.destroyed).toBe(true);
    expect(recovered.values.destroyed).toBe(true);
    expect(recovered.selection!.rows.destroyed).toBe(true);
  } finally {
    vi.restoreAllMocks();
    session.destroy();
  }
}, 60000);

it('connects unmasked point observations to kriging and keeps variance and status on the device', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident interpolation requires WebGPU.');
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [
        [0.5, 0.5],
        [2.5, 0.5],
        [1.5, 1.5],
        [1.5, -0.5]
      ],
      POINT
    ),
    observation: arrow.vectorFromArray([2, 4, 8, 10], new arrow.Float64())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const setup = {
    table,
    valueColumn: 'observation',
    width: 3,
    height: 1,
    bounds: [0, 0, 3, 1],
    indexBounds: [0, -1, 3, 2],
    maximumNeighborCount: 4,
    method: 'kriging',
    diagnostics: true
  } as const;
  await expect(
    createResidentInterpolationSession(device, {
      ...setup,
      localOrigin: [1, 1],
      geographic: true
    })
  ).rejects.toThrow('unshifted');
  const session = await createResidentInterpolationSession(device, setup);
  try {
    const settings = {
      searchRadius: 5,
      variogram: {model: 'exponential', range: 2, sill: 1, nugget: 0}
    } as const;
    expect(() => session.run({settings: {searchRadius: 5}})).toThrow('variogram');
    const result = session.run({settings});
    if (!('variance' in result)) throw new Error('Expected a kriging raster.');
    expect(result.selection).toBeUndefined();
    expect(result.terrain).toBeUndefined();
    const bytes = await result.values.readAsync();
    const predictions = new Float32Array(bytes.buffer, bytes.byteOffset, 3);
    [2, 6, 4].forEach((value, index) => expect(predictions[index]).toBeCloseTo(value, 4));
    expect(await readWord(result.status!.invalidCount)).toBe(0);
    const updated = session.run({
      settings: {...settings, variogram: {...settings.variogram, sill: 2}}
    });
    expect(updated.values).toBe(result.values);
    expect(result.isCurrent()).toBe(false);
  } finally {
    session.destroy();
  }
}, 60000);

it('shares inline settings in Strict Mode, reuses the upload for brushes and retires replaced data', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident interpolation requires WebGPU.');
  const container = document.createElement('div');
  const root = createRoot(container);
  const create = vi.spyOn(residentInterpolationPipeline, 'create');
  const allocate = vi.spyOn(device, 'createBuffer');
  function uploads() {
    return allocate.mock.calls.filter(
      ([options]) => 'id' in options && options.id === 'point-positions'
    );
  }
  type SurfaceProps = {
    table: arrow.Table;
    minimum: number;
    exact: boolean;
    exactSecondary: boolean;
  };
  function Surface({table, minimum, exact, exactSecondary}: SurfaceProps) {
    const {result, error} = useResidentInterpolation(
      {
        table,
        ...GRID,
        valueColumn: 'height',
        maskColumn: 'enabled',
        rangeColumn: 'observed',
        secondaryRangeColumn: 'height'
      },
      {
        range: {minimum, exact, secondary: {minimum: 0, exact: exactSecondary}},
        settings: {searchRadius: 10}
      }
    );
    if (error) throw error;
    return result?.revision ?? null;
  }
  function render(table: arrow.Table, minimum: number, exact = false, exactSecondary = false) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(Surface, {table, minimum, exact, exactSecondary}),
            createElement(Surface, {table, minimum, exact, exactSecondary})
          )
        )
      )
    );
  }
  try {
    const table = samples();
    render(table, START);
    await vi.waitFor(() => expect(container.textContent).toBe('11'), {timeout: 20000});
    render(table, START);
    expect(container.textContent).toBe('11');
    render(table, START + 1);
    await vi.waitFor(() => expect(container.textContent).toBe('22'));
    render(table, START + 1, true);
    await vi.waitFor(() => expect(container.textContent).toBe('33'));
    render(table, START + 1, true, true);
    await vi.waitFor(() => expect(container.textContent).toBe('44'));
    expect(create).toHaveBeenCalledOnce();
    expect(uploads()).toHaveLength(1);
    render(samples(), START + 1);
    await vi.waitFor(() => expect(container.textContent).toBe('11'), {timeout: 20000});
    expect(create).toHaveBeenCalledTimes(2);
    expect(uploads()).toHaveLength(2);
  } finally {
    root.unmount();
    vi.restoreAllMocks();
  }
}, 60000);

it('brushes a Float32 Arrow field inclusively at a decimal setting', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident interpolation requires WebGPU.');
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [
        [0.5, 0.5],
        [1.5, 0.5]
      ],
      POINT
    ),
    measurement: arrow.vectorFromArray([0.7, 0.6], new arrow.Float32())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const session = await createResidentInterpolationSession(device, {
    table,
    valueColumn: 'measurement',
    rangeColumn: 'measurement',
    width: 2,
    height: 1,
    bounds: [0, 0, 2, 1]
  });
  try {
    const result = session.run({settings: {searchRadius: 3}, range: {minimum: 0.7}});
    expect(await result.selection!.readRows()).toEqual(Uint32Array.of(0));
  } finally {
    session.destroy();
  }
}, 60000);

it('keeps Arrow Calendar range columns exact in either slot while numeric controls still round', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident interpolation requires WebGPU.');
  const dates = [START, Math.fround(START)];
  const table = new arrow.Table({
    shape: arrow.vectorFromArray(
      [
        [0.5, 0.5],
        [1.5, 0.5]
      ],
      POINT
    ),
    height: arrow.vectorFromArray([3, 19], new arrow.Float32()),
    timestamp: arrow.vectorFromArray(dates, new arrow.TimestampMillisecond('UTC')),
    date: arrow.vectorFromArray(dates, new arrow.DateMillisecond()),
    numeric: arrow.vectorFromArray(dates, new arrow.Float64())
  });
  table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
  const bounds = {minimum: START, maximum: START};
  for (const column of ['timestamp', 'date']) {
    for (const calendarFirst of [true, false]) {
      const session = await createResidentInterpolationSession(device, {
        ...GRID,
        table,
        valueColumn: 'height',
        rangeColumn: calendarFirst ? column : 'numeric',
        secondaryRangeColumn: calendarFirst ? 'numeric' : column
      });
      try {
        const settings = {searchRadius: 10};
        // A free numeric range admits both rows, while the calendar range admits only START.
        const range = calendarFirst ? bounds : {secondary: bounds};
        expect(Array.from(await session.run({settings, range}).selection!.readRows())).toEqual([0]);
        const numericRange = calendarFirst ? {secondary: bounds} : bounds;
        expect(
          Array.from(await session.run({settings, range: numericRange}).selection!.readRows())
        ).toEqual([0, 1]);
      } finally {
        session.destroy();
      }
    }
  }
}, 60000);
