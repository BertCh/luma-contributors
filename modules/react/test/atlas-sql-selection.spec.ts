// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer} from '@luma.gl/core/api';
import {createResidentInterpolationSession} from '../src/workspace/resident-interpolation';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUSQLContext} from '@luma.gl/graph/gpu-sql';
import {PartitionedTableScan} from '@luma-contributors/analysis/geospatial-analysis';
import {expect, it, vi} from 'vitest';
import {
  FIXTURE_QUERY,
  makePartitionedFixture
} from '../../analysis/test/gpu-dataframe/partitioned-table/partitioned-table-reference';
import {createMapRangeSession} from '../src/workspace/gpu-filter';
import {createDataframeSession} from '../src/dataframe/session';

it('shares a filtered Parquet scan across SQL, brushes, profiles and paged inspection', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident SQL requires WebGPU.');
  const fixture = await makePartitionedFixture();
  try {
    // After file and row pruning the values are 4, null, -2, 8, 16, 0, 0.5.
    const upload = await new PartitionedTableScan({
      source: fixture.source,
      columns: {measurement: 'float32'},
      query: FIXTURE_QUERY
    }).upload(device);
    const {rowCount, dataFrame} = upload;
    const owners: {destroy(): void}[] = [upload];
    try {
      expect(rowCount).toBe(7);
      expect(dataFrame.table.batches.length).toBeGreaterThan(1);
      const catalog = new GPUSQLContext({active: dataFrame});
      const selectionQuery = catalog.query(
        'SELECT measurement FROM active WHERE measurement >= :minimum',
        {parameters: {minimum: 0}}
      );
      const sql = await createMapRangeSession(device, {
        selectionQuery,
        selectionField: 'measurement',
        rowCount
      });
      owners.push(sql);
      const brushed = await createMapRangeSession(device, {
        selectionQuery,
        selectionField: 'measurement',
        values: [1, 2, 3, 4, 5, 6, 7],
        rows: [5, 8, 10, 5, 9, 40, 51]
      });
      owners.push(brushed);
      const values = device.createBuffer({
        usage: Buffer.STORAGE,
        data: new Float32Array([1, 2, 3, 4, 5, 6, 7])
      });
      owners.push(values);
      const profile = await createDataframeSession(device, {
        selectionQuery,
        selectionField: 'measurement',
        rowCount,
        columnCount: 1
      });
      owners.push(profile);
      const timed = await createDataframeSession(device, {
        selectionQuery,
        selectionField: 'measurement',
        rowCount,
        columnCount: 1,
        masked: true,
        timeWindow: true
      });
      owners.push(timed);
      const table = new arrow.Table({
        shape: arrow.vectorFromArray(
          [[0, 0], [1, 0], [2, 0], [3, 0], null, [5, 0], [6, 0]],
          new arrow.FixedSizeList(2, new arrow.Field('xy', new arrow.Float64(), false))
        ),
        value: arrow.makeVector(new Float32Array([1, 2, 3, 4, 5, 6, 7]))
      });
      table.schema.fields[0].metadata.set('ARROW:extension:name', 'geoarrow.point');
      const surface = await createResidentInterpolationSession(device, {
        selectionQuery,
        selectionField: 'measurement',
        table,
        valueColumn: 'value',
        width: 1,
        height: 1,
        bounds: [2.5, -0.5, 3.5, 0.5]
      });
      owners.push(surface);
      const submit = vi.spyOn(device, 'submit');
      const encoder = device.createCommandEncoder();
      const first = sql.encode(encoder, {});
      const countRead = vi.spyOn(first.count, 'readAsync');
      const rowRead = vi.spyOn(first.rows, 'readAsync');
      const maskRead = vi.spyOn(first.mask, 'readAsync');
      const combined = timed.encode(encoder, {
        columns: [values],
        parameters: {minimum: 1},
        mask: first.mask,
        timestamps: values,
        window: [2, 7]
      });
      const predicted = surface.encode(encoder, {
        settings: {searchRadius: 10, minimumNeighborCount: 1},
        range: {parameters: {minimum: 8}}
      });
      expect(submit).not.toHaveBeenCalled();
      device.submit(encoder.finish());
      expect(submit).toHaveBeenCalledOnce();
      expect(countRead).not.toHaveBeenCalled();
      expect(rowRead).not.toHaveBeenCalled();
      expect(maskRead).not.toHaveBeenCalled();
      // SQL keeps rows 3 and 4. Null geometry excludes row 4 before IDW.
      expect(await predicted.selection!.readRows()).toEqual(new Uint32Array([3]));
      const prediction = await predicted.values.readAsync(0, 4);
      expect(new DataView(prediction.buffer, prediction.byteOffset).getFloat32(0, true)).toBe(4);
      expect(await combined.readProfile(0)).toMatchObject({count: 2, sum: 9});
      expect(await combined.selection!.readPage(0, 1)).toEqual(new Uint32Array([3]));
      expect(await Promise.all([first.readCount(), first.readPage(1, 2)])).toEqual([
        5,
        new Uint32Array([3, 4])
      ]);
      expect(rowRead).toHaveBeenCalledWith(4, 8);
      expect(await first.readPage(4, 8)).toEqual(new Uint32Array([6]));
      expect(rowRead).toHaveBeenCalledWith(16, 4);
      expect(countRead).toHaveBeenCalledOnce();
      expect(await first.readPage(5, 10)).toHaveLength(0);
      await expect(first.readPage(-1, 1)).rejects.toThrow(RangeError);
      await expect(first.readPage(0, 1, AbortSignal.abort())).rejects.toMatchObject({
        name: 'AbortError'
      });
      const next = sql.run({parameters: {minimum: 8}});
      expect(next.rows).toBe(first.rows);
      await expect(first.readPage(0, 1)).rejects.toThrow(/changed/);
      expect(await next.readRows()).toEqual(new Uint32Array([3, 4]));
      expect(await sql.run({parameters: {minimum: 100}}).readRows()).toHaveLength(0);
      expect(await brushed.run({maximum: 4, parameters: {minimum: 1}}).readRows()).toEqual(
        new Uint32Array([5, 5])
      );
      const summary = profile.run({columns: [values], parameters: {minimum: 4}});
      expect(summary.selectionMask).toBeDefined();
      expect(summary.selection).toBeUndefined();
      expect(await summary.readProfile(0)).toMatchObject({count: 3, sum: 10});
      expect(maskRead).not.toHaveBeenCalled();
      expect(fixture.queries).toHaveLength(1);
      await expect(createMapRangeSession(device, {selectionQuery, rowCount: 8})).rejects.toThrow(
        /one input row/
      );
      await expect(
        createMapRangeSession(device, {
          selectionQuery: catalog.query('SELECT measurement FROM active LIMIT 2'),
          rowCount
        })
      ).rejects.toThrow(/source-aligned/);
    } finally {
      vi.restoreAllMocks();
      for (const owner of owners.reverse()) owner.destroy();
    }
  } finally {
    await fixture.source.close();
  }
}, 60000);
