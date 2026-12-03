// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {prepareGeometryInput} from '../../../src/gpu-spatial-analysis/spatial-join/prepare-geometry-input';
import {
  getGPURasterMaskPolygonsParameterValues,
  materializeGPURasterMaskPolygonsGeoArrow,
  type GPURasterMaskPolygonsReadback
} from '../../../src/raster-analysis/mask-polygons/index';

function createReadback(): GPURasterMaskPolygonsReadback {
  return {
    positions: Float32Array.of(
      0,
      0,
      3,
      0,
      3,
      3,
      0,
      3,
      0,
      0, // shell
      1,
      1,
      1,
      2,
      2,
      2,
      2,
      1,
      1,
      1, // hole
      4,
      4,
      5,
      4,
      5,
      5,
      4,
      5,
      4,
      4, // second polygon
      NaN,
      NaN // unused tail
    ),
    polygonOffsets: Uint32Array.of(0, 2, 3, 0xffffffff),
    ringOffsets: Uint32Array.of(0, 5, 10, 15, 0xffffffff),
    count: 2,
    ringCount: 3,
    vertexCount: 15
  };
}

it('round-trips the live geometry through Arrow IPC and the native GeoArrow reader', () => {
  const readback = createReadback();
  const table = materializeGPURasterMaskPolygonsGeoArrow(readback, {localOrigin: [10, 20]});
  readback.positions.fill(0);
  readback.polygonOffsets.fill(0);
  readback.ringOffsets.fill(0);
  const decoded = arrow.tableFromIPC(arrow.tableToIPC(table));
  const field = decoded.schema.fields[0];
  const column = decoded.getChildAt(0)!;
  expect(field.metadata.get('ARROW:extension:name')).toBe('geoarrow.polygon');
  expect(column.length).toBe(2);
  const polygonData = column.data[0];
  const ringData = polygonData.children[0];
  const coordinateData = ringData.children[0];
  const scalarData = coordinateData.children[0];
  expect(polygonData.type.children[0].name).toBe('rings');
  expect(ringData.type.children[0].name).toBe('vertices');
  expect(coordinateData.type.children[0].name).toBe('xy');
  expect(scalarData.type).toMatchObject({precision: arrow.Precision.DOUBLE});
  expect(scalarData.values).toBeInstanceOf(Float64Array);
  expect(scalarData.values.byteLength).toBe(15 * 2 * 8);
  expect(polygonData.valueOffsets).toBeInstanceOf(Int32Array);
  expect(ringData.valueOffsets).toBeInstanceOf(Int32Array);

  const prepared = prepareGeometryInput(column, {field});
  expect([...prepared.geometry.positions.slice(0, 4)]).toEqual([10, 20, 13, 20]);
  expect([...(prepared.geometry.ringOffsets ?? [])]).toEqual([0, 5, 10, 15]);
  expect([...(prepared.geometry.polygonOffsets ?? [])]).toEqual([0, 2, 3]);
  expect([...prepared.sourceRows]).toEqual([0, 1]);
});

it('restores large origins in double precision and preserves local coordinates by default', () => {
  const readback = createReadback();
  readback.positions[2] = 0.1;
  const origin = [2 ** 30, -(2 ** 32)] as const;
  const values = (
    table: ReturnType<typeof materializeGPURasterMaskPolygonsGeoArrow>
  ): Float64Array => table.getChild('geometry')!.data[0].children[0].children[0].children[0].values;
  const local = values(materializeGPURasterMaskPolygonsGeoArrow(readback));
  const absolute = values(
    materializeGPURasterMaskPolygonsGeoArrow(readback, {localOrigin: origin})
  );
  expect(local[2]).toBe(Math.fround(0.1));
  expect(absolute[2]).toBe(origin[0] + Math.fround(0.1));
  expect(absolute[2]).toBeGreaterThan(absolute[0]);
});

it('refuses to restore an origin that collapses distinct edge endpoints', () => {
  const translation = 2 ** 53;
  const settings = {localOrigin: [translation, translation] as const};
  const packed = getGPURasterMaskPolygonsParameterValues(settings, {
    width: 1,
    height: 1,
    affine: [1, 0, translation, 0, 1, translation],
    pixelInterpretation: 'area'
  });
  expect(packed[10]).toBe(1);
  const readback = {
    positions: Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1, 0, 0),
    polygonOffsets: Uint32Array.of(0, 1),
    ringOffsets: Uint32Array.of(0, 5),
    count: 1,
    ringCount: 1,
    vertexCount: 5
  };
  expect(materializeGPURasterMaskPolygonsGeoArrow(readback).numRows).toBe(1);
  for (const localOrigin of [settings.localOrigin, [translation, 0] as const]) {
    expect(() => materializeGPURasterMaskPolygonsGeoArrow(readback, {localOrigin})).toThrow(
      /^materializeGPURasterMaskPolygonsGeoArrow localOrigin.*distinct edge endpoints/
    );
  }
});

it('materializes an empty column and refuses malformed live counts, offsets and rings', () => {
  const readback = createReadback();
  const empty = materializeGPURasterMaskPolygonsGeoArrow({
    ...readback,
    count: 0,
    ringCount: 0,
    vertexCount: 0
  });
  expect(empty.numRows).toBe(0);
  expect(() => materializeGPURasterMaskPolygonsGeoArrow({...readback, vertexCount: 20})).toThrow(
    /^materializeGPURasterMaskPolygonsGeoArrow vertexCount must be an integer/
  );
  expect(() =>
    materializeGPURasterMaskPolygonsGeoArrow({...readback, polygonOffsets: Uint32Array.of(0, 2, 2)})
  ).toThrow(
    /^materializeGPURasterMaskPolygonsGeoArrow polygonOffsets must start at zero and terminate at ringCount/
  );
  expect(() =>
    materializeGPURasterMaskPolygonsGeoArrow({
      ...readback,
      ringOffsets: Uint32Array.of(0, 3, 10, 15)
    })
  ).toThrow(/^materializeGPURasterMaskPolygonsGeoArrow ringOffsets must increase by at least four/);
  readback.positions[8] = 1;
  expect(() => materializeGPURasterMaskPolygonsGeoArrow(readback)).toThrow(
    /^materializeGPURasterMaskPolygonsGeoArrow positions must close each ring/
  );
});
