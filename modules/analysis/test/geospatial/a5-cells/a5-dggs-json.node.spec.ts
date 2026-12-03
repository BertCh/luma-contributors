// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  createA5DGGSJSON,
  createOGCHealpixDGGSJSON,
  getWGS84AuthalicLatitude,
  type A5DGGSJSONProps,
  type OGCHealpixDGGSJSONProps
} from '../../../src/geospatial-analysis/a5-cells/index';
import {
  NORTH_FACE,
  packA5Keys,
  PHANTOM_RESOLUTION_ONE_KEY,
  RESOLUTION_ONE_KEY
} from './a5-reference';

const FIRST_CHILD = 0x0100000000000000n;
const SECOND_CHILD = 0x0500000000000000n;
const FIFTH_CHILD = 0x1100000000000000n;
const A5_PROPS: A5DGGSJSONProps = {
  dggrs: 'https://example.com/dggrs/a5-0.8',
  ancestor: NORTH_FACE,
  ancestorResolution: 0,
  resolution: 1,
  cells: [FIFTH_CHILD, SECOND_CHILD],
  properties: {count: {title: 'Row count', unit: '1', values: [8, 3]}}
};

it('preserves OGC missing-value nulls in native five-child order', () => {
  const document = createA5DGGSJSON(A5_PROPS);
  expect(document.dggrs).toBe(A5_PROPS.dggrs);
  expect(document.zoneId).toBe('200000000000000');
  expect(document.depths).toEqual([1]);
  expect(document.schema.properties['count']).toEqual({
    type: ['number', 'null'],
    title: 'Row count',
    'x-ogc-unit': '1'
  });
  expect(document.values['count']).toEqual([
    {depth: 1, shape: {count: 5, subZones: 5}, data: [null, 3, null, null, 8]}
  ]);
  // The published outer data item rule is type: number, nullable: true. Draft 2020-12
  // applies the number type to each item even though 24F calls for null in these slots.
  const data = JSON.parse(JSON.stringify(document.values['count'][0].data)) as unknown[];
  expect(data.filter(value => typeof value !== 'number')).toEqual([null, null, null]);
});

it('satisfies the published numeric item constraint for a fully populated A5 packet', () => {
  const document = createA5DGGSJSON({
    ...A5_PROPS,
    cells: [FIFTH_CHILD, 0x0d00000000000000n, 0x0900000000000000n, SECOND_CHILD, FIRST_CHILD],
    properties: {count: {values: [5, 4, 3, 2, 1]}}
  });
  const data = document.values['count'][0].data;
  expect(data).toEqual([1, 2, 3, 4, 5]);
  expect(data.every(value => typeof value === 'number' && Number.isFinite(value))).toBe(true);
});

it('rejects the resolution-one reserved bit even for a depth-zero ancestor', () => {
  const props = {...A5_PROPS, ancestorResolution: 1, cells: [], properties: {}};
  expect(createA5DGGSJSON({...props, ancestor: RESOLUTION_ONE_KEY}).zoneId).toBe('100000000000000');
  expect(() => createA5DGGSJSON({...props, ancestor: PHANTOM_RESOLUTION_ONE_KEY})).toThrow(
    /^createA5DGGSJSON ancestor must be a native A5 key/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, cells: [PHANTOM_RESOLUTION_ONE_KEY]})).toThrow(
    /^createA5DGGSJSON cells\[0\] must belong to zoneId/
  );
});

it('emits an escaped DGGRS URI and refuses malformed percent encodings', () => {
  expect(createA5DGGSJSON({...A5_PROPS, dggrs: 'https://example.com/a b'}).dggrs).toBe(
    'https://example.com/a%20b'
  );
  expect(createA5DGGSJSON({...A5_PROPS, dggrs: 'https://[::1]/a'}).dggrs).toBe('https://[::1]/a');
  expect(() => createA5DGGSJSON({...A5_PROPS, dggrs: 'https://example.com/a%zz'})).toThrow(
    /^createA5DGGSJSON dggrs must serialize as a URI/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, dggrs: 'https://example.com/[a]'})).toThrow(
    /^createA5DGGSJSON dggrs must serialize as a URI/
  );
});

it('reads complete little-endian key words at a byte offset, preserves low bits and ignores tail capacity', () => {
  const ancestor = 0xa000000480000008n;
  const words = packA5Keys([0xa00000048000000en, 0xa000000480000002n, 0xffffffffffffffffn]);
  const bytes = new Uint8Array(words.byteLength + 3);
  const keyView = bytes.subarray(3);
  keyView.set(new Uint8Array(words.buffer));
  const props: A5DGGSJSONProps = {
    ...A5_PROPS,
    ancestor,
    ancestorResolution: 28,
    resolution: 29,
    cells: {
      cells: keyView,
      status: {count: new Uint32Array([2]), requiredCount: 2, overflow: 0, complete: 1}
    },
    properties: {count: {values: [8, 3, 400]}, high: {values: [Infinity, 0]}}
  };
  const document = createA5DGGSJSON(props);
  expect(document.zoneId).toBe('a000000480000008');
  expect(document.values['count'][0].data).toEqual([3, null, null, 8]);
  expect(document.values['high'][0].data).toEqual([0, null, null, null]);
  for (const status of [
    {count: 2, requiredCount: 3, overflow: 1, complete: 0},
    {count: 2, requiredCount: 2, overflow: 0, complete: 0},
    {count: 2, requiredCount: 3, overflow: 0, complete: 1},
    {count: 2, requiredCount: 2, overflow: 0, complete: 1, candidateOverflow: 1}
  ]) {
    expect(() => createA5DGGSJSON({...props, cells: {cells: keyView, status}})).toThrow(
      /^createA5DGGSJSON cells.status must describe a complete, nonoverflowing table/
    );
  }
});

it('refuses a wrong DGGRS URI, malformed ancestor, excessive expansion, duplicate and foreign cells', () => {
  expect(() => createA5DGGSJSON({...A5_PROPS, dggrs: 'local-name'})).toThrow(
    /^createA5DGGSJSON dggrs must be an absolute URI/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, ancestor: 0n})).toThrow(
    /^createA5DGGSJSON ancestor must be a native A5 key/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, resolution: 10})).toThrow(
    /^createA5DGGSJSON sub-zone count must be an integer in \[1, 1048576\]/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, cells: [FIRST_CHILD, FIRST_CHILD]})).toThrow(
    /^createA5DGGSJSON cells\[1\] duplicates a sub-zone/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, cells: [0x1500000000000000n]})).toThrow(
    /^createA5DGGSJSON cells\[0\] must belong to zoneId/
  );
  expect(() => createA5DGGSJSON({...A5_PROPS, properties: {count: {values: [7]}}})).toThrow(
    /^createA5DGGSJSON properties.count.values must have 2 values/
  );
  expect(() =>
    createA5DGGSJSON({...A5_PROPS, properties: {count: {values: new Uint8Array(8)}}})
  ).toThrow(/^createA5DGGSJSON properties.count.values must be decoded numeric elements/);
});

const HEALPIX_PROPS: OGCHealpixDGGSJSONProps = {
  latitudeModel: 'WGS84-authalic',
  ancestor: 0n,
  ancestorOrder: 0,
  order: 2,
  cells: Array.from({length: 16}, (_, index) => BigInt(index)),
  properties: {value: {values: Array.from({length: 16}, (_, index) => index)}}
};

it('remaps Morton keys to the Annex B.8 order through four scanlines', () => {
  const document = createOGCHealpixDGGSJSON(HEALPIX_PROPS);
  expect(document.dggrs).toBe('https://www.opengis.net/def/dggrs/OGC/1.0/HEALPix');
  expect(document.zoneId).toBe('A2-0');
  expect(document.values['value']).toEqual([
    {
      depth: 2,
      shape: {count: 16, subZones: 16},
      // Relative x advances northeast along a row. Morton y decreases one step between rows.
      data: [10, 11, 14, 15, 8, 9, 12, 13, 2, 3, 6, 7, 0, 1, 4, 5]
    }
  ]);
});

it('formats a non-root HEALPix zone, strips UNIQ and rejects nonauthalic exports', () => {
  const document = createOGCHealpixDGGSJSON({
    ...HEALPIX_PROPS,
    ancestor: 10n,
    ancestorOrder: 1,
    scheme: 'uniq',
    // Face 2 (westernmost north rhombus), Morton child 2 (first in scanline order).
    cells: [107n, 104n],
    properties: {value: {values: [7, 2]}}
  });
  expect(document.zoneId).toBe('B0-0');
  expect(document.values['value'][0].data).toEqual([null, 7, 2, null]);
  expect(() =>
    createOGCHealpixDGGSJSON({
      ...HEALPIX_PROPS,
      latitudeModel: 'sphere' as 'WGS84-authalic'
    })
  ).toThrow(/^createOGCHealpixDGGSJSON latitudeModel must be 'WGS84-authalic'/);
  expect(() => createOGCHealpixDGGSJSON({...HEALPIX_PROPS, order: 27})).toThrow(
    /^createOGCHealpixDGGSJSON order must be an integer in \[0, 26\]/
  );
  expect(() => createOGCHealpixDGGSJSON({...HEALPIX_PROPS, cells: [16n]})).toThrow(
    /^createOGCHealpixDGGSJSON cells\[0\] must belong to zoneId/
  );
});

it('uses the projected root numbering and keeps fine-level cell identifiers exact', () => {
  // Within each DGGAL latitude band root columns run west to east. On the equator the
  // rhombus straddling the antimeridian is A4. In both polar bands the −135° rhombus comes first.
  const zoneIds = [
    'A2-0',
    'A3-0',
    'A0-0',
    'A1-0',
    'A6-0',
    'A7-0',
    'A4-0',
    'A5-0',
    'AA-0',
    'AB-0',
    'A8-0',
    'A9-0'
  ];
  for (const [face, zoneId] of zoneIds.entries()) {
    expect(
      createOGCHealpixDGGSJSON({
        ...HEALPIX_PROPS,
        ancestor: BigInt(face),
        order: 0,
        cells: [],
        properties: {}
      }).zoneId
    ).toBe(zoneId);
  }
  const ancestor = (11n << 50n) + 2n;
  const document = createOGCHealpixDGGSJSON({
    ...HEALPIX_PROPS,
    ancestor,
    ancestorOrder: 25,
    order: 26,
    cells: [(ancestor << 2n) + 2n, (ancestor << 2n) + 1n],
    properties: {value: {values: [12, 3]}}
  });
  expect(document.zoneId).toBe('Z9-3FFFFFC000000');
  expect(document.values['value'][0].data).toEqual([12, null, null, 3]);
});

it('maps WGS84 geodetic latitude through the normalized ellipsoidal area', () => {
  expect(getWGS84AuthalicLatitude(0)).toBe(0);
  expect(getWGS84AuthalicLatitude(90)).toBe(90);
  expect(getWGS84AuthalicLatitude(-90)).toBe(-90);
  const latitude = getWGS84AuthalicLatitude(45);
  expect(latitude).toBeGreaterThan(44.87);
  expect(latitude).toBeLessThan(44.88);
  expect(getWGS84AuthalicLatitude(-45)).toBeCloseTo(-latitude, 12);
  expect(() => getWGS84AuthalicLatitude(NaN)).toThrow(
    /^getWGS84AuthalicLatitude latitude must be in \[-90, 90\]/
  );
});

it('preserves both near-polar authalic latitude complements', () => {
  const latitude = 89.9999995;
  const northComplement = 90 - getWGS84AuthalicLatitude(latitude);
  const southComplement = 90 + getWGS84AuthalicLatitude(-latitude);
  for (const complement of [northComplement, southComplement]) {
    expect(complement).toBeGreaterThan(4.99e-7);
    expect(complement).toBeLessThan(5.1e-7);
  }
});
