// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  createGPUComputationCaptures,
  serializeGPUComputationCaptures,
  deserializeGPUComputationCaptures,
  getGPUComputationRasterSamplePosition
} from '../../src/computation-record/index';
import {validateGPUComputationSidecars} from '../../src/computation-record/validate-computation-record';
import type {GPUComputationCaptureGeometry} from '../../src/computation-record/computation-record-types';
import {computationCapturesFixture, computationRecordFixture} from './computation-record-fixture';

test('UDF-04 binary capture codec preserves subarray boundaries and float bits in every category', () => {
  // IEEE-754 words: payload NaN, negative zero, 2. The guard words must not be serialized.
  const words = Uint32Array.of(99, 0x7fc12345, 0x80000000, 0x40000000, 99);
  const values = new Float32Array(words.buffer, 4, 3);
  const captures = structuredClone(computationCapturesFixture);
  const capture = {...captures.snapshots[0], components: 1, values};
  captures.snapshots = [capture];
  captures.stamps = [
    {...capture, id: 'stamp', elementType: 'u32', values: Uint32Array.of(0, 4294967295)}
  ];
  captures.replays = [
    {...capture, id: 'replay', elementType: 'i32', values: Int32Array.of(-2147483648, 2147483647)}
  ];
  const text = serializeGPUComputationCaptures(captures);
  // Little-endian bytes independently calculated from the three hexadecimal words.
  expect(JSON.parse(text).snapshots[0].values).toBe('b64:RSPBfwAAAIAAAABA');
  const restored = deserializeGPUComputationCaptures(text);
  const floats = restored.snapshots[0].values as Float32Array;
  expect(Array.from(new Uint32Array(floats.buffer, floats.byteOffset, floats.length))).toEqual([
    0x7fc12345, 0x80000000, 0x40000000
  ]);
  expect(Array.from(restored.stamps[0].values)).toEqual([0, 4294967295]);
  expect(Array.from(restored.replays[0].values)).toEqual([-2147483648, 2147483647]);
  const legacy = deserializeGPUComputationCaptures(JSON.stringify(computationCapturesFixture));
  expect(Array.from(legacy.snapshots[0].values)).toEqual([1, 2, 3, 4]);
  for (const invalid of [null, [null, 0], 'b64:AA==', 'b64:!!!!', 'b64:']) {
    const wire = JSON.parse(JSON.stringify(computationCapturesFixture));
    wire.snapshots[0].values = invalid;
    if (invalid === 'b64:') wire.snapshots[0].valueCount = 4;
    expect(() => deserializeGPUComputationCaptures(JSON.stringify(wire))).toThrow();
  }
});

test('plain raster and point captures keep the bed78b077 JSON field order and metadata', () => {
  const raster = {
    id: 'raster',
    geometry: {shape: [1, 1], band: 'nir', kind: 'raster', origin: [2, 3]} as const,
    name: 'surface',
    values: Float32Array.of(1),
    elementType: 'f32' as const,
    provenance: 'gpu-readback' as const,
    label: 'test band'
  };
  const points = {
    id: 'points',
    name: 'locations',
    geometry: {coordinateModel: 'projected', kind: 'points', sourceLayer: 'sites'} as const,
    values: Float32Array.of(2, 3),
    elementType: 'f32' as const,
    components: 2,
    provenance: 'gpu-readback' as const
  };
  const captures = {
    schema: computationCapturesFixture.schema,
    runId: 'run-plain',
    snapshots: [raster, points],
    stamps: [],
    replays: []
  };
  const expected = [
    '{"schema":"luma.computation-captures/1","runId":"run-plain","snapshots":[',
    '{"id":"raster","geometry":{"shape":[1,1],"band":"nir","kind":"raster","origin":[2,3]},',
    '"name":"surface","values":"b64:AACAPw==","elementType":"f32","provenance":"gpu-readback",',
    '"label":"test band","valueCount":1},',
    '{"id":"points","name":"locations","geometry":{"coordinateModel":"projected","kind":"points",',
    '"sourceLayer":"sites"},"values":"b64:AAAAQAAAQEA=","elementType":"f32","components":2,',
    '"provenance":"gpu-readback","valueCount":2}],"stamps":[],"replays":[]}'
  ].join('');
  expect(serializeGPUComputationCaptures(captures)).toBe(expected);
  const created = createGPUComputationCaptures(captures);
  expect(serializeGPUComputationCaptures(created)).toBe(expected);
});

test('the serializer reads capture geometry and its kind once, then encodes the snapshot', () => {
  const captures = structuredClone(computationCapturesFixture);
  let geometryReads = 0;
  let kindReads = 0;
  const geometry = {coordinateModel: 'projected'};
  Object.defineProperty(geometry, 'kind', {
    enumerable: true,
    get: () => (++kindReads <= 2 ? 'points' : 'raster')
  });
  Object.defineProperty(captures.snapshots[0], 'geometry', {
    enumerable: true,
    get: () => {
      geometryReads++;
      return geometry;
    }
  });
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  expect(geometryReads).toBe(1);
  expect(kindReads).toBe(1);
  expect(restored.snapshots[0].geometry).toEqual({coordinateModel: 'projected', kind: 'points'});
});

test.each<GPUComputationCaptureGeometry>([
  {kind: 'raster', shape: [1, 1]},
  {kind: 'points', coordinateModel: 'projected'}
])('captures a prototype values getter for $kind geometry', geometry => {
  const values = Float32Array.of(99, 7, 99).subarray(1, 2);
  let reads = 0;
  class Capture {
    readonly id = 'result';
    readonly name = 'result';
    readonly elementType = 'f32';
    readonly provenance = 'gpu-readback';
    readonly geometry = geometry;

    get values() {
      reads++;
      return values;
    }
  }
  const capture = new Capture();
  const captures = {...computationCapturesFixture, snapshots: [capture]};
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  expect(reads).toBe(1);
  expect(Array.from(restored.snapshots[0].values)).toEqual([7]);
  expect(restored.snapshots[0].geometry).toEqual(geometry);

  if (geometry.kind === 'raster') {
    const created = createGPUComputationCaptures(captures);
    expect(reads).toBe(2);
    expect(created.snapshots[0].values).toBe(values);
  }
});

test('the factory leaves a geometry-free capture values getter unread', () => {
  let reads = 0;
  const capture = {
    id: 'result',
    name: 'result',
    elementType: 'f32' as const,
    provenance: 'gpu-readback' as const,
    get values() {
      return Float32Array.of(++reads);
    }
  };
  const created = createGPUComputationCaptures({
    ...computationCapturesFixture,
    snapshots: [capture]
  });
  expect(reads).toBe(0);
  expect(created.snapshots[0]).toBe(capture);
  expect(Array.from(created.snapshots[0].values)).toEqual([1]);
});

test.each([
  ['origin', [Infinity, 20]],
  ['origin', Array(2).fill(20, 1)],
  ['origin', [null, 20]],
  ['origin', [0, '20']],
  ['shape', undefined],
  ['shape', [1]],
  ['shape', [-1, 1]],
  ['shape', [1, Number.MAX_SAFE_INTEGER + 1]],
  ['cellSize', 0],
  ['cellSize', Infinity],
  ['cellSize', [2, 2]],
  ['rowDirection', 'east'],
  ['coordinateModel', 'meters'],
  ['unit', 42]
])('rejects invalid raster geometry.%s (%j) on all capture paths', (field, value) => {
  const captures = structuredClone(computationCapturesFixture);
  const geometry = {kind: 'raster', shape: [1, 1], origin: [0, 20], cellSize: 2} as const;
  const invalid = Object.assign({...geometry}, {[field]: value});
  captures.snapshots[0].geometry = invalid;
  const diagnostic = `geometry.${field}:`;
  expect(() => createGPUComputationCaptures(captures)).toThrow(diagnostic);
  expect(() => serializeGPUComputationCaptures(captures)).toThrow(diagnostic);
  expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow(diagnostic);
  expect(() => getGPUComputationRasterSamplePosition(invalid, 0, 0)).toThrow(diagnostic);
});

test('a prototype raster origin keeps its sample position through capture creation and save/load', () => {
  class RasterGeometry {
    readonly kind = 'raster';
    readonly shape = [1, 1] as const;
    readonly cellSize = 2;

    get origin() {
      return [100, 200] as const;
    }
  }
  const captures = structuredClone(computationCapturesFixture);
  const geometry = new RasterGeometry();
  captures.snapshots[0].geometry = geometry;
  const position = getGPUComputationRasterSamplePosition(geometry, 0, 0);
  expect(position).toEqual([101, 199]);

  const created = createGPUComputationCaptures(captures);
  expect(Object.hasOwn(created.snapshots[0].geometry!, 'origin')).toBe(true);
  for (const sidecar of [captures, created]) {
    const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(sidecar));
    const restoredGeometry = restored.snapshots[0].geometry;
    if (restoredGeometry?.kind !== 'raster') throw new Error('Expected raster geometry');
    expect(getGPUComputationRasterSamplePosition(restoredGeometry, 0, 0)).toEqual(position);
  }
});

test.each([
  'factory',
  'serializer',
  'placement'
])('the %s snapshots a raster origin in one read', path => {
  const captures = structuredClone(computationCapturesFixture);
  let reads = 0;
  const geometry = {
    kind: 'raster' as const,
    shape: [1, 1] as const,
    cellSize: 2,
    get origin() {
      return [++reads === 1 ? 100 : Infinity, 200] as const;
    }
  };
  if (path === 'placement') {
    expect(getGPUComputationRasterSamplePosition(geometry, 0, 0)).toEqual([101, 199]);
  } else {
    captures.snapshots[0].geometry = geometry;
    const result =
      path === 'factory'
        ? createGPUComputationCaptures(captures)
        : deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
    expect(result.snapshots[0].geometry).toEqual({
      kind: 'raster',
      shape: [1, 1],
      cellSize: 2,
      origin: [100, 200]
    });
  }
  expect(reads).toBe(1);
});

test('raster tuple elements are read once before placement and serialization', () => {
  const captures = structuredClone(computationCapturesFixture);
  let reads = 0;
  const origin: [number, number] = [100, 200];
  Object.defineProperty(origin, 0, {get: () => (++reads === 1 ? 100 : Infinity)});
  const geometry = {kind: 'raster', shape: [1, 1], origin} as const;
  expect(getGPUComputationRasterSamplePosition(geometry, 0, 0)).toEqual([100.5, 199.5]);
  expect(reads).toBe(1);

  reads = 0;
  captures.snapshots[0].geometry = geometry;
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  expect(reads).toBe(1);
  expect(restored.snapshots[0].geometry).toEqual({
    kind: 'raster',
    shape: [1, 1],
    origin: [100, 200]
  });
});

test('sidecar validation checks the first value of each raster shape lane', () => {
  const captures = structuredClone(computationCapturesFixture);
  const shape: [number, number] = [1, 1];
  let reads = 0;
  Object.defineProperty(shape, 0, {
    enumerable: true,
    get: () => (++reads === 1 ? -1 : 1)
  });
  captures.snapshots[0].geometry = {kind: 'raster', shape};
  const report = validateGPUComputationSidecars(computationRecordFixture, {captures});
  expect(reads).toBe(1);
  expect(report.valid).toBe(false);
  expect(report.issues).toContainEqual(
    expect.objectContaining({level: 'error', path: 'captures.snapshots[0].geometry.shape'})
  );
});

test('loads a legacy raster without optional placement fields', () => {
  const captures = structuredClone(computationCapturesFixture);
  const geometry = {kind: 'raster', shape: [2, 2]} as const;
  captures.snapshots[0].geometry = geometry;
  const restored = deserializeGPUComputationCaptures(JSON.stringify(captures));
  const restoredGeometry = restored.snapshots[0].geometry;
  expect(restoredGeometry).toEqual(geometry);
  expect(restoredGeometry?.kind).toBe('raster');
  if (restoredGeometry?.kind === 'raster') {
    expect(getGPUComputationRasterSamplePosition(restoredGeometry, 0, 0)).toEqual([0.5, 1.5]);
  }
});

test('UNI-10 rotated rectangular raster and legacy scalar geometry round trip', () => {
  const captures = structuredClone(computationCapturesFixture);
  const geometry = {
    kind: 'raster' as const,
    shape: [2, 2] as const,
    affine: [10, 3, 100, 2, -20, 200] as const,
    pixelInterpretation: 'area' as const,
    coordinateModel: 'projected' as const,
    unit: 'm',
    frameId: 'survey',
    crs: 'EPSG:3857'
  };
  captures.snapshots[0].geometry = geometry;
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  expect(restored.snapshots[0].geometry).toEqual(geometry);
  expect(validateGPUComputationSidecars(computationRecordFixture, {captures: restored}).valid).toBe(
    true
  );
  captures.snapshots[0].geometry = {
    kind: 'raster',
    shape: [2, 2],
    origin: [0, 40],
    cellSize: 10,
    rowDirection: 'south'
  };
  expect(
    deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures)).snapshots[0]
      .geometry
  ).toEqual(captures.snapshots[0].geometry);
  for (const change of [
    {affine: [1, 2]},
    {affine: [1, 0, NaN, 0, 1, 0]},
    {pixelInterpretation: 'unknown'},
    {frameId: ''},
    {crs: 4}
  ]) {
    Object.assign(captures.snapshots[0], {geometry: {...geometry, ...change}});
    expect(validateGPUComputationSidecars(computationRecordFixture, {captures}).valid).toBe(false);
    expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow();
  }
});

import {runInNewContext} from 'node:vm';

test('B1: a four MiB capture round trips exact length and boundary words', () => {
  const words = new Uint32Array(1024 * 1024);
  words[0] = 0x7f800001;
  words[words.length - 1] = 0x80000000;
  const captures = structuredClone(computationCapturesFixture);
  captures.snapshots[0].values = new Float32Array(words.buffer);
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  const values = restored.snapshots[0].values as Float32Array;
  const actual = new Uint32Array(values.buffer, values.byteOffset, values.length);
  expect(actual.length).toBe(1048576);
  expect(actual[0]).toBe(0x7f800001);
  expect(actual[actual.length - 1]).toBe(0x80000000);
});

test('B2: foreign realm float subarrays retain signaling NaN bits and their byte window', () => {
  const values = runInNewContext(
    'new Float32Array(Uint32Array.of(99, 0x7f800001, 0x80000000, 99).buffer, 4, 2)'
  );
  const captures = structuredClone(computationCapturesFixture);
  captures.snapshots[0].values = values;
  const restored = deserializeGPUComputationCaptures(serializeGPUComputationCaptures(captures));
  const actual = restored.snapshots[0].values as Float32Array;
  expect(Array.from(new Uint32Array(actual.buffer, actual.byteOffset, actual.length))).toEqual([
    0x7f800001, 0x80000000
  ]);
});

test.each([
  NaN,
  Infinity,
  null,
  0,
  1.5
])('B3: invalid components %s cannot become scalar through JSON', components => {
  const captures = structuredClone(computationCapturesFixture);
  Object.assign(captures.snapshots[0], {components});
  expect(() => serializeGPUComputationCaptures(captures)).toThrow();
  expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow();
});

test.each(['id', 'name', 'provenance'])('B3: capture %s is required on save and load', field => {
  const captures = structuredClone(computationCapturesFixture);
  delete (captures.snapshots[0] as unknown as Record<string, unknown>)[field];
  expect(() => serializeGPUComputationCaptures(captures)).toThrow();
  expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow();
  expect(validateGPUComputationSidecars(computationRecordFixture, {captures}).valid).toBe(false);
});

test('B3: unknown provenance cannot masquerade as readback', () => {
  const captures = structuredClone(computationCapturesFixture);
  Object.assign(captures.snapshots[0], {provenance: 'unknown'});
  expect(() => serializeGPUComputationCaptures(captures)).toThrow();
  expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow();
  expect(validateGPUComputationSidecars(computationRecordFixture, {captures}).valid).toBe(false);
});

test('B4: established nonfinite float tokens load, but null and integer tokens fail', () => {
  const captures = structuredClone(computationCapturesFixture);
  captures.snapshots[0].values = ['NaN', 'Infinity', '-Infinity', 2] as never;
  const actual = deserializeGPUComputationCaptures(JSON.stringify(captures)).snapshots[0].values;
  expect(Number.isNaN(actual[0])).toBe(true);
  expect(Array.from(actual).slice(1)).toEqual([Infinity, -Infinity, 2]);
  captures.snapshots[0].elementType = 'u32';
  expect(() => deserializeGPUComputationCaptures(JSON.stringify(captures))).toThrow();
});

test('S5: sparse affine tuples fail before JSON conversion', () => {
  const captures = structuredClone(computationCapturesFixture);
  captures.snapshots[0].geometry = {kind: 'raster', shape: [1, 2], affine: Array(6) as never};
  expect(validateGPUComputationSidecars(computationRecordFixture, {captures}).valid).toBe(false);
});

test('S1: matching typed readbacks do not visit each lane during sidecar validation', () => {
  let lengthReads = 0;
  class Readback extends Float32Array {
    override get length() {
      lengthReads++;
      return this.byteLength / Float32Array.BYTES_PER_ELEMENT;
    }
  }
  const captures = structuredClone(computationCapturesFixture);
  captures.snapshots[0].values = new Readback(1024);
  expect(validateGPUComputationSidecars(computationRecordFixture, {captures}).valid).toBe(true);
  expect(lengthReads).toBeLessThanOrEqual(2);
});
