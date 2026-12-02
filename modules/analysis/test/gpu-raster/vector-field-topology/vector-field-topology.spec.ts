// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {describe, expect, it} from 'vitest';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUVectorFieldTopologyParameterValues,
  GPUVectorFieldTopology,
  type GPUVectorFieldTopologyStatus
} from '../../../src/raster-analysis/vector-field-topology/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  boundaryContinuum,
  cancelledResultantPair,
  cancelledVortex,
  CLASS,
  closeColumnPair,
  doubleGyre,
  evaluateTopology,
  type Field,
  foldedBoundaryRoot,
  grid,
  lambOseen,
  sampleField,
  scanBoundaryField
} from './vector-field-topology-reference';

const FLOAT_SENTINEL = 12345;
const INTEGER_SENTINEL = 0xffffffff;
const STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'unresolvedCount',
  'complete'
] as const;

function createFixture(
  device: Device,
  metadata: GPURasterMetadata,
  field: Field,
  capacity: number,
  options: {
    cellSizeMode?: GPURasterCellSizeMode;
    calibrationU?: {scale: number; offset: number; noDataValue: number};
  } = {}
) {
  const {cellSizeMode, calibrationU} = options;
  const graph = new GPUCommandGraph<undefined>(device, {id: 'vector-field-topology-test'});
  const buffers: Buffer[] = [];
  function input<Format extends 'float32' | 'uint32'>(
    name: string,
    data: Float32Array | Uint32Array,
    format: Format
  ) {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, data.length)};
  }
  function output<Format extends 'float32x2' | 'float32x4' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const elements = length * (format === 'float32x4' ? 4 : format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, elements);
    if (elements > 0) {
      buffer.write(
        format === 'uint32'
          ? new Uint32Array(elements).fill(INTEGER_SENTINEL)
          : new Float32Array(elements).fill(FLOAT_SENTINEL)
      );
    }
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  const rasterLength = metadata.width * metadata.height;
  const velocityU = input('u', field.u, 'float32');
  const velocityV = input('v', field.v, 'float32');
  const defaultValidity = new Uint32Array(rasterLength).fill(1);
  const validityU = input('u-validity', field.validityU ?? defaultValidity, 'uint32');
  const validityV = input('v-validity', field.validityV ?? defaultValidity, 'uint32');
  const parameters = input(
    'parameters',
    getGPUVectorFieldTopologyParameterValues({cellSizeMode}, metadata),
    'float32'
  );
  const diagnostics = output('diagnostics', 'float32x4', rasterLength);
  const swirlingStrength = output('swirlingStrength', 'float32', rasterLength);
  const validity = output('validity', 'uint32', rasterLength);
  const ids = output('ids', 'uint32', capacity);
  const positions = output('positions', 'float32x2', capacity);
  const classes = output('classes', 'uint32', capacity);
  const statusBuffers = STATUS_FIELDS.map(
    fieldName => [fieldName, output(fieldName, 'uint32', 1)] as const
  );
  const statusViews = Object.fromEntries(
    statusBuffers.map(([name, port]) => [name, port.view])
  ) as GPUVectorFieldTopologyStatus;
  graph.add(
    new GPUVectorFieldTopology({
      grid: metadata,
      u: {
        id: 'u',
        storage: {kind: 'buffer', values: velocityU.view},
        format: 'float32',
        validity: validityU.view,
        ...calibrationU
      },
      v: {
        id: 'v',
        storage: {kind: 'buffer', values: velocityV.view},
        format: 'float32',
        validity: validityV.view
      },
      parameters: parameters.view,
      cellSizeMode,
      ...(cellSizeMode === 'geographic'
        ? {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'} as const}
        : {}),
      output: {
        diagnostics: diagnostics.view,
        swirlingStrength: swirlingStrength.view,
        validity: validity.view,
        criticalPoints: {
          ids: ids.view,
          positions: positions.view,
          classes: classes.view,
          status: statusViews
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    async read() {
      submitGraph(device, compiled);
      const [
        metrics,
        swirl,
        mask,
        criticalIds,
        criticalPositions,
        criticalClasses,
        criticalStatus
      ] = await Promise.all([
        readFloat32(diagnostics.buffer),
        readFloat32(swirlingStrength.buffer),
        readUint32(validity.buffer),
        capacity ? readUint32(ids.buffer) : [],
        capacity ? readFloat32(positions.buffer) : [],
        capacity ? readUint32(classes.buffer) : [],
        Promise.all(
          statusBuffers.map(
            async ([name, port]) => [name, (await readUint32(port.buffer))[0]] as const
          )
        )
      ]);
      const status = Object.fromEntries(criticalStatus) as Record<
        keyof GPUVectorFieldTopologyStatus,
        number
      >;
      return {metrics, swirl, mask, criticalIds, criticalPositions, criticalClasses, status};
    },
    writeField(next: Field) {
      velocityU.buffer.write(next.u);
      velocityV.buffer.write(next.v);
      validityU.buffer.write(next.validityU ?? defaultValidity);
      validityV.buffer.write(next.validityV ?? defaultValidity);
    },
    writeParameters(next: Float32Array) {
      parameters.buffer.write(next);
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>;
type Reference = ReturnType<typeof evaluateTopology>;

function compareNumbers(actual: number[], expected: number[], absolute: number, relative: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, target] of expected.entries()) {
    if (Number.isNaN(target)) {
      expect(actual[index], `element ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index}`).toBe(true);
      expect(Math.abs(actual[index] - target), `element ${index}`).toBeLessThanOrEqual(
        absolute + relative * Math.abs(target)
      );
    }
  }
}

function compareTopology(
  actual: GPUResult,
  oracle: Reference,
  capacity: number,
  unresolved = oracle.unresolvedCount
) {
  const count = Math.min(capacity, oracle.roots.length);
  const overflow = Number(count < oracle.roots.length);
  expect(actual.status).toEqual({
    count,
    requiredCount: oracle.roots.length,
    overflow,
    unresolvedCount: unresolved,
    complete: Number(overflow === 0 && unresolved === 0)
  });
  expect(actual.mask).toEqual(oracle.validity);
  // Float32 finite differences with local metric conversion. Apply an absolute floor near zero.
  compareNumbers(actual.metrics, oracle.metrics, 3e-5, 4e-5);
  compareNumbers(actual.swirl, oracle.swirlingStrength, 3e-5, 4e-5);
  const roots = oracle.roots.slice(0, count);
  expect(actual.criticalIds.slice(0, count)).toEqual(roots.map(root => root.id));
  expect(actual.criticalClasses.slice(0, count)).toEqual(roots.map(root => root.pointClass));
  compareNumbers(
    actual.criticalPositions.slice(0, 2 * count),
    roots.flatMap(root => root.position),
    1e-5,
    0
  );
}

async function runCase(
  metadata: GPURasterMetadata,
  field: Field,
  capacity: number,
  cellSizeMode?: GPURasterCellSizeMode
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, metadata, field, capacity, {cellSizeMode});
  try {
    const actual = await fixture.read();
    compareTopology(actual, evaluateTopology(metadata, field, cellSizeMode), capacity);
    return actual;
  } finally {
    fixture.destroy();
  }
}

describe('GPUVectorFieldTopology', () => {
  it('classifies all six affine fields on a sheared south-down area grid', async () => {
    const metadata = grid(5, 4, [2, 0.5, -5, 0.25, -1, 2], 'area');
    for (const [first, second, third, fourth, expected] of [
      [1, 0, 0, 2, CLASS.source],
      [-1, 0, 0, -2, CLASS.sink],
      [1, 0, 0, -2, CLASS.saddle],
      [0, -2, 2, 0, CLASS.centre],
      [0.5, -2, 2, 0.5, CLASS.spiralSource],
      [-0.5, -2, 2, -0.5, CLASS.spiralSink]
    ]) {
      const field = sampleField(metadata, (positionX, positionY) => {
        const east = positionX - 0.25;
        const north = positionY - 0.125;
        return [first * east + second * north, third * east + fourth * north];
      });
      const actual = await runCase(metadata, field, 2);
      expect(actual.criticalClasses).toEqual([expected, INTEGER_SENTINEL]);
      compareNumbers(
        actual.criticalPositions,
        [0.25, 0.125, FLOAT_SENTINEL, FLOAT_SENTINEL],
        1e-5,
        0
      );
    }
  });

  it('matches the Lamb–Oseen and double-gyre oracles', async () => {
    const vortex = grid(13, 13, [0.125, 0, -0.75, 0, 0.125, -0.75]);
    const gyre = grid(8, 4, [0.25, 0, 0.125, 0, 0.25, 0.125]);
    await runCase(vortex, sampleField(vortex, lambOseen), 4);
    await runCase(gyre, sampleField(gyre, doubleGyre), 4);
  });

  it('scales geographic derivatives by row latitude and keeps critical coordinates in degrees', async () => {
    const metadata = grid(5, 5, [0.25, 0, 10, 0, -0.5, 61], 'area');
    const field = sampleField(metadata, (longitude, latitude) => [
      -84000 * (latitude - 59.75),
      32000 * (longitude - 10.5)
    ]);
    await runCase(metadata, field, 2, 'geographic');
  });

  it('withholds completeness when replay moves a geographic raster outside usable latitudes', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(2, 2);
    const field = sampleField(metadata, () => [1, 1]);
    const cellSizeMode = 'geographic';
    const fixture = createFixture(device, metadata, field, 2, {cellSizeMode});
    try {
      const initial = await fixture.read();
      expect(initial.status.complete).toBe(1);
      expect(initial.mask).toEqual([1, 1, 1, 1]);
      const valid = getGPUVectorFieldTopologyParameterValues({cellSizeMode}, metadata);
      const affineOutside = valid.slice();
      affineOutside[1] = 100;
      const edgesOutside = valid.slice();
      edgesOutside.set([99.5, 101.5], 8);
      const bothOutside = affineOutside.slice();
      bothOutside.set(edgesOutside.subarray(8), 8);
      for (const parameters of [affineOutside, edgesOutside, bothOutside]) {
        fixture.writeParameters(parameters);
        const invalid = await fixture.read();
        expect(invalid.status).toEqual({...initial.status, complete: 0});
        expect(invalid.mask).toEqual([0, 0, 0, 0]);
        expect(invalid.metrics.every(Number.isNaN)).toBe(true);
        expect(invalid.swirl.every(Number.isNaN)).toBe(true);
      }
    } finally {
      fixture.destroy();
    }
  });

  it('keeps both roots in one cell, bounds the list and reports exact counts at zero capacity', async () => {
    const metadata = grid(2, 2);
    const field = sampleField(metadata, (positionX, positionY) => [
      positionX + positionY - 1,
      positionX * positionY - 3 / 16
    ]);
    const full = await runCase(metadata, field, 4);
    expect(full.criticalClasses).toEqual([
      CLASS.saddle,
      CLASS.source,
      INTEGER_SENTINEL,
      INTEGER_SENTINEL
    ]);
    const limited = await runCase(metadata, field, 1);
    expect(limited.status).toEqual({
      count: 1,
      requiredCount: 2,
      overflow: 1,
      unresolvedCount: 0,
      complete: 0
    });
    const empty = await runCase(metadata, field, 0);
    expect(empty.status).toEqual({
      count: 0,
      requiredCount: 2,
      overflow: 1,
      unresolvedCount: 0,
      complete: 0
    });
    await runCase(
      metadata,
      sampleField(metadata, (positionX, positionY) => [
        positionX + positionY - 1,
        (1 - positionX) * (positionY - 0.25)
      ]),
      4
    );
  });

  it('replays masks, exact shared-edge ownership, degenerate cells and per-frame affine', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(3, 2);
    const field = sampleField(metadata, (positionX, positionY) => [
      -3 * (positionY - 0.25),
      2 * (positionX - 1) + positionY - 0.25
    ]);
    const fixture = createFixture(device, metadata, field, 3);
    try {
      const initial = await fixture.read();
      compareTopology(initial, evaluateTopology(metadata, field), 3);
      expect(initial.criticalIds).toEqual([0, INTEGER_SENTINEL, INTEGER_SENTINEL]);

      const masked = {...field, validityV: Uint32Array.of(0, 1, 1, 1, 1, 1)};
      fixture.writeField(masked);
      const shiftedGrid = grid(3, 2, [1, 0, 8, 0, 1, -4]);
      fixture.writeParameters(getGPUVectorFieldTopologyParameterValues({}, shiftedGrid));
      const shifted = await fixture.read();
      compareTopology(shifted, evaluateTopology(shiftedGrid, masked), 3);
      expect(shifted.criticalIds).toEqual([1, INTEGER_SENTINEL, INTEGER_SENTINEL]);
      compareNumbers(shifted.criticalPositions.slice(0, 2), [9, -3.75], 1e-5, 0);

      const collapsed = sampleField(metadata, (positionX, positionY) => [
        positionY - 0.5,
        0 * positionX
      ]);
      fixture.writeField(collapsed);
      const degenerate = await fixture.read();
      compareTopology(degenerate, evaluateTopology(shiftedGrid, collapsed), 3);
      expect(degenerate.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        unresolvedCount: 2,
        complete: 0
      });
      expect(degenerate.criticalIds).toEqual([1, INTEGER_SENTINEL, INTEGER_SENTINEL]);

      const noRoots = sampleField(metadata, (positionX, positionY) => [1 + positionX, positionY]);
      fixture.writeField(noRoots);
      const after = await fixture.read();
      compareTopology(after, evaluateTopology(shiftedGrid, noRoots), 3);
      const brokenParameters = getGPUVectorFieldTopologyParameterValues({}, shiftedGrid);
      brokenParameters[6] = 0;
      fixture.writeParameters(brokenParameters);
      const broken = await fixture.read();
      expect(broken.mask).toEqual([0, 0, 0, 0, 0, 0]);
      expect(broken.metrics.every(Number.isNaN)).toBe(true);
      expect(broken.swirl.every(Number.isNaN)).toBe(true);
      expect(broken.status).toEqual({...after.status, complete: 0});
    } finally {
      fixture.destroy();
    }
  });

  it('reports uncertified near-boundary roots and reclassifies a weak focus on tolerance replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(3, 2);
    const actualRoot = 1 + 2 ** -22;
    const nearBoundary = sampleField(metadata, (positionX, positionY) => [
      positionX - actualRoot,
      positionY - 0.25
    ]);
    const fixture = createFixture(device, metadata, nearBoundary, 2);
    try {
      const guarded = await fixture.read();
      const analytic = evaluateTopology(metadata, nearBoundary);
      expect(analytic.roots).toEqual([
        {id: 1, position: [actualRoot, 0.25], pointClass: CLASS.source}
      ]);
      compareTopology(guarded, {...analytic, roots: []}, 2, 1);

      const weakFocus = sampleField(metadata, (positionX, positionY) => [
        0.001 * (positionX - 0.5) - (positionY - 0.25),
        positionX - 0.5 + 0.001 * (positionY - 0.25)
      ]);
      fixture.writeField(weakFocus);
      const rotating = await fixture.read();
      compareTopology(rotating, evaluateTopology(metadata, weakFocus), 2);
      expect(rotating.criticalClasses[0]).toBe(CLASS.spiralSource);

      fixture.writeParameters(
        getGPUVectorFieldTopologyParameterValues({degeneracyTolerance: 0.005}, metadata)
      );
      const centre = await fixture.read();
      compareTopology(centre, evaluateTopology(metadata, weakFocus, 'uniform', 0.005), 2);
      expect(centre.criticalClasses[0]).toBe(CLASS.centre);
    } finally {
      fixture.destroy();
    }
  });

  it('preserves incompleteness when two isolated zeros have nearly coincident columns', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(2, 2);
    const field = sampleField(metadata, closeColumnPair);
    const oracle = evaluateTopology(metadata, field);
    expect(oracle.roots).toHaveLength(2);
    const capacity = 2;
    const fixture = createFixture(device, metadata, field, capacity);
    try {
      const actual = await fixture.read();
      if (actual.status.requiredCount === 2) {
        compareTopology(actual, oracle, capacity);
      } else {
        compareTopology(actual, {...oracle, roots: []}, capacity, 1);
        expect(actual.criticalIds).toEqual([INTEGER_SENTINEL, INTEGER_SENTINEL]);
      }
    } finally {
      fixture.destroy();
    }
  });

  it('marks the cell unresolved when coefficient cancellation can hide a pair of roots', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(2, 2);
    const field = sampleField(metadata, cancelledResultantPair);
    const fixture = createFixture(device, metadata, field, 2);
    try {
      const oracle = evaluateTopology(metadata, field);
      expect(oracle.roots).toHaveLength(2);
      const actual = await fixture.read();
      expect(actual.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        unresolvedCount: 1,
        complete: 0
      });
      expect(actual.criticalIds).toEqual([INTEGER_SENTINEL, INTEGER_SENTINEL]);
    } finally {
      fixture.destroy();
    }
  });

  it('leaves a shared-edge root unresolved when reversing the columns changes the owner class', async () => {
    for (const metadata of [grid(3, 2), grid(3, 2, [-1, 0, 2, 0, 1, 0])]) {
      const actual = await runCase(metadata, sampleField(metadata, foldedBoundaryRoot), 2);
      expect(actual.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        unresolvedCount: 1,
        complete: 0
      });
      expect(actual.criticalIds).toEqual([INTEGER_SENTINEL, INTEGER_SENTINEL]);
    }
  });

  it('excludes non-isolated boundary zeros with the continuum on either side', async () => {
    const metadata = grid(3, 2);
    for (const reflected of [false, true]) {
      const actual = await runCase(metadata, boundaryContinuum(metadata, reflected), 2);
      expect(actual.status.count).toBe(0);
      expect(actual.status.requiredCount).toBe(0);
      expect(actual.status.complete).toBe(0);
      expect(actual.criticalIds).toEqual([INTEGER_SENTINEL, INTEGER_SENTINEL]);
    }
  });

  it('retains the vortex invariants for off-diagonal derivatives separated by 160 binary exponents', async () => {
    const metadata = grid(2, 2);
    const field = sampleField(metadata, (positionX, positionY) => [
      2 ** 80 * positionY,
      -(2 ** -80) * positionX
    ]);
    const actual = await runCase(metadata, field, 2);
    expect(actual.mask).toEqual([1, 1, 1, 1]);
    compareNumbers(
      actual.metrics.filter((_, index) => index % 4 === 2),
      [-4, -4, -4, -4],
      1e-6,
      0
    );
    compareNumbers(
      actual.metrics.filter((_, index) => index % 4 === 3),
      [1, 1, 1, 1],
      1e-6,
      0
    );
    compareNumbers(actual.swirl, [1, 1, 1, 1], 1e-6, 0);
  });

  it('recovers vortex invariants that cancel in rounded float32 products', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(2, 2);
    const fixture = createFixture(device, metadata, sampleField(metadata, cancelledVortex), 2);
    try {
      const actual = await fixture.read();
      expect(actual.mask).toEqual([1, 1, 1, 1]);
      for (let index = 0; index < 4; index++) {
        expect(actual.metrics.slice(4 * index + 2, 4 * index + 4)).toEqual([-4, 1]);
      }
      expect(actual.swirl).toEqual([1, 1, 1, 1]);

      // The half-difference stays 8192, but the trace is now 2, so the trace-free
      // fallback cannot recover both invariants with the same product difference.
      fixture.writeField(
        sampleField(metadata, (positionX, positionY) => [
          8193 * positionX + 5 * positionY,
          -13421773 * positionX - 8191 * positionY
        ])
      );
      const uncertain = await fixture.read();
      expect(uncertain.mask).toEqual([0, 0, 0, 0]);
      expect(uncertain.metrics.every(Number.isNaN)).toBe(true);
      expect(uncertain.swirl.every(Number.isNaN)).toBe(true);
    } finally {
      fixture.destroy();
    }
  });

  it('scales an overflowing one-sided velocity difference before converting the world derivative', async () => {
    const metadata = grid(2, 2, [2 ** 100, 0, 0, 0, 1, 0]);
    const field = sampleField(metadata, positionX => [positionX === 0 ? -(2 ** 127) : 2 ** 127, 0]);
    const actual = await runCase(metadata, field, 2);
    expect(actual.mask).toEqual([1, 1, 1, 1]);
    for (let index = 0; index < 4; index++) {
      expect(actual.metrics.slice(4 * index, 4 * index + 4)).toEqual([
        0,
        2 ** 28,
        2 ** 56,
        -(2 ** 55)
      ]);
    }
    expect(actual.swirl).toEqual([0, 0, 0, 0]);
  });

  it('preserves an interior subcell offset on a translated 1026-column grid', async () => {
    const metadata = grid(1026, 2, [1, 0, -1024, 0, 1, 0]);
    const offset = 2 ** -15;
    const field = sampleField(metadata, (positionX, positionY) => [
      positionX - offset,
      positionY - 0.5
    ]);
    const actual = await runCase(metadata, field, 2);
    expect(actual.criticalIds[0]).toBe(1024);
    compareNumbers(actual.criticalPositions.slice(0, 2), [offset, 0.5], 1e-7, 0);
  });

  it('truncates after the first root in the second scan block and preserves the tail on replay', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(258, 2);
    const fullField = scanBoundaryField(metadata, true);
    const replayField = scanBoundaryField(metadata, false);
    const capacity = 3;
    const fixture = createFixture(device, metadata, fullField, capacity);
    try {
      const initial = await fixture.read();
      compareTopology(initial, evaluateTopology(metadata, fullField), capacity);
      expect(initial.criticalIds).toEqual([254, 255, 256]);
      expect(initial.status).toEqual({
        requiredCount: 4,
        count: 3,
        overflow: 1,
        unresolvedCount: 0,
        complete: 0
      });
      const oldTail = initial.criticalPositions.slice(4);
      compareNumbers(oldTail, [256.25, 0.75], 1e-5, 0);

      fixture.writeField(replayField);
      const after = await fixture.read();
      compareTopology(after, evaluateTopology(metadata, replayField), capacity);
      expect(after.status).toEqual({
        requiredCount: 2,
        count: 2,
        overflow: 0,
        unresolvedCount: 0,
        complete: 1
      });
      expect(after.criticalIds).toEqual([254, 255, 256]);
      expect(after.criticalClasses.slice(2)).toEqual(initial.criticalClasses.slice(2));
      expect(after.criticalPositions.slice(4)).toEqual(oldTail);
    } finally {
      fixture.destroy();
    }
  });

  it('applies band calibration and excludes both raw no-data and nonfinite stencils', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const metadata = grid(4, 3);
    const physical = sampleField(metadata, (positionX, positionY) => [
      -(positionY - 1.25),
      positionX - 1.25
    ]);
    const raw: Field = {u: physical.u.map(value => (value - 1) / 2), v: physical.v.slice()};
    raw.u[0] = -999;
    raw.v[3] = NaN;
    physical.u[0] = NaN;
    physical.v[3] = NaN;
    const fixture = createFixture(device, metadata, raw, 3, {
      calibrationU: {scale: 2, offset: 1, noDataValue: -999}
    });
    try {
      compareTopology(await fixture.read(), evaluateTopology(metadata, physical), 3);
    } finally {
      fixture.destroy();
    }
  });
});
