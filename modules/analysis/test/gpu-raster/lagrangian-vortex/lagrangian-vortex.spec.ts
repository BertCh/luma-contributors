// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPULagrangianVortexBoundariesParameterValues,
  GPULagrangianVortexBoundaries,
  type GPULagrangianVortexBoundariesSettings
} from '../../../src/raster-analysis/lagrangian-vortex/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  centeredGrid,
  computeVortexReference,
  makeDecimalNoData,
  makeDoubleGyre,
  makeInstantaneousFixture,
  makeLargeUniformCurl,
  makeLambOseen,
  makeMissingSnapshot,
  makeReversingPatch,
  makeRotationPatch,
  makeTimeVaryingShear,
  makeTranslatingShear,
  REGULAR_SECONDS,
  sampleVelocity,
  type OracleFixture
} from './lagrangian-vortex-reference';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

function createFixture(device: Device, fixture: OracleFixture, capacity: number) {
  const {grid, slices, temporalContext, maximumIterations, settings} = fixture;
  const graph = new GPUCommandGraph<undefined>(device, {id: 'test-lagrangian-vortex'});
  const buffers: Buffer[] = [];
  function input<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, values.length)};
  }
  function output<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(
      format === 'float32'
        ? new Float32Array(Math.max(length, 1)).fill(-12345)
        : new Uint32Array(Math.max(length, 1)).fill(0xffffffff)
    );
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  }
  const pack = (next: GPULagrangianVortexBoundariesSettings) =>
    getGPULagrangianVortexBoundariesParameterValues(next, grid, temporalContext, slices.length);
  const parameters = input('parameters', 'float32', pack(settings));
  const cellCount = grid.width * grid.height;
  const lavd = output('lavd', 'float32', cellCount);
  const ivd = output('ivd', 'float32', cellCount);
  const validity = output('validity', 'uint32', cellCount);
  const ivdValidity = output('ivd-validity', 'uint32', cellCount);
  const means = output('means', 'float32', slices.length);
  const iterationCount = output('iteration-count', 'uint32', 1);
  const converged = output('converged', 'uint32', 1);
  const iterationLimitReached = output('iteration-limit-reached', 'uint32', 1);
  const approximation = output('approximation', 'uint32', 1);
  const ids = output('centres', 'uint32', capacity);
  const count = output('centre-count', 'uint32', 1);
  const requiredCount = output('centre-required-count', 'uint32', 1);
  const overflow = output('centre-overflow', 'uint32', 1);

  const maskBuffers: Buffer[] = [];
  const snapshotBindings = slices.map((snapshot, snapshotIndex) => {
    const band = (component: 'u' | 'v') => {
      const {values, validity: mask, ...metadata} = snapshot[component];
      const id = `snapshot-${snapshotIndex}-${component}`;
      const storage = input(id, 'float32', values);
      const validityInput = mask && input(`${id}-mask`, 'uint32', mask);
      if (validityInput) maskBuffers.push(validityInput.buffer);
      return {
        id,
        format: 'float32' as const,
        storage: {kind: 'buffer' as const, values: storage.view},
        validity: validityInput?.view,
        ...metadata
      };
    };
    return {u: band('u'), v: band('v')};
  });
  graph.add(
    new GPULagrangianVortexBoundaries({
      grid,
      slices: snapshotBindings,
      temporalContext,
      maximumIterations,
      parameters: parameters.view,
      output: {
        lavd: lavd.view,
        ivd: ivd.view,
        validity: validity.view,
        ivdValidity: ivdValidity.view,
        meanVorticity: means.view,
        status: {
          iterationCount: iterationCount.view,
          converged: converged.view,
          iterationLimitReached: iterationLimitReached.view,
          approximation: approximation.view
        },
        centres: {
          ids: ids.view,
          status: {count: count.view, requiredCount: requiredCount.view, overflow: overflow.view}
        }
      }
    })
  );
  const compiled = graph.compile();
  return {
    async read() {
      submitGraph(device, compiled);
      const [
        lavdValues,
        ivdValues,
        mask,
        instantaneousMask,
        meanVorticity,
        statusValues,
        centreIds,
        centreStatus
      ] = await Promise.all([
        readFloat32(lavd.buffer),
        readFloat32(ivd.buffer),
        readUint32(validity.buffer),
        readUint32(ivdValidity.buffer),
        readFloat32(means.buffer),
        Promise.all(
          [iterationCount, converged, iterationLimitReached, approximation].map(port =>
            readUint32(port.buffer, 1)
          )
        ),
        capacity ? readUint32(ids.buffer, capacity) : Promise.resolve([]),
        Promise.all([count, requiredCount, overflow].map(port => readUint32(port.buffer, 1)))
      ]);
      const [visibleCount, requestedCount, didOverflow] = centreStatus.map(([value]) => value);
      return {
        lavd: lavdValues,
        ivd: ivdValues,
        validity: mask,
        ivdValidity: instantaneousMask,
        meanVorticity,
        status: Object.fromEntries(
          STATUS_FIELDS.map((field, index) => [field, statusValues[index][0]])
        ),
        centres: centreIds.slice(0, visibleCount),
        centreIds,
        visibleCount,
        requestedCount,
        didOverflow
      };
    },
    update(next: GPULagrangianVortexBoundariesSettings) {
      parameters.buffer.write(pack(next));
    },
    clearMasks() {
      const cleared = new Uint32Array(cellCount);
      for (const buffer of maskBuffers) buffer.write(cleared);
    },
    changeParameters(change: (words: Float32Array) => void) {
      const words = pack(settings);
      change(words);
      parameters.buffer.write(words);
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type LabResult = Awaited<ReturnType<ReturnType<typeof createFixture>['read']>>;

function compareFloats(actual: number[], expected: number[], tolerance: number) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, target] of expected.entries()) {
    if (Number.isNaN(target)) {
      expect(actual[index], `cell or slice ${index}`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `cell or slice ${index}`).toBe(true);
      expect(Math.abs(actual[index] - target), `cell or slice ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    }
  }
}

function compareResult(
  actual: LabResult,
  fixture: OracleFixture,
  capacity: number,
  tolerance = 2e-5
) {
  const oracle = computeVortexReference(fixture);
  compareFloats(actual.meanVorticity, oracle.meanVorticity, tolerance);
  expect(actual.ivdValidity).toEqual(oracle.ivdValidity);
  expect(actual.validity).toEqual(oracle.validity);
  compareFloats(actual.ivd, oracle.ivd, tolerance);
  compareFloats(actual.lavd, oracle.lavd, tolerance);
  expect(actual.status).toEqual(oracle.status);
  expect(actual.requestedCount).toBe(oracle.centres.length);
  expect(actual.visibleCount).toBe(Math.min(capacity, oracle.centres.length));
  expect(actual.didOverflow).toBe(Number(oracle.centres.length > capacity));
  expect(actual.centres).toEqual(oracle.centres.slice(0, capacity));
}

describe('GPULagrangianVortexBoundaries WebGPU', () => {
  it('uses the signed affine for rigid rotation and follows moving seeds in translating shear', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    for (const fixture of [makeRotationPatch(), makeTranslatingShear()]) {
      const run = createFixture(device, fixture, 2);
      try {
        compareResult(await run.read(), fixture, 2);
      } finally {
        run.destroy();
      }
    }
  });

  it('reduces all snapshots and publishes only the integrated prefix at the iteration limit', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeTimeVaryingShear();
    for (const maximumIterations of [32, 4, 0]) {
      const inputs = {...fixture, maximumIterations};
      const run = createFixture(device, inputs, 1);
      try {
        const actual = await run.read();
        compareResult(actual, inputs, 1);
        expect(actual.lavd[23]).toBeCloseTo(
          maximumIterations === 32 ? 0.15625 : maximumIterations === 4 ? 0.015625 : 0,
          5
        );
      } finally {
        run.destroy();
      }
    }
  });

  it('matches the Lamb–Oseen centre and compacts two double-gyre peaks with bounded capacity', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const lamb = makeLambOseen();
    const gyre = makeDoubleGyre();
    for (const [fixture, capacity] of [
      [lamb, 2],
      [gyre, 1],
      [gyre, 0]
    ] as const) {
      const run = createFixture(device, fixture, capacity);
      try {
        const actual = await run.read();
        compareResult(actual, fixture, capacity, 5e-5);
        if (fixture === lamb) {
          expect(actual.centres).toEqual([312]);
          expect(actual.centreIds[1]).toBe(0xffffffff);
          const raisedThreshold = {...fixture.settings, minimumLagrangianDeviation: 10};
          run.update(raisedThreshold);
          compareResult(await run.read(), {...fixture, settings: raisedThreshold}, capacity);
        }
      } finally {
        run.destroy();
      }
    }
  });

  it('excludes masked curl stencils and rewrites outputs when a window touches an empty slice', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid = centeredGrid(5, 5);
    const first = sampleVelocity(grid, x => [0, 0.125 * x * x]);
    first.u.validity = Uint32Array.from({length: 25}, (_, index) => (index % 5 === 4 ? 0 : 1));
    const empty = sampleVelocity(grid, () => [0, 0]);
    empty.v.validity = new Uint32Array(25);
    // Non-identity calibration also checks that the reducer consumes physical rather than raw values.
    first.v.scale = 2;
    const fixture = {
      grid,
      slices: [first, empty],
      temporalContext: REGULAR_SECONDS,
      maximumIterations: 8,
      settings: {startTime: 0, duration: 0, timeStep: 0.125}
    };
    const run = createFixture(device, fixture, 1);
    try {
      const actual = await run.read();
      compareResult(actual, fixture, 1);
      expect(actual.meanVorticity[0]).toBeCloseTo(-5 / 12, 6);
      expect(actual.ivdValidity[12]).toBe(1);
      expect(actual.ivdValidity[13]).toBe(0);
      const next = {...fixture.settings, startTime: 0.5};
      run.update(next);
      compareResult(await run.read(), {...fixture, settings: next}, 1);
      run.changeParameters(words => {
        words[5] = NaN;
      });
      const invalid = await run.read();
      expect(invalid.status).toEqual({
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        approximation: 0
      });
      expect(invalid.ivd.every(Number.isNaN)).toBe(true);
      expect(invalid.lavd.every(Number.isNaN)).toBe(true);
      expect(invalid.meanVorticity.every(Number.isNaN)).toBe(true);
      expect(invalid.validity.every(value => value === 0)).toBe(true);
      expect(invalid.visibleCount).toBe(0);
    } finally {
      run.destroy();
    }
  });

  it('invalidates vorticity and convergence when a valid replay is followed by a zeroed plan', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeTimeVaryingShear();
    const run = createFixture(device, fixture, 1);
    try {
      const valid = await run.read();
      expect(valid.status['converged']).toBe(1);
      expect(valid.ivd.some(value => value > 0)).toBe(true);
      for (const change of [
        (words: Float32Array) => words.fill(0),
        (words: Float32Array) => words.set([1, 2, 2, 4]),
        (words: Float32Array) => {
          words[11] = NaN;
        }
      ]) {
        run.changeParameters(change);
        const invalid = await run.read();
        expect(invalid.meanVorticity.every(Number.isNaN)).toBe(true);
        expect(invalid.ivd.every(Number.isNaN)).toBe(true);
        expect(invalid.lavd.every(Number.isNaN)).toBe(true);
        expect(invalid.ivdValidity.every(value => value === 0)).toBe(true);
        expect(invalid.validity.every(value => value === 0)).toBe(true);
        expect(invalid.status).toEqual({
          iterationCount: 0,
          converged: 0,
          iterationLimitReached: 0,
          approximation: 0
        });
        expect(invalid.visibleCount).toBe(0);
      }
      run.update(fixture.settings);
      expect(await run.read()).toEqual(valid);
    } finally {
      run.destroy();
    }
  });

  it('splits coarse intervals at snapshot boundaries and never skips a missing slice', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const missing = makeMissingSnapshot();
    const present = {...missing, slices: Array.from({length: 5}, () => missing.slices[0])};
    for (const fixture of [missing, present, {...present, maximumIterations: 4}]) {
      const run = createFixture(device, fixture, 1);
      try {
        const actual = await run.read();
        expect(actual.ivdValidity[12]).toBe(1);
        if (fixture === missing) {
          expect(actual.validity[12]).toBe(0);
          expect(actual.lavd[12]).toBeNaN();
          expect(actual.status).toMatchObject({iterationCount: 0, converged: 0});
        } else {
          expect(actual.validity[12]).toBe(1);
          expect(actual.status).toMatchObject(
            fixture === present
              ? {iterationCount: 1, converged: 0, iterationLimitReached: 1}
              : {iterationCount: 4, converged: 1, iterationLimitReached: 0}
          );
        }
        compareResult(actual, fixture, 1);
      } finally {
        run.destroy();
      }
    }
  });

  it('retains sub-ULP displacements on a wide raster and retires seeds that leave it', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const width = 32769;
    const grid = {...centeredGrid(width, 2, [1, 0, 0, 1]), affine: [1, 0, 0, 0, 1, 0] as const};
    const slice = sampleVelocity(grid, () => [0.75, 0]);
    const fixture = {
      grid,
      slices: [slice, slice],
      temporalContext: REGULAR_SECONDS,
      maximumIterations: 512,
      settings: {startTime: 0, duration: 1, timeStep: 1 / 512}
    };
    const run = createFixture(device, fixture, 0);
    try {
      const actual = await run.read();
      expect(actual.ivdValidity[width - 1]).toBe(1);
      expect(actual.validity[width - 1]).toBe(0);
      expect(actual.lavd[width - 1]).toBeNaN();
      expect(actual.validity[width - 2]).toBe(1);
      expect(actual.status).toMatchObject({iterationCount: 512, converged: 1});
    } finally {
      run.destroy();
    }
  }, 60_000);

  it('replaces completed-work status on replay when every seed becomes invalid', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid = centeredGrid(5, 5);
    const snapshot = sampleVelocity(grid, () => [0, 0]);
    snapshot.v.validity = new Uint32Array(25).fill(1);
    const fixture = {
      grid,
      slices: [snapshot, snapshot],
      temporalContext: REGULAR_SECONDS,
      maximumIterations: 4,
      settings: {startTime: 0, duration: 1, timeStep: 0.25}
    };
    const run = createFixture(device, fixture, 1);
    try {
      const successful = await run.read();
      expect(successful.status).toMatchObject({iterationCount: 4, converged: 1});
      run.clearMasks();
      const invalid = await run.read();
      expect(invalid.status).toMatchObject({
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0
      });
      expect(invalid.validity).toEqual(Array(25).fill(0));
      expect(invalid.ivdValidity).toEqual(Array(25).fill(0));
      expect(invalid.visibleCount).toBe(0);
    } finally {
      run.destroy();
    }
  });

  it('publishes a centre when the exact decimal span fits the interval budget', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const lamb = makeLambOseen();
    const fixture = {
      ...lamb,
      maximumIterations: 15,
      settings: {startTime: 0, duration: 0.15, timeStep: 0.01, minimumLagrangianDeviation: 0.05}
    };
    const run = createFixture(device, fixture, 1);
    try {
      const actual = await run.read();
      expect(actual.status).toMatchObject({
        iterationCount: 15,
        converged: 1,
        iterationLimitReached: 0
      });
      expect(actual.centres).toEqual([312]);
      compareResult(actual, fixture, 1);
    } finally {
      run.destroy();
    }
  });

  it('retains small signed contributions in the mean and IVD after cancelling large curls', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const grid = {
      width: 2,
      height: 4,
      pixelInterpretation: 'point',
      affine: [1, 0, 0, 0, 1, 0]
    } as const;
    const large = 2 ** 30;
    for (const curls of [
      [large, -large, 1, 1],
      [1, large, 1, -large]
    ]) {
      const fixture = makeInstantaneousFixture(
        grid,
        sampleVelocity(grid, (x, y) => [0, x * curls[y]])
      );
      const run = createFixture(device, fixture, 0);
      try {
        const actual = await run.read();
        expect(actual.meanVorticity).toEqual([0.5, 0.5]);
        expect(actual.ivdValidity).toEqual(Array(8).fill(1));
        const expected = curls.flatMap(curl => Array(2).fill(Math.fround(Math.abs(curl - 0.5))));
        expect(actual.ivd).toEqual(expected);
      } finally {
        run.destroy();
      }
    }
  });

  it('uses the inverse of the declared shear for curl', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const delta = 3 * 2 ** -25;
    const grid = {
      width: 2,
      height: 2,
      pixelInterpretation: 'point',
      affine: [1, 1, 0, 1, 1 + delta, 0]
    } as const;
    const slice = {
      u: {values: Float32Array.of(0, 0, 1, 1)},
      v: {values: new Float32Array(4)}
    };
    const run = createFixture(device, makeInstantaneousFixture(grid, slice), 0);
    try {
      const actual = await run.read();
      expect(actual.meanVorticity).toEqual(Array(2).fill(Math.fround(-1 / delta)));
      expect(actual.ivdValidity).toEqual(Array(4).fill(1));
      expect(actual.ivd).toEqual(Array(4).fill(0));
    } finally {
      run.destroy();
    }
  });

  it('keeps the centred derivative finite and excludes float32 decimal sentinels before calibration', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const uniform = makeLargeUniformCurl();
    const missing = makeDecimalNoData();
    for (const fixture of [uniform, missing]) {
      const run = createFixture(device, fixture, 0);
      try {
        const actual = await run.read();
        compareResult(actual, fixture, 0);
        if (fixture === uniform) {
          expect(actual.meanVorticity).toEqual([2 ** 127, 2 ** 127]);
          expect(actual.ivd).toEqual(Array(6).fill(0));
          expect(actual.ivdValidity).toEqual(Array(6).fill(1));
        } else {
          expect(actual.ivdValidity[14]).toBe(0);
          expect(actual.ivdValidity[13]).toBe(0);
          expect(actual.meanVorticity[0]).toBeCloseTo(-2.75 / 21, 6);
        }
      } finally {
        run.destroy();
      }
    }
  });

  it('recovers the analytic LAVD at a sign reversal when the midpoint step is refined', async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = makeReversingPatch();
    const run = createFixture(device, fixture, 0);
    try {
      const coarse = await run.read();
      expect(coarse.ivd[312]).toBeCloseTo(0.5, 6);
      expect(coarse.lavd[312]).toBeCloseTo(0, 6);
      const refined = {...fixture.settings, timeStep: 0.5};
      run.update(refined);
      const fine = await run.read();
      expect(fine.lavd[312]).toBeCloseTo(0.25, 6);
      compareResult(fine, {...fixture, settings: refined}, 0);
    } finally {
      run.destroy();
    }
  });
});
