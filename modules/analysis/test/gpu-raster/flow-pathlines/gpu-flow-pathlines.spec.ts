// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFlowPathlinesParameterValues,
  GPUFlowPathlines,
  GPUFlowPathlinesTermination,
  type GPUFlowPathlinesProps,
  type GPUFlowPathlinesSettings
} from '../../../src/raster-analysis/flow-pathlines/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getRotationReference, integrateUniformVelocity} from './flow-pathlines-reference';

const NORTH_UP_GRID: GPURasterMetadata = {
  width: 8,
  height: 6,
  affine: [1, 0, 0, 0, -1, 6],
  pixelInterpretation: 'area'
};
const SNAPSHOTS = [0, 1, 3];
const VELOCITIES = [
  [0, 0],
  [2, 0],
  [2, 2]
] as const;
const SEED = [1.5, 1.5] as const;

type VelocityData = {
  values: Float32Array;
  validity?: Uint32Array;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

type TraceInput = Pick<
  GPUFlowPathlinesProps,
  'mode' | 'grid' | 'spatialContext' | 'maximumIterations' | 'releaseCount'
> & {
  settings: GPUFlowPathlinesSettings;
  seeds: Float32Array;
  ribbonSeeds?: Float32Array;
  velocityX: VelocityData;
  velocityY: VelocityData;
};

function makeUniformStack(grid: GPURasterMetadata, values: readonly number[]): Float32Array {
  return Float32Array.from(
    values.flatMap(value => Array<number>(grid.width * grid.height).fill(value))
  );
}

function allocateTrace(device: Device, input: TraceInput) {
  const graph = new GPUCommandGraph(device, {id: 'flow-pathlines-test'});
  const buffers: Buffer[] = [];
  const borrow = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {view: importGraphBuffer(graph, name, buffer, format), buffer};
  };
  const result = <Format extends 'float32x2' | 'float32x4' | 'uint32' | 'uint32x4'>(
    name: string,
    format: Format,
    rows: number
  ) => {
    const components = format === 'uint32' ? 1 : format === 'float32x2' ? 2 : 4;
    const buffer = createOutputBuffer(device, rows * components);
    buffers.push(buffer);
    return {view: importGraphBuffer(graph, name, buffer, format, rows), buffer};
  };
  const band = (name: string, source: VelocityData): GPURasterBufferBand<'float32'> => {
    const {values, validity, noDataValue, scale, offset} = source;
    return {
      id: name,
      format: 'float32',
      storage: {kind: 'buffer', values: borrow(name, 'float32', values).view},
      validity: validity && borrow(`${name}-validity`, 'uint32', validity).view,
      noDataValue,
      scale,
      offset
    };
  };

  try {
    const {grid, mode, releaseCount, maximumIterations, spatialContext, settings} = input;
    const streakline = mode === 'streakline';
    const ribbon = mode === 'ribbon';
    const seedCount = input.seeds.length / 2;
    const slots = streakline ? (releaseCount ?? 0) : maximumIterations + 1;
    const vertexCount = seedCount * slots;
    const timing = borrow('timing', 'float32', getGPUFlowPathlinesParameterValues(settings));
    const positions = ribbon
      ? result('positions', 'float32x4', vertexCount)
      : result('positions', 'float32x2', vertexCount);
    const times = result('times', 'float32x2', vertexCount);
    const validity = result('validity', 'uint32', vertexCount);
    const traceDiagnostics = result(
      'trace-diagnostics',
      'uint32x4',
      streakline ? vertexCount : seedCount
    );
    const lastAcceptedState = streakline
      ? result('last-accepted-state', 'float32x4', vertexCount)
      : undefined;
    const approximation = result('approximation', 'uint32', 1);
    const geometry = ribbon ? result('ribbon-geometry', 'float32x2', vertexCount) : undefined;
    graph.add(
      new GPUFlowPathlines({
        grid,
        mode,
        releaseCount,
        maximumIterations,
        spatialContext,
        temporalContext: {
          axis: {kind: 'irregular'},
          encoding: 'float32-relative',
          epoch: 1000n,
          unit: 'second'
        },
        snapshotCount: settings.snapshotTimes.length,
        parameters: timing.view,
        seeds: borrow('seeds', 'float32x2', input.seeds).view,
        ribbonSeeds:
          input.ribbonSeeds && borrow('partner-seeds', 'float32x2', input.ribbonSeeds).view,
        velocityX: band('velocity-x', input.velocityX),
        velocityY: band('velocity-y', input.velocityY),
        output: {
          positions: positions.view,
          times: times.view,
          validity: validity.view,
          traceDiagnostics: traceDiagnostics.view,
          lastAcceptedState: lastAcceptedState?.view,
          status: {approximation: approximation.view},
          ribbonGeometry: geometry?.view
        }
      })
    );
    const compiled = graph.compile();
    return {
      timing: timing.buffer,
      async submit() {
        submitGraph(device, compiled);
        const [
          positionRows,
          timeRows,
          validRows,
          diagnostics,
          approximationRows,
          geometryRows,
          lastStates
        ] = await Promise.all([
          readFloat32(positions.buffer),
          readFloat32(times.buffer),
          readUint32(validity.buffer),
          readUint32(traceDiagnostics.buffer),
          readUint32(approximation.buffer),
          geometry ? readFloat32(geometry.buffer) : Promise.resolve([]),
          lastAcceptedState ? readFloat32(lastAcceptedState.buffer) : Promise.resolve([])
        ]);
        return {
          positionRows,
          timeRows,
          validRows,
          diagnostics,
          approximationRows,
          geometryRows,
          lastStates
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function expectCoordinates(actual: number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, component) => {
    expect(Number.isFinite(actual[component])).toBe(true);
    expect(Math.abs(actual[component] - value)).toBeLessThan(1e-5);
  });
}

it('splits steps at irregular snapshot times and resets history and diagnostics on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {snapshotTimes: SNAPSHOTS, startTime: 0, endTime: 3, timeStep: 1.5};
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'pathline',
    maximumIterations: 3,
    settings,
    seeds: Float32Array.of(...SEED, 7.5, 1.5),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [-1, 0, 0]), scale: 2, offset: 2},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 2])}
  });
  try {
    const result = await trace.submit();
    const sampleTimes = [0, 1, 2.5, 3];
    expect(result.timeRows.slice(0, 8)).toEqual(sampleTimes.flatMap(time => [time, 0]));
    expect(result.validRows).toEqual([1, 1, 1, 1, 1, 0, 0, 0]);
    expect(result.approximationRows).toEqual([1]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.ReachedEndTime,
      3,
      0,
      1,
      GPUFlowPathlinesTermination.OutsideDomain,
      0,
      0,
      0
    ]);
    for (const [slot, time] of sampleTimes.entries()) {
      expectCoordinates(
        result.positionRows.slice(2 * slot, 2 * slot + 2),
        integrateUniformVelocity(SEED, SNAPSHOTS, VELOCITIES, 0, time)
      );
    }
    expect(result.positionRows.slice(8, 10)).toEqual([7.5, 1.5]);
    expect(result.positionRows.slice(10).every(Number.isNaN)).toBe(true);
    expect(result.timeRows.slice(10).every(Number.isNaN)).toBe(true);

    const badTiming = getGPUFlowPathlinesParameterValues(settings);
    badTiming[5] = badTiming[4];
    trace.timing.write(badTiming);
    const rejected = await trace.submit();
    expect(rejected.approximationRows).toEqual([0]);
    expect(rejected.validRows).toEqual(Array(8).fill(0));
    expect(rejected.positionRows.every(Number.isNaN)).toBe(true);
    expect(rejected.timeRows.every(Number.isNaN)).toBe(true);
    expect(rejected.diagnostics).toEqual([
      GPUFlowPathlinesTermination.InvalidParameters,
      0,
      0,
      0,
      GPUFlowPathlinesTermination.InvalidParameters,
      0,
      0,
      0
    ]);
  } finally {
    trace.destroy();
  }
});

it.each([
  1, 2
])('keeps streakline releases at a common observation time with a budget of %d', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'streakline',
    maximumIterations,
    releaseCount: 4,
    settings: {snapshotTimes: SNAPSHOTS, startTime: 0, endTime: 3, timeStep: 2},
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [0, 2, 2])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 2])}
  });
  try {
    const result = await trace.submit();
    expect(result.approximationRows).toEqual([1]);
    for (const release of [0, 1, 2, 3]) {
      const position = result.positionRows.slice(2 * release, 2 * release + 2);
      const times = result.timeRows.slice(2 * release, 2 * release + 2);
      const diagnostics = result.diagnostics.slice(4 * release, 4 * release + 4);
      const lastState = result.lastStates.slice(4 * release, 4 * release + 4);
      if (release === 0 && maximumIterations === 1) {
        expect(result.validRows[release]).toBe(0);
        expect(position.every(Number.isNaN)).toBe(true);
        expect(times.every(Number.isNaN)).toBe(true);
        expect(diagnostics).toEqual([GPUFlowPathlinesTermination.IterationLimitReached, 1, 1, 0]);
        expectCoordinates(lastState, [
          ...integrateUniformVelocity(SEED, SNAPSHOTS, VELOCITIES, release, 1),
          1,
          release
        ]);
      } else {
        expect(result.validRows[release]).toBe(1);
        expectCoordinates(
          position,
          integrateUniformVelocity(SEED, SNAPSHOTS, VELOCITIES, release, 3)
        );
        expect(times).toEqual([3, release]);
        expect(diagnostics).toEqual([
          GPUFlowPathlinesTermination.ReachedEndTime,
          [2, 1, 1, 0][release],
          0,
          1
        ]);
        expectCoordinates(lastState, [
          ...integrateUniformVelocity(SEED, SNAPSHOTS, VELOCITIES, release, 3),
          3,
          release
        ]);
      }
    }
  } finally {
    trace.destroy();
  }
});

it.each([
  1, -1
])('measures signed ribbon twist in a sheared north-up grid with angular direction %d', async direction => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {...NORTH_UP_GRID, affine: [1, 0.5, 1e10, 0.25, -1, -2e10]};
  const centre = [5.25, -2.625] as const;
  const firstSeed = [centre[0] + 1, centre[1]] as const;
  const secondSeed = [centre[0] + 1, centre[1] + 1] as const;
  const horizontal: number[] = [];
  const vertical: number[] = [];
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const pixelColumn = column + 0.5;
      const pixelRow = row + 0.5;
      horizontal.push(direction * (centre[1] - (0.25 * pixelColumn - pixelRow)));
      vertical.push(direction * (pixelColumn + 0.5 * pixelRow - centre[0]));
    }
  }
  const trace = allocateTrace(device, {
    grid,
    mode: 'ribbon',
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {
        id: 'test-frame',
        kind: 'crs',
        anchor: 'relative-origin',
        origin: [1e10, -2e10],
        precision: 'float32-origin-relative'
      }
    },
    maximumIterations: 2,
    settings: {snapshotTimes: [0, 0.5, 1], startTime: 0, endTime: 1, timeStep: 0.5},
    seeds: Float32Array.of(...firstSeed, ...firstSeed, ...firstSeed),
    ribbonSeeds: Float32Array.of(...secondSeed, ...firstSeed, 100, 100),
    velocityX: {values: Float32Array.of(...horizontal, ...horizontal, ...horizontal)},
    velocityY: {values: Float32Array.of(...vertical, ...vertical, ...vertical)}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual([1, 1, 1, 1, 1, 1, 0, 0, 0]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.ReachedEndTime,
      2,
      0,
      1,
      GPUFlowPathlinesTermination.ReachedEndTime,
      2,
      0,
      1,
      GPUFlowPathlinesTermination.OutsideDomain,
      0,
      0,
      0
    ]);
    expect(result.timeRows.slice(0, 12)).toEqual([0, 0, 0.5, 0, 1, 0, 0, 0, 0.5, 0, 1, 0]);
    for (const slot of [0, 1, 2]) {
      const firstEdge = getRotationReference(centre, firstSeed, 0.5 * direction, slot);
      const secondEdge = getRotationReference(centre, secondSeed, 0.5 * direction, slot);
      expectCoordinates(result.positionRows.slice(4 * slot, 4 * slot + 4), [
        ...firstEdge.position,
        ...secondEdge.position
      ]);
      expectCoordinates(result.geometryRows.slice(2 * slot, 2 * slot + 2), [
        firstEdge.widthScale,
        firstEdge.twist
      ]);
      expectCoordinates(result.positionRows.slice(4 * (slot + 3), 4 * (slot + 4)), [
        ...firstEdge.position,
        ...firstEdge.position
      ]);
      expect(result.geometryRows[2 * (slot + 3)]).toBe(0);
      expect(result.geometryRows[2 * (slot + 3) + 1]).toBeNaN();
    }
    if (direction < 0) expect(result.geometryRows[3]).toBeLessThan(0);
    expect(result.geometryRows.slice(12).every(Number.isNaN)).toBe(true);
  } finally {
    trace.destroy();
  }
});

it.each([
  'mask',
  'sentinel'
] as const)('preserves the valid prefix when a %s invalidates the landing stencil', async missing => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 4,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const velocityX: VelocityData = {values: new Float32Array(8).fill(2)};
  if (missing === 'mask') {
    velocityX.validity = Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 0);
  } else {
    velocityX.noDataValue = -999;
    velocityX.scale = 2;
    velocityX.values.fill(1);
    velocityX.values[7] = velocityX.noDataValue;
  }
  const settings = {snapshotTimes: [0, 1], startTime: 0, endTime: 1, timeStep: 1};
  const trace = allocateTrace(device, {
    grid,
    mode: 'pathline',
    maximumIterations: 1,
    settings,
    seeds: Float32Array.of(0.5, 0.5, 2.5, 0.5),
    velocityX,
    velocityY: {values: new Float32Array(8)}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual([1, 0, 1, 0]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.MissingData,
      0,
      0,
      0,
      GPUFlowPathlinesTermination.MissingData,
      0,
      0,
      0
    ]);
    expect(result.positionRows.slice(0, 2)).toEqual([0.5, 0.5]);
    expect(result.positionRows.slice(4, 6)).toEqual([2.5, 0.5]);
    expect(result.positionRows.slice(2, 4).every(Number.isNaN)).toBe(true);

    trace.timing.write(getGPUFlowPathlinesParameterValues({...settings, endTime: 0}));
    const zeroDuration = await trace.submit();
    expect(zeroDuration.validRows).toEqual([1, 0, 1, 0]);
    expect(zeroDuration.diagnostics).toEqual([
      GPUFlowPathlinesTermination.ReachedEndTime,
      0,
      0,
      1,
      GPUFlowPathlinesTermination.ReachedEndTime,
      0,
      0,
      1
    ]);
  } finally {
    trace.destroy();
  }
});

it('keeps just the seed when the pathline iteration budget is zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'pathline',
    maximumIterations: 0,
    settings: {snapshotTimes: SNAPSHOTS, startTime: 0, endTime: 3, timeStep: 2},
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [0, 2, 2])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 2])}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual([1]);
    expect(result.positionRows).toEqual([...SEED]);
    expect(result.timeRows).toEqual([0, 0]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.IterationLimitReached,
      0,
      1,
      0
    ]);
  } finally {
    trace.destroy();
  }
});

it('continues physical advances even when adjacent output timestamps round to the same tick', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // At 2^24 the next representable float32 timestamp is two ticks away.
  const startTime = 2 ** 24;
  const endTime = startTime + 4;
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'pathline',
    maximumIterations: 2,
    settings: {snapshotTimes: [startTime, endTime], startTime, endTime, timeStep: 0.25},
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [1, 1])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0])}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual([1, 1, 1]);
    expect(result.timeRows).toEqual(Array(6).fill(startTime));
    expect(result.positionRows).toEqual([1.5, 1.5, 1.75, 1.5, 2, 1.5]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.IterationLimitReached,
      2,
      1,
      0
    ]);
  } finally {
    trace.destroy();
  }
});

it('retains sub-ULP displacements in absolute coordinates until publishing the endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 4,
    height: 1,
    pixelInterpretation: 'area',
    affine: [1, 0, 500000, 0, 1, 0]
  };
  const trace = allocateTrace(device, {
    grid,
    mode: 'pathline',
    maximumIterations: 128,
    settings: {snapshotTimes: [0, 1], startTime: 0, endTime: 1, timeStep: 1 / 128},
    seeds: Float32Array.of(500000.5, 0.5),
    velocityX: {values: makeUniformStack(grid, [1, 1])},
    velocityY: {values: makeUniformStack(grid, [0, 0])}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual(Array(129).fill(1));
    expect(result.positionRows.slice(2 * 64, 2 * 64 + 2)).toEqual([500001, 0.5]);
    expect(result.positionRows.slice(-2)).toEqual([500001.5, 0.5]);
    expect(result.timeRows.slice(-2)).toEqual([1, 0]);
    expect(result.diagnostics).toEqual([GPUFlowPathlinesTermination.ReachedEndTime, 128, 0, 1]);
  } finally {
    trace.destroy();
  }
});

it('bounds the physical RK2 step even when the absolute timestamp would round up', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const startTime = 86400;
  const endTime = 86401;
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'pathline',
    maximumIterations: 64,
    settings: {snapshotTimes: [startTime, endTime], startTime, endTime, timeStep: 7 / 512},
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [1, 1])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0])}
  });
  try {
    const result = await trace.submit();
    // 64 physical steps cover exactly 7/8 seconds and 7/8 world units.
    expect(result.validRows).toEqual(Array(65).fill(1));
    expect(result.positionRows.slice(-2)).toEqual([2.375, 1.5]);
    expect(result.timeRows.slice(-2)).toEqual([86400.875, startTime]);
    expect(result.diagnostics).toEqual([
      GPUFlowPathlinesTermination.IterationLimitReached,
      64,
      1,
      0
    ]);
  } finally {
    trace.destroy();
  }
});

it('rejects an entire streakline schedule when adjacent releases round to the same value', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const startTime = 86400;
  const endTime = 86401;
  const settings = {
    snapshotTimes: [startTime, endTime],
    startTime,
    endTime,
    timeStep: 1,
    releaseEndTime: startTime + 0.5
  };
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'streakline',
    maximumIterations: 1,
    releaseCount: 3,
    settings,
    seeds: Float32Array.of(...SEED, 2.5, 2.5),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [0, 0])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0])}
  });
  try {
    const before = await trace.submit();
    expect(before.approximationRows).toEqual([1]);
    expect(before.validRows).toEqual(Array(6).fill(1));
    trace.timing.write(
      getGPUFlowPathlinesParameterValues({
        ...settings,
        releaseEndTime: startTime + 1 / 128
      })
    );

    const rejected = await trace.submit();
    expect(rejected.approximationRows).toEqual([0]);
    expect(rejected.validRows).toEqual(Array(6).fill(0));
    expect(rejected.positionRows.every(Number.isNaN)).toBe(true);
    expect(rejected.timeRows.every(Number.isNaN)).toBe(true);
    expect(rejected.lastStates.every(Number.isNaN)).toBe(true);
    expect(rejected.diagnostics).toEqual(
      Array.from({length: 6}, () => [GPUFlowPathlinesTermination.InvalidParameters, 0, 0, 0]).flat()
    );
  } finally {
    trace.destroy();
  }
});

it('stops releasing before the observation time and advects the last release to the horizon', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'streakline',
    maximumIterations: 2,
    // Exercise a release row written by a lane's second pass through the plan table.
    releaseCount: 65,
    settings: {snapshotTimes: SNAPSHOTS, startTime: 0, endTime: 3, timeStep: 2, releaseEndTime: 2},
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [0, 2, 2])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 2])}
  });
  try {
    const result = await trace.submit();
    expect(result.approximationRows).toEqual([1]);
    expect(result.validRows).toEqual(Array(65).fill(1));
    const releaseTimes = Array.from({length: 65}, (_, slot) => slot / 32);
    expect(result.timeRows).toEqual(releaseTimes.flatMap(release => [3, release]));
    expectCoordinates(
      result.positionRows,
      releaseTimes.flatMap(release => [
        ...integrateUniformVelocity(SEED, SNAPSHOTS, VELOCITIES, release, 3)
      ])
    );
    expect(result.diagnostics.slice(-4)).toEqual([
      GPUFlowPathlinesTermination.ReachedEndTime,
      1,
      0,
      1
    ]);
  } finally {
    trace.destroy();
  }
});

it('distinguishes the midpoint stage from Heun in a spatially and temporally varying field', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 4,
    height: 1,
    pixelInterpretation: 'area',
    affine: [1, 0, 0, 0, 1, 0]
  };
  const trace = allocateTrace(device, {
    grid,
    mode: 'pathline',
    maximumIterations: 1,
    settings: {snapshotTimes: [0, 1], startTime: 0, endTime: 1, timeStep: 1},
    seeds: Float32Array.of(1, 0.5),
    // v(x,t) = (1 + t)x, sampled at the cell centres at t=0 and t=1.
    velocityX: {values: Float32Array.of(0.5, 1.5, 2.5, 3.5, 1, 3, 5, 7)},
    velocityY: {values: makeUniformStack(grid, [0, 0])}
  });
  try {
    const result = await trace.submit();
    expect(result.validRows).toEqual([1, 1]);
    // Midpoint samples x=1.5 at t=0.5, so the final x is 1 + 2.25. Heun would give 3.5.
    expectCoordinates(result.positionRows, [1, 0.5, 3.25, 0.5]);
    expect(result.diagnostics).toEqual([GPUFlowPathlinesTermination.ReachedEndTime, 1, 0, 1]);
  } finally {
    trace.destroy();
  }
});

it('accepts wide pathline windows that need only finite adjacent snapshot intervals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bound = Math.fround(3e38);
  const trace = allocateTrace(device, {
    grid: NORTH_UP_GRID,
    mode: 'pathline',
    maximumIterations: 2,
    settings: {
      snapshotTimes: [-bound, 0, bound],
      startTime: -bound,
      endTime: bound,
      timeStep: bound
    },
    seeds: Float32Array.of(...SEED),
    velocityX: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 0])},
    velocityY: {values: makeUniformStack(NORTH_UP_GRID, [0, 0, 0])}
  });
  try {
    const result = await trace.submit();
    expect(result.approximationRows).toEqual([1]);
    expect(result.validRows).toEqual([1, 1, 1]);
    expect(result.positionRows).toEqual([...SEED, ...SEED, ...SEED]);
    expect(result.timeRows).toEqual([-bound, -bound, 0, -bound, bound, -bound]);
    expect(result.diagnostics).toEqual([GPUFlowPathlinesTermination.ReachedEndTime, 2, 0, 1]);
  } finally {
    trace.destroy();
  }
});
