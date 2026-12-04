// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUForcingScheduleParameterValues,
  GPUForcingSchedule,
  type GPUForcingScheduleProps
} from '../../../src/gpu-terrain/forcing-schedule/index';
import {GPUTerrainSurfaceRunoff} from '../../../src/gpu-terrain/surface-runoff/gpu-terrain-surface-runoff';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/surface-runoff/terrain-surface-runoff-parameters';
import {GPURasterTracerTransport} from '../../../src/gpu-terrain/tracer-transport/gpu-raster-tracer-transport';
import {getGPURasterTracerTransportParameterValues} from '../../../src/gpu-terrain/tracer-transport/raster-tracer-transport-parameters';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  INITIAL_RAIN_COLUMN,
  RAINFALL_SCHEDULE,
  sampleForcingOnCPU,
  stepRainColumnOnCPU,
  type ForcingOracle
} from './forcing-schedule-oracle';

function createFixture(
  device: Device,
  schedule: ForcingOracle,
  grid: GPURasterMetadata,
  options: {unit?: string; prefix?: number; packElapsedAndValues?: boolean} = {}
) {
  const graph = new GPUCommandGraph(device, {id: 'forcing-schedule-test'});
  const buffers: Buffer[] = [];
  function allocate<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number,
    initial?: ArrayLike<number>,
    prefix = 0
  ) {
    const buffer = createOutputBuffer(device, length + prefix);
    buffers.push(buffer);
    const imported = importGraphBuffer(graph, name, buffer, format, length + prefix);
    const view =
      prefix === 0
        ? imported
        : graph.createDataView(imported.buffer, {
            format,
            length,
            byteOffset: prefix * Uint32Array.BYTES_PER_ELEMENT
          });
    const write = (values: ArrayLike<number>) => {
      const ArrayType = format === 'float32' ? Float32Array : Uint32Array;
      buffer.write(ArrayType.from(values), view.byteOffset);
    };
    const readRaw = () => (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
    if (initial) write(initial);
    return {view, write, readRaw, read: async () => (await readRaw()).slice(prefix)};
  }

  try {
    const {prefix = 0, unit = 'm/s'} = options;
    const knotCount = schedule.timestamps.length;
    const {cellCount} = schedule;
    const sourceValues = schedule.fields.flat();
    const timestamps = allocate('timestamps', 'float32', knotCount, schedule.timestamps, prefix);
    const values = allocate('source-values', 'float32', sourceValues.length, sourceValues, prefix);
    const sourceValidity = schedule.validity?.flat();
    const validity =
      sourceValidity &&
      allocate('source-validity', 'uint32', sourceValidity.length, sourceValidity, prefix);
    const parameters = allocate('elapsed-parameter', 'float32', 1, undefined, prefix);
    const packed = options.packElapsedAndValues
      ? allocate('time-and-values', 'float32', cellCount + 1, undefined, prefix)
      : undefined;
    const sampledValues = packed
      ? {
          view: graph.createDataView(packed.view.buffer, {
            format: 'float32',
            length: cellCount,
            byteOffset: packed.view.byteOffset + Float32Array.BYTES_PER_ELEMENT
          }),
          read: async () => (await packed.read()).slice(1),
          readRaw: packed.readRaw
        }
      : allocate('sampled-values', 'float32', cellCount, undefined, prefix);
    const sampledValidity = allocate('sampled-validity', 'uint32', cellCount, undefined, prefix);
    const elapsedTime = packed
      ? {
          view: graph.createDataView(packed.view.buffer, {
            format: 'float32',
            length: 1,
            byteOffset: packed.view.byteOffset
          }),
          read: async () => (await packed.read()).slice(0, 1)
        }
      : allocate('sampled-elapsed-time', 'float32', 1, undefined, prefix);
    const invalidCount = allocate('sampled-invalid-count', 'uint32', 1, undefined, prefix);
    const complete = allocate('sampled-complete', 'uint32', 1, undefined, prefix);
    const contributor = new GPUForcingSchedule({
      grid,
      temporalContext: {
        encoding: 'float32-relative',
        epoch: 1_800_000_000n,
        unit: 'second',
        axis: {kind: 'irregular'}
      },
      unit,
      interpolation: schedule.interpolation,
      layout: sourceValues.length === knotCount ? 'scalar' : 'gridded',
      timestamps: timestamps.view,
      values: values.view,
      validity: validity?.view,
      parameters: parameters.view,
      output: {
        values: sampledValues.view,
        validity: sampledValidity.view,
        elapsedTime: elapsedTime.view,
        status: {invalidCount: invalidCount.view, complete: complete.view}
      }
    });
    graph.add(contributor);
    return {
      graph,
      allocate,
      contributor,
      timestamps,
      parameters,
      sampledValues,
      sampledValidity,
      async readSample() {
        return {
          values: await sampledValues.read(),
          validity: await sampledValidity.read(),
          elapsedTime: (await elapsedTime.read())[0],
          invalidCount: (await invalidCount.read())[0],
          complete: (await complete.read())[0]
        };
      },
      destroy: () => buffers.forEach(buffer => buffer.destroy())
    };
  } catch (error) {
    buffers.forEach(buffer => buffer.destroy());
    throw error;
  }
}

const UNIT_GRID = {
  width: 1,
  height: 1,
  affine: [1, 0, 0, 0, -1, 1],
  pixelInterpretation: 'area'
} as const;

function expectMatchesSample(
  actual: ReturnType<typeof sampleForcingOnCPU>,
  expected: ReturnType<typeof sampleForcingOnCPU>
) {
  expect(actual.elapsedTime).toBe(expected.elapsedTime);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.invalidCount).toBe(expected.invalidCount);
  expect(actual.complete).toBe(expected.complete);
  expect(actual.values).toHaveLength(expected.values.length);
  for (const [cell, value] of expected.values.entries()) {
    const result = actual.values[cell];
    if (Number.isNaN(value)) {
      expect(result).toBeNaN();
    } else {
      expect(Number.isFinite(result)).toBe(true);
      expect(Math.abs(result - value)).toBeLessThanOrEqual(3e-7 * Math.max(1, Math.abs(value)));
    }
  }
}

it('samples a time-major raster with masked endpoints, signed extrema and nonzero view offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximum = Math.fround(3.4028234663852886e38);
  const schedule: ForcingOracle = {
    timestamps: [1, 3, 7],
    fields: [
      [2, 4, -maximum, 10],
      [10, 20, maximum, 12],
      [26, 36, 100, Infinity]
    ],
    validity: [
      [1, 0, 2, 1],
      [1, 1, 1, 1],
      [1, 1, 0, 1]
    ],
    cellCount: 4,
    interpolation: 'linear'
  };
  const fixture = createFixture(
    device,
    schedule,
    {
      ...UNIT_GRID,
      width: 2,
      height: 2,
      affine: [1, 1 / 4, 5, 0, -2, 8]
    },
    {prefix: 3}
  );
  try {
    const compiled = fixture.graph.compile();
    try {
      expect(fixture.contributor.raster.metadata.affine).toEqual([1, 1 / 4, 5, 0, -2, 8]);
      for (const time of [0, 1, 2, 3, 4, 7, 8, NaN, -1, 3, 3]) {
        fixture.parameters.write([time]);
        submitGraph(device, compiled, undefined);
        expectMatchesSample(await fixture.readSample(), sampleForcingOnCPU(schedule, time));
      }
      expect((await fixture.sampledValues.readRaw()).slice(0, 3)).toEqual([0, 0, 0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('revalidates the whole axis and clears every cell after a late duplicate knot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const timestamps = Array.from({length: 257}, (_, index) => index);
  const schedule: ForcingOracle = {
    timestamps,
    fields: timestamps.map(time => [time + 1]),
    interpolation: 'hold',
    cellCount: 257
  };
  const fixture = createFixture(device, schedule, {...UNIT_GRID, width: 257});
  try {
    const compiled = fixture.graph.compile();
    try {
      const malformed = [...timestamps.slice(0, -1), 255];
      for (const axis of [timestamps, malformed, timestamps]) {
        fixture.timestamps.write(axis);
        // The requested knot is in the first workgroup. The invalid duplicate is in the second.
        fixture.parameters.write([2.5]);
        submitGraph(device, compiled, undefined);
        expectMatchesSample(
          await fixture.readSample(),
          sampleForcingOnCPU({...schedule, timestamps: axis}, 2.5)
        );
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the encoded hold query and writes disjoint outputs in the same alignment window', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const schedule: ForcingOracle = {
    timestamps: [0, 1],
    fields: [[3], [7]],
    cellCount: 1,
    interpolation: 'hold'
  };
  const fixture = createFixture(device, schedule, UNIT_GRID, {packElapsedAndValues: true});
  try {
    const compiled = fixture.graph.compile();
    try {
      const roundingQuery = 1 - 2 ** -26;
      fixture.parameters.write(getGPUForcingScheduleParameterValues({elapsedTime: roundingQuery}));
      submitGraph(device, compiled, undefined);
      expectMatchesSample(await fixture.readSample(), sampleForcingOnCPU(schedule, roundingQuery));
      expect(await fixture.sampledValues.readRaw()).toEqual([1, 7]);

      // Raw uploads can contain times that the host packer refuses.
      fixture.parameters.write([2 ** -127]);
      submitGraph(device, compiled, undefined);
      expectMatchesSample(await fixture.readSample(), sampleForcingOnCPU(schedule, 2 ** -127));
      const invalidAxis = [2 ** -127, 1];
      fixture.timestamps.write(invalidAxis);
      fixture.parameters.write([1]);
      submitGraph(device, compiled, undefined);
      expectMatchesSample(
        await fixture.readSample(),
        sampleForcingOnCPU({...schedule, timestamps: invalidAxis}, 1)
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('reports an unsupported interior weight after a valid sample and recovers at exact knots', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const schedule: ForcingOracle = {
    timestamps: [0, 2 ** 100],
    fields: [[0], [2 ** 126]],
    cellCount: 1,
    interpolation: 'linear'
  };
  const fixture = createFixture(device, schedule, UNIT_GRID);
  try {
    const compiled = fixture.graph.compile();
    try {
      for (const time of [2 ** -25, 2 ** -27, 0, 2 ** 100]) {
        fixture.parameters.write([time]);
        submitGraph(device, compiled, undefined);
        const actual = await fixture.readSample();
        expectMatchesSample(actual, sampleForcingOnCPU(schedule, time));
        if (time === 2 ** -27) {
          expect(actual).toEqual({
            values: [NaN],
            validity: [0],
            elapsedTime: time,
            invalidCount: 1,
            complete: 0
          });
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it.each<GPUForcingScheduleProps['interpolation']>([
  'hold',
  'linear'
])('feeds %s rainfall into a fixed runoff step and leaves elapsed time and storage unchanged on refusal', async interpolation => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const schedule = {...RAINFALL_SCHEDULE, interpolation};
  const fixture = createFixture(device, schedule, UNIT_GRID);
  const {allocate, graph, contributor} = fixture;
  try {
    const depth = allocate('depth', 'float32', 1, [INITIAL_RAIN_COLUMN.depth]);
    const remainder = allocate('depth-remainder', 'float32', 1, [0]);
    const maximum = allocate('maximum-depth', 'float32', 1, [INITIAL_RAIN_COLUMN.depth]);
    const faceCount = getGPUTerrainSurfaceRunoffFaceCount(1, 1);
    const faces = allocate('face-discharge', 'float32', faceCount, [0, 0, 0, 0]);
    const elevation = allocate('elevation', 'float32', 1, [0]);
    const runoffParameters = allocate(
      'runoff-parameters',
      'float32',
      GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
    );
    const stepCount = allocate('runoff-iteration-count', 'uint32', 1);
    const complete = allocate('runoff-complete', 'uint32', 1);
    const cflExceeded = allocate('runoff-cfl-exceeded', 'uint32', 1);
    const advanced = allocate('runoff-simulated-time', 'float32', 1);
    const rainIn = allocate('runoff-rain-in', 'float32', 1);
    const stored = allocate('runoff-stored', 'float32', 1);
    const residual = allocate('runoff-residual', 'float32', 1);
    graph.add(
      new GPUTerrainSurfaceRunoff({
        grid: contributor.raster.metadata,
        rainfall: contributor.band,
        elevation: {
          id: 'elevation',
          format: 'float32',
          storage: {kind: 'buffer', values: elevation.view}
        },
        timeStepping: 'fixed',
        stepCount: 1,
        parameters: runoffParameters.view,
        state: {
          depth: depth.view,
          depthRemainder: remainder.view,
          maximumDepth: maximum.view,
          faceDischarge: faces.view
        },
        output: {
          velocityMagnitude: allocate('velocity', 'float32', 1).view,
          validity: allocate('runoff-validity', 'uint32', 1).view,
          status: {
            complete: complete.view,
            approximation: allocate('runoff-approximation', 'uint32', 1).view,
            iterationCount: stepCount.view,
            validity: allocate('runoff-status-validity', 'uint32', 1).view,
            cflExceeded: cflExceeded.view,
            simulatedTime: advanced.view,
            lastTimeStep: allocate('runoff-duration', 'float32', 1).view,
            massBalance: {
              initialStorage: allocate('runoff-initial-storage', 'float32', 1).view,
              rainIn: rainIn.view,
              infiltrationLoss: allocate('runoff-infiltration', 'float32', 1).view,
              outflow: allocate('runoff-outflow', 'float32', 1).view,
              stored: stored.view,
              residual: residual.view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      let reference = INITIAL_RAIN_COLUMN;
      let elapsedTime = 0;
      // Reach the middle knot, refuse and retry, then continue beyond the last knot.
      for (const duration of [1 / 8, 1 / 8, 1 / 2, 1 / 8, 1 / 8, 1 / 8, 1 / 8, 1 / 8]) {
        const fallbackRainfallRate = elapsedTime === 3 / 4 ? 1 / 128 : undefined;
        const expected = stepRainColumnOnCPU(schedule, reference, duration, fallbackRainfallRate);
        fixture.parameters.write(getGPUForcingScheduleParameterValues({elapsedTime}));
        runoffParameters.write(
          getGPUTerrainSurfaceRunoffParameterValues(
            {
              timeStep: duration,
              courantFactor: 1,
              manningRoughness: 0,
              rainfallRate: fallbackRainfallRate
            },
            UNIT_GRID
          )
        );
        submitGraph(device, compiled, undefined);
        const sampled = await fixture.readSample();
        expectMatchesSample(sampled, expected.sampled);
        expect(await stepCount.read()).toEqual([Number(expected.accepted)]);
        expect(await complete.read()).toEqual([Number(expected.accepted)]);
        expect(await cflExceeded.read()).toEqual([Number(!expected.accepted)]);
        const rainVolume = await rainIn.read();
        expect(rainVolume).toEqual([expected.rainIn]);
        if (elapsedTime > 1 / 2) {
          expect(sampled).toMatchObject({complete: 0, invalidCount: 1, validity: [0]});
          expect(rainVolume).toEqual([elapsedTime === 3 / 4 ? 1 / 1024 : 0]);
        }
        expect(await advanced.read()).toEqual([expected.advanced]);
        expect(await faces.read()).toEqual([0, 0, 0, 0]);
        const actualDepth = (await depth.read())[0] + (await remainder.read())[0];
        expect(actualDepth).toBeCloseTo(expected.state.depth, 7);
        expect((await stored.read())[0]).toBeCloseTo(expected.state.depth, 7);
        expect((await residual.read())[0]).toBeCloseTo(0, 7);
        elapsedTime += (await advanced.read())[0];
        reference = expected.state;
        expect(elapsedTime).toBe(reference.elapsedTime);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the sampled depth and borrowed validity in a nonzero tracer flux', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {...UNIT_GRID, width: 3};
  const schedule: ForcingOracle = {
    timestamps: [2],
    fields: [[2, 4, 8]],
    validity: [[1, 1, 0]],
    cellCount: 3,
    interpolation: 'linear'
  };
  const fixture = createFixture(device, schedule, grid, {unit: 'm'});
  const {allocate, contributor, graph} = fixture;
  try {
    expect(contributor.band.validity).toBe(fixture.sampledValidity.view);
    const parameters = getGPURasterTracerTransportParameterValues({timeStep: 1 / 8}, grid);
    const mass = allocate('initial-tracer-mass', 'float32', 3, [6, 5, 7]);
    const resultMass = allocate('result-tracer-mass', 'float32', 3);
    const concentration = allocate('tracer-concentration', 'float32', 3);
    const validity = allocate('tracer-validity', 'uint32', 3);
    const totalMass = allocate('tracer-total-mass-ledger', 'float32', 1);
    graph.add(
      new GPURasterTracerTransport({
        grid,
        depth: contributor.band,
        mass: mass.view,
        maximumIterations: 1,
        faceDischargeX: allocate('tracer-faces-x', 'float32', 4, [0, 1, 0, 0]).view,
        faceDischargeY: allocate('tracer-faces-y', 'float32', 6, [0, 0, 0, 0, 0, 0]).view,
        parameters: allocate('tracer-parameters', 'float32', parameters.length, parameters).view,
        output: {
          mass: resultMass.view,
          concentration: concentration.view,
          validity: validity.view,
          status: {
            complete: allocate('tracer-complete', 'uint32', 1).view,
            approximation: allocate('tracer-approximation', 'uint32', 1).view,
            iterationCount: allocate('tracer-iterations', 'uint32', 1).view,
            converged: allocate('tracer-converged', 'uint32', 1).view,
            iterationLimitReached: allocate('tracer-iteration-limit', 'uint32', 1).view,
            validity: allocate('tracer-status-validity', 'uint32', 1).view,
            boundViolationCount: allocate('tracer-bound-violations', 'uint32', 1).view,
            simulatedTime: allocate('tracer-simulated-time', 'float32', 1).view,
            massBalance: {
              initialMass: allocate('tracer-initial-mass-ledger', 'float32', 1).view,
              totalMass: totalMass.view,
              inflow: allocate('tracer-inflow', 'float32', 1).view,
              outflow: allocate('tracer-outflow', 'float32', 1).view,
              reactionLoss: allocate('tracer-reaction-loss', 'float32', 1).view,
              residual: allocate('tracer-residual', 'float32', 1).view
            }
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      for (const time of [2, 3, 2]) {
        fixture.parameters.write([time]);
        submitGraph(device, compiled, undefined);
        const expected = sampleForcingOnCPU(schedule, time);
        expectMatchesSample(await fixture.readSample(), expected);
        // Upwind donor concentration is 6 / 2. One cubic meter per second for 1/8 second
        // moves 3/8 of a mass unit from the first cell into the second, over unit areas.
        const hasWetPair = time === 2;
        expect(await resultMass.read()).toEqual(hasWetPair ? [45 / 8, 43 / 8, 7] : [6, 5, 7]);
        expect(await concentration.read()).toEqual(
          hasWetPair ? [45 / 16, 43 / 32, NaN] : [NaN, NaN, NaN]
        );
        expect(await validity.read()).toEqual(expected.validity);
        expect(await totalMass.read()).toEqual([18]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
