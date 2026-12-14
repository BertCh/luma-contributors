// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterInundationRecord,
  type GPURasterInundationRecordProps
} from '../../../src/gpu-terrain/inundation-record/gpu-raster-inundation-record';
import {
  getGPURasterInundationRecordParameterValues,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  GPU_RASTER_INUNDATION_RECORD_VALIDITY
} from '../../../src/gpu-terrain/inundation-record/inundation-record-parameters';
import {
  GPUTerrainSurfaceRunoff,
  getGPUTerrainSurfaceRunoffFaceCount,
  getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '../../../src/gpu-terrain/surface-runoff';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeInundationRecordOnCPU,
  getRitterArrivalSteps,
  getRitterInundationFrames,
  getSyntheticInundationFrames,
  type InundationOracleCell,
  type InundationOracleFrame
} from './inundation-record-oracle';

const GUARD = 173;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const MAXIMUM_FLOAT32_SPACING = 2 ** 104;
const FLOAT_KEYS = [
  'maximumDepth',
  'durationSeconds',
  'peakSpeed',
  'peakMomentumFlux',
  'peakHazardRating'
] as const;

class TestResources {
  private readonly resources: {destroy(): void}[] = [];

  own<Resource extends {destroy(): void}>(resource: Resource): Resource {
    this.resources.push(resource);
    return resource;
  }

  destroy(): void {
    const failures: unknown[] = [];
    for (const resource of this.resources.reverse()) {
      try {
        resource.destroy();
      } catch (error) {
        failures.push(error);
      }
    }
    if (failures.length) throw new AggregateError(failures, 'Inundation test cleanup failed');
  }
}

function allocateRasterView<Format extends 'float32' | 'uint32'>(
  graph: GPUCommandGraph,
  resources: TestResources,
  id: string,
  format: Format,
  length: number
) {
  const buffer = resources.own(createOutputBuffer(graph.device, length));
  const view = importGraphBuffer(graph, id, buffer, format, length);
  return {buffer, view};
}

function createInundationGraphs(
  resources: TestResources,
  device: Device,
  grid: GPURasterMetadata,
  options: {
    input?: (
      graph: GPUCommandGraph
    ) => Pick<GPURasterInundationRecordProps, 'depth' | 'velocityMagnitude'>;
    depthCalibration?: {scale: number; offset?: number};
  } = {}
) {
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device, {id: 'inundation-step'});
  const resetGraph = new GPUCommandGraph(device, {id: 'inundation-reset'});
  const depth = allocateRasterView(graph, resources, 'depth', 'float32', cellCount);
  const speed = allocateRasterView(graph, resources, 'speed', 'float32', cellCount);
  const depthMask = allocateRasterView(graph, resources, 'depth-mask', 'uint32', cellCount);
  const speedMask = allocateRasterView(graph, resources, 'speed-mask', 'uint32', cellCount);
  const statistics = resources.own(createOutputBuffer(device, 6 * cellCount + 2));
  const steps = resources.own(createOutputBuffer(device, 2 * cellCount + 2));
  const validity = resources.own(createOutputBuffer(device, cellCount + 2));
  // Use nonzero offsets and canaries, including for every reset binding.
  statistics.write(Float32Array.from({length: 6 * cellCount + 2}, () => GUARD));
  steps.write(Uint32Array.from({length: 2 * cellCount + 2}, () => GUARD));
  validity.write(Uint32Array.from({length: cellCount + 2}, () => GUARD));
  const parameters = resources.own(
    new GPUParameterBuffer(device, {
      id: 'inundation-parameters',
      format: 'uint32',
      length: GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH
    })
  );

  function bindOutput(target: GPUCommandGraph) {
    const bind = <Format extends 'float32' | 'uint32'>(
      name: string,
      buffer: typeof statistics,
      format: Format,
      length: number
    ): GraphDataView<Format> => {
      const {buffer: handle} = importGraphBuffer(target, name, buffer, format, length + 2);
      return target.createDataView(handle, {
        format,
        length,
        byteOffset: Uint32Array.BYTES_PER_ELEMENT
      });
    };
    return {
      statistics: bind('statistics', statistics, 'float32', 6 * cellCount),
      steps: bind('steps', steps, 'uint32', 2 * cellCount),
      validity: bind('validity', validity, 'uint32', cellCount)
    };
  }

  const depthCalibration = options.depthCalibration ?? {scale: 0.5};
  const bands = options.input?.(graph) ?? {
    depth: makeGPURasterBand(depth.view, grid, {
      validity: depthMask.view,
      noDataValue: 99,
      ...depthCalibration
    }),
    velocityMagnitude: makeGPURasterBand(speed.view, grid, {validity: speedMask.view})
  };
  const producer = new GPURasterInundationRecord({
    grid,
    ...bands,
    parameters: parameters.importToGraph(graph),
    output: bindOutput(graph)
  });
  graph.add(producer);
  const compiled = resources.own(graph.compile());

  // The reset pass only binds outputs. Import those same caller buffers into its own graph.
  resetGraph.add(
    GPURasterInundationRecord.getResetCommandNodes(resetGraph, bindOutput(resetGraph))
  );
  const compiledReset = resources.own(resetGraph.compile());

  return {
    reset: () => submitGraph(device, compiledReset),
    writeParameters: (words: Uint32Array) => parameters.write(words),
    submit: () => submitGraph(device, compiled),
    addFrame(frame: InundationOracleFrame, rawDepth?: readonly number[]) {
      // Encode calibrated depths in their raw units for the declared band.
      const {scale, offset = 0} = depthCalibration;
      depth.buffer.write(
        Float32Array.from(rawDepth ?? frame.depth.map(value => (value - offset) / scale))
      );
      speed.buffer.write(Float32Array.from(frame.speed));
      depthMask.buffer.write(Uint32Array.from(frame.depthValidity ?? Array(cellCount).fill(1)));
      speedMask.buffer.write(Uint32Array.from(frame.speedValidity ?? Array(cellCount).fill(1)));
      parameters.write(getGPURasterInundationRecordParameterValues(frame));
      submitGraph(device, compiled);
    },
    async readDurationRemainder(): Promise<number[]> {
      const planes = await readFloat32(statistics);
      return planes.slice(1 + 5 * cellCount, 1 + 6 * cellCount);
    },
    async read(): Promise<InundationOracleCell[]> {
      const [floatPlanes, stepPlanes, flags] = await Promise.all([
        readFloat32(statistics),
        readUint32(steps),
        readUint32(validity)
      ]);
      for (const values of [floatPlanes, stepPlanes, flags]) {
        expect(values[0]).toBe(GUARD);
        expect(values.at(-1)).toBe(GUARD);
      }
      return Array.from({length: cellCount}, (_, cell) => ({
        maximumDepth: floatPlanes[1 + cell],
        durationSeconds: floatPlanes[1 + cellCount + cell],
        peakSpeed: floatPlanes[1 + 2 * cellCount + cell],
        peakMomentumFlux: floatPlanes[1 + 3 * cellCount + cell],
        peakHazardRating: floatPlanes[1 + 4 * cellCount + cell],
        firstArrivalStep: stepPlanes[1 + cell],
        durationSteps: stepPlanes[1 + cellCount + cell],
        validity: flags[1 + cell]
      }));
    }
  };
}

function expectRecord(actual: InundationOracleCell[], expected: InundationOracleCell[]): void {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((cell, index) => {
    const reference = expected[index];
    expect(cell.firstArrivalStep, `arrival for cell ${index}`).toBe(reference.firstArrivalStep);
    expect(cell.durationSteps, `duration steps for cell ${index}`).toBe(reference.durationSteps);
    expect(cell.validity, `validity for cell ${index}`).toBe(reference.validity);
    for (const name of FLOAT_KEYS) {
      expect(Number.isFinite(cell[name]), `${name} for cell ${index}`).toBe(true);
      expect(
        Math.abs(cell[name] - reference[name]),
        `${name} for cell ${index}`
      ).toBeLessThanOrEqual(1e-6 + 2e-6 * Math.abs(reference[name]));
    }
  });
}

it('replays variable steps against the CPU reference and resets the persistent record independently', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(
      resources,
      device,
      makeGPURasterMetadata({width: 2, height: 2})
    );
    const synthetic = getSyntheticInundationFrames();
    const invalid: InundationOracleFrame = {
      ...synthetic[2],
      stepIndex: 16_777_220,
      depth: [NaN, NaN, -2, 4],
      speed: [2, 2, 2, -1],
      depthValidity: undefined
    };
    simulation.reset();
    expectRecord(await simulation.read(), computeInundationRecordOnCPU(4, []));
    synthetic.forEach(frame => simulation.addFrame(frame));
    expectRecord(await simulation.read(), computeInundationRecordOnCPU(4, synthetic));
    // The second raw sample is the nodata sentinel and must be skipped before calibration.
    simulation.addFrame(invalid, [NaN, 99, -4, 8]);
    expectRecord(await simulation.read(), computeInundationRecordOnCPU(4, [...synthetic, invalid]));

    // Put valid data in the inputs before submitting malformed raw controls.
    const nextFrame = {...synthetic[0], stepIndex: 16_777_221};
    simulation.addFrame(nextFrame);
    const before = computeInundationRecordOnCPU(4, [...synthetic, invalid, nextFrame]);
    expectRecord(await simulation.read(), before);
    const badWords = getGPURasterInundationRecordParameterValues(nextFrame);
    badWords[0] = 0xffffffff;
    simulation.writeParameters(badWords);
    simulation.submit();
    expectRecord(
      await simulation.read(),
      before.map(cell => ({...cell, validity: 0}))
    );

    simulation.reset();
    expectRecord(await simulation.read(), computeInundationRecordOnCPU(4, []));
    const maxStep = {...synthetic[0], stepIndex: 0xfffffffe};
    simulation.addFrame(maxStep);
    expectRecord(await simulation.read(), computeInundationRecordOnCPU(4, [maxStep]));
  } finally {
    resources.destroy();
  }
});

it('records the analytic Ritter front on both rows in affine order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    ...makeGPURasterMetadata({width: 3, height: 2}),
    affine: [8, 24, -14, 0, -8, 16]
  };
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(resources, device, grid);
    simulation.reset();
    const frames = getRitterInundationFrames();
    frames.forEach(frame => simulation.addFrame(frame));
    const actual = await simulation.read();
    expectRecord(actual, computeInundationRecordOnCPU(6, frames));
    expect(actual.map(cell => cell.firstArrivalStep)).toEqual(getRitterArrivalSteps());
  } finally {
    resources.destroy();
  }
});

it('borrows a one-step runoff depth, velocity and validity without repacking the rasters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 3, height: 1, cellSize: 1});
  const resources = new TestResources();
  try {
    const runoffGraph = new GPUCommandGraph(device, {id: 'inundation-runoff'});
    const allocate = <Format extends 'float32' | 'uint32'>(
      id: string,
      format: Format,
      length: number
    ) => allocateRasterView(runoffGraph, resources, id, format, length);
    const float = (id: string) => allocate(id, 'float32', 1);
    const word = (id: string) => allocate(id, 'uint32', 1);
    const elevation = allocate('elevation', 'float32', 3);
    const elevationValidity = allocate('elevation-validity', 'uint32', 3);
    const depth = allocate('depth', 'float32', 3);
    const speed = allocate('speed', 'float32', 3);
    const runoffValidity = allocate('runoff-validity', 'uint32', 3);
    const complete = word('complete');
    const iterationCount = word('iteration-count');
    const lastTimeStep = float('last-time-step');
    const runoffParameters = resources.own(
      new GPUParameterBuffer(device, {
        id: 'runoff-parameters',
        format: 'float32',
        length: GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
        values: getGPUTerrainSurfaceRunoffParameterValues(
          {timeStep: 0.1, manningRoughness: 0},
          grid
        )
      })
    );
    elevation.buffer.write(Float32Array.of(0.05, 0, 0));
    elevationValidity.buffer.write(Uint32Array.of(1, 1, 0));
    depth.buffer.write(Float32Array.of(0.5, 0.25, 0));
    runoffGraph.add(
      new GPUTerrainSurfaceRunoff({
        grid,
        elevation: makeGPURasterBand(elevation.view, grid, {validity: elevationValidity.view}),
        parameters: runoffParameters.importToGraph(runoffGraph),
        stepCount: 1,
        state: {
          depth: depth.view,
          depthRemainder: allocate('depth-remainder', 'float32', 3).view,
          faceDischarge: allocate(
            'face-discharge',
            'float32',
            getGPUTerrainSurfaceRunoffFaceCount(3, 1)
          ).view,
          maximumDepth: allocate('runoff-maximum-depth', 'float32', 3).view
        },
        output: {
          velocityMagnitude: speed.view,
          validity: runoffValidity.view,
          status: {
            complete: complete.view,
            approximation: word('approximation').view,
            iterationCount: iterationCount.view,
            validity: word('status-validity').view,
            cflExceeded: word('cfl-exceeded').view,
            simulatedTime: float('simulated-time').view,
            lastTimeStep: lastTimeStep.view,
            massBalance: {
              initialStorage: float('initial-storage').view,
              rainIn: float('rain-in').view,
              infiltrationLoss: float('infiltration-loss').view,
              outflow: float('outflow').view,
              stored: float('stored').view,
              residual: float('residual').view
            }
          }
        }
      })
    );
    const compiledRunoff = resources.own(runoffGraph.compile());
    const recorder = createInundationGraphs(resources, device, grid, {
      input: recordGraph => {
        const validity = importGraphBuffer(
          recordGraph,
          'flow-validity',
          runoffValidity.buffer,
          'uint32',
          3
        );
        return {
          depth: makeGPURasterBand(
            importGraphBuffer(recordGraph, 'flow-depth', depth.buffer, 'float32', 3),
            grid,
            {validity}
          ),
          velocityMagnitude: makeGPURasterBand(
            importGraphBuffer(recordGraph, 'flow-speed', speed.buffer, 'float32', 3),
            grid,
            {validity}
          )
        };
      }
    });
    recorder.reset();
    submitGraph(device, compiledRunoff);
    // Check the actual accepted step and elapsed seconds before recording the borrowed views.
    expect(await readUint32(complete.buffer)).toEqual([1]);
    expect(await readUint32(iterationCount.buffer)).toEqual([1]);
    const [timeStepSeconds] = await readFloat32(lastTimeStep.buffer);
    recorder.writeParameters(
      getGPURasterInundationRecordParameterValues({stepIndex: 0, timeStepSeconds})
    );
    recorder.submit();
    const expected = computeInundationRecordOnCPU(3, [
      {
        stepIndex: 0,
        timeStepSeconds,
        depth: await readFloat32(depth.buffer),
        speed: await readFloat32(speed.buffer),
        depthValidity: [1, 1, 0]
      }
    ]);
    expect(expected[0].peakSpeed).toBeGreaterThan(0);
    expect(expected[1].peakSpeed).toBeGreaterThan(0);
    expectRecord(await recorder.read(), expected);
  } finally {
    resources.destroy();
  }
});

it('records a wet arrival with masked speed and treats the packed threshold as equality', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(
      resources,
      device,
      makeGPURasterMetadata({width: 1, height: 1})
    );
    const wet = {
      stepIndex: 0,
      timeStepSeconds: 1,
      wetDepthThreshold: 0.5,
      depth: [2],
      speed: [100],
      speedValidity: [0]
    };
    simulation.reset();
    simulation.addFrame(wet);
    expectRecord(await simulation.read(), [
      {
        maximumDepth: 2,
        firstArrivalStep: 0,
        durationSteps: 1,
        durationSeconds: 1,
        peakSpeed: 0,
        peakMomentumFlux: 0,
        peakHazardRating: 0,
        validity:
          GPU_RASTER_INUNDATION_RECORD_VALIDITY.depth |
          GPU_RASTER_INUNDATION_RECORD_VALIDITY.duration
      }
    ]);
    const shallow = {...wet, stepIndex: 1, depth: [0.25], speed: [1], speedValidity: [1]};
    simulation.addFrame(shallow);
    const history = await simulation.read();
    expectRecord(history, computeInundationRecordOnCPU(1, [wet, shallow]));
    expect(history[0].firstArrivalStep).toBe(0);

    simulation.reset();
    const rounded = {...shallow, stepIndex: 0, depth: [1], wetDepthThreshold: 1 - 2 ** -26};
    simulation.addFrame(rounded);
    const actual = await simulation.read();
    expectRecord(actual, computeInundationRecordOnCPU(1, [rounded]));
    expect(actual[0]).toMatchObject({
      firstArrivalStep: 0xffffffff,
      durationSteps: 0,
      durationSeconds: 0
    });
  } finally {
    resources.destroy();
  }
});

it('retains sub-ulp wet intervals across encodings and clears their rounding remainder on reset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(
      resources,
      device,
      makeGPURasterMetadata({width: 1, height: 1})
    );
    const first = {stepIndex: 0, timeStepSeconds: 1, depth: [1], speed: [0]};
    const small = {timeStepSeconds: 2 ** -25, depth: [1], speed: [0]};
    simulation.reset();
    simulation.addFrame(first);
    for (let stepIndex = 1; stepIndex <= 128; stepIndex++) {
      simulation.addFrame({...small, stepIndex});
    }
    expect((await simulation.read())[0]).toMatchObject({
      durationSteps: 129,
      durationSeconds: 1 + 2 ** -18,
      validity: 31
    });
    simulation.addFrame({...small, stepIndex: 129});
    expect(await simulation.readDurationRemainder()).toEqual([2 ** -25]);
    simulation.reset();
    expect(await simulation.readDurationRemainder()).toEqual([0]);
    simulation.addFrame({...first, timeStepSeconds: 2 ** -100});
    for (let stepIndex = 1; stepIndex <= 128; stepIndex++) {
      simulation.addFrame({...small, timeStepSeconds: 2 ** -126, stepIndex});
    }
    expect((await simulation.read())[0]).toMatchObject({
      durationSteps: 129,
      durationSeconds: 2 ** -100 + 2 ** -119,
      validity: 31
    });
  } finally {
    resources.destroy();
  }
});

it('rejects overflowing fields before arithmetic without losing their previous values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const grid = makeGPURasterMetadata({width: 1, height: 1});
    const simulation = createInundationGraphs(resources, device, grid);
    const first = {stepIndex: 0, timeStepSeconds: 2 ** 127, depth: [1], speed: [2]};
    const overflow = {...first, stepIndex: 1, depth: [2], speed: [2 ** 64]};
    simulation.reset();
    simulation.addFrame(first);
    simulation.addFrame(overflow);
    const actual = await simulation.read();
    expectRecord(actual, computeInundationRecordOnCPU(1, [first, overflow]));
    expect(actual[0]).toMatchObject({
      maximumDepth: 2,
      firstArrivalStep: 0,
      durationSteps: 1,
      durationSeconds: 2 ** 127,
      peakSpeed: 2 ** 64,
      peakMomentumFlux: 4,
      peakHazardRating: 2 ** 65,
      validity:
        GPU_RASTER_INUNDATION_RECORD_VALIDITY.depth |
        GPU_RASTER_INUNDATION_RECORD_VALIDITY.peakSpeed |
        GPU_RASTER_INUNDATION_RECORD_VALIDITY.peakHazardRating
    });

    const calibrated = createInundationGraphs(resources, device, grid, {
      depthCalibration: {scale: 2 ** 100, offset: 2 ** 127}
    });
    const baseline = {stepIndex: 0, timeStepSeconds: 1, depth: [2 ** 127], speed: [0]};
    calibrated.reset();
    calibrated.addFrame(baseline, [0]);
    const history = computeInundationRecordOnCPU(1, [baseline]);
    expectRecord(await calibrated.read(), history);
    for (const [stepIndex, rawDepth] of [
      [1, 2 ** 30],
      [2, 2 ** 27]
    ]) {
      // These respectively overflow the scale product and the offset addition.
      calibrated.addFrame({...baseline, stepIndex}, [rawDepth]);
      expectRecord(await calibrated.read(), [{...history[0], validity: 0}]);
    }
  } finally {
    resources.destroy();
  }
});

it('checks the exact momentum product against the finite limit before rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(
      resources,
      device,
      makeGPURasterMetadata({width: 1, height: 1})
    );
    const overflowingDepth = Math.fround(0.64);
    const speed = 1.25 * 2 ** 64;
    const first = {stepIndex: 0, timeStepSeconds: 1, depth: [1], speed: [2]};
    const overflow = {...first, stepIndex: 1, depth: [overflowingDepth], speed: [speed]};
    const belowLimit = {...overflow, stepIndex: 2, depth: [overflowingDepth - 2 ** -24]};
    simulation.reset();
    simulation.addFrame(first);
    simulation.addFrame(overflow);
    expect((await simulation.read())[0]).toMatchObject({
      peakMomentumFlux: 4,
      peakSpeed: speed,
      validity: 31 ^ GPU_RASTER_INUNDATION_RECORD_VALIDITY.peakMomentumFlux
    });
    simulation.addFrame(belowLimit);
    const [accepted] = await simulation.read();
    expect(accepted.validity).toBe(31);
    expect(accepted.peakMomentumFlux).toBeGreaterThan(
      MAXIMUM_FLOAT32 - 3 * MAXIMUM_FLOAT32_SPACING
    );
    expect(accepted.peakMomentumFlux).toBeLessThanOrEqual(MAXIMUM_FLOAT32);

    // The high words equal the limit; the low word alone exceeds it.
    simulation.addFrame({
      ...first,
      stepIndex: 3,
      depth: [0xfc7a03 / 2 ** 23],
      speed: [0xb6472e * 2 ** 40]
    });
    expect((await simulation.read())[0]).toMatchObject({
      peakMomentumFlux: accepted.peakMomentumFlux,
      validity: 31 ^ GPU_RASTER_INUNDATION_RECORD_VALIDITY.peakMomentumFlux
    });
    simulation.addFrame({...first, stepIndex: 4, depth: [1 - 2 ** -24], speed: [2 ** 64]});
    expect((await simulation.read())[0]).toMatchObject({
      peakMomentumFlux: MAXIMUM_FLOAT32,
      validity: 31
    });
  } finally {
    resources.destroy();
  }
});

it('records arrivals when the calibration offset cancels an extreme scale product', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const grid = makeGPURasterMetadata({width: 3, height: 1});
    const largeDepth = 2 ** 127;
    const lastFiniteDepth = MAXIMUM_FLOAT32 - MAXIMUM_FLOAT32_SPACING;
    const simulation = createInundationGraphs(resources, device, grid, {
      depthCalibration: {scale: 2, offset: -largeDepth}
    });
    const frame = {
      stepIndex: 17,
      timeStepSeconds: 1,
      depth: [largeDepth, NaN, lastFiniteDepth],
      speed: [0, 0, 0]
    };
    simulation.reset();
    // Cancellation rescues the first and third products. The second exceeds the finite limit,
    // while the third stays below it at the immediately preceding raw float32 value.
    simulation.addFrame(frame, [
      largeDepth,
      1.5 * largeDepth,
      1.5 * largeDepth - MAXIMUM_FLOAT32_SPACING
    ]);
    const actual = await simulation.read();
    expectRecord(actual, computeInundationRecordOnCPU(3, [frame]));
    expect(actual[2].maximumDepth).toBe(lastFiniteDepth);

    const compensated = createInundationGraphs(resources, device, grid, {
      depthCalibration: {scale: 2 * (1 + 2 ** -23), offset: -largeDepth * (1 + 2 ** -22)}
    });
    const residual = {...frame, depth: [2 ** 81, NaN, NaN]};
    compensated.reset();
    // Only the product's rounding error survives cancellation in the first cell.
    compensated.addFrame(residual, [2 ** 126 * (1 + 2 ** -23), 2 ** 126, 0]);
    expectRecord(await compensated.read(), computeInundationRecordOnCPU(3, [residual]));
  } finally {
    resources.destroy();
  }
});

it('uses the stored negative remainder before rejecting a wet duration at the finite limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new TestResources();
  try {
    const simulation = createInundationGraphs(
      resources,
      device,
      makeGPURasterMetadata({width: 1, height: 1})
    );
    const spacing = MAXIMUM_FLOAT32_SPACING;
    const addFrame = (stepIndex: number, timeStepSeconds: number) =>
      simulation.addFrame({stepIndex, timeStepSeconds, depth: [1], speed: [0]});
    simulation.reset();
    addFrame(0, MAXIMUM_FLOAT32 - spacing);
    addFrame(1, (3 * spacing) / 4);
    expect(await simulation.readDurationRemainder()).toEqual([-spacing / 4]);
    addFrame(2, spacing / 8);
    expect((await simulation.read())[0]).toMatchObject({
      durationSteps: 3,
      durationSeconds: MAXIMUM_FLOAT32,
      validity: 31
    });
    expect(await simulation.readDurationRemainder()).toEqual([-spacing / 8]);
    addFrame(3, spacing / 4);
    expect((await simulation.read())[0]).toMatchObject({
      durationSteps: 3,
      durationSeconds: MAXIMUM_FLOAT32,
      validity: 31 ^ GPU_RASTER_INUNDATION_RECORD_VALIDITY.duration
    });
    expect(await simulation.readDurationRemainder()).toEqual([-spacing / 8]);
  } finally {
    resources.destroy();
  }
});
