// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUAcousticWaveFieldParameterValues,
  GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE,
  GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS,
  GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH,
  type GPUAcousticWaveFieldFrameSettings
} from '../../../src/raster-analysis/acoustic-wave/acoustic-wave-parameters';
import {
  GPUAcousticWaveField,
  type GPUAcousticWaveFieldProps,
  type GPUAcousticWaveFieldStatus
} from '../../../src/raster-analysis/acoustic-wave/gpu-acoustic-wave-field';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {advanceAcousticWaveReference} from './acoustic-wave-oracle';

const GUARD = -456.5;
const STATUS_FIELDS = [
  'stepCount',
  'invalidCount',
  'complete',
  'approximation',
  'propagationLimitReached',
  'cursorLimitReached',
  'numericalFailure'
] as const satisfies readonly (keyof GPUAcousticWaveFieldStatus)[];

type WaveFixtureOptions = Pick<
  GPUAcousticWaveFieldProps,
  | 'timeStep'
  | 'minimumSoundSpeed'
  | 'maximumSoundSpeed'
  | 'maximumFrequency'
  | 'maximumPropagationWavelengths'
  | 'stepCount'
> & {
  width: number;
  height: number;
  spongeWidth: number;
  affine?: GPURasterMetadata['affine'];
  speed: Float32Array;
  speedScale?: number;
  speedOffset?: number;
  speedNoDataValue?: number;
  speedValidity?: Uint32Array;
  rigidWall?: Uint32Array;
  sources?: {cells: readonly number[]; samples: Float32Array};
  receivers?: readonly number[];
  initialPressure?: Float32Array;
  initialVelocity?: Float32Array;
  initialElapsedSteps?: number;
};

function createWaveFixture(device: Device, options: WaveFixtureOptions) {
  const {width, height} = options;
  const count = width * height;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const input = (data: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, data);
    buffers.push(buffer);
    return buffer;
  };
  const output = (words: number) => {
    const buffer = createOutputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  const guarded = <Format extends 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    values: Float32Array
  ) => {
    const stored = new Float32Array(values.length + 2).fill(GUARD);
    stored.set(values, 1);
    const buffer = output(stored.length);
    buffer.write(stored);
    const words = importGraphBuffer(graph, name, buffer, 'float32', stored.length);
    const view = graph.createDataView(words.buffer, {
      format,
      length: values.length / (format === 'float32x2' ? 2 : 1),
      byteOffset: 4
    });
    return {buffer, view};
  };
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: options.affine ?? [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'wave-parameters',
    format: 'float32',
    length: GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH,
    values: getGPUAcousticWaveFieldParameterValues(options, grid, {
      spongeWidth: options.spongeWidth
    })
  });
  const pressure = guarded(
    'pressure',
    'float32',
    options.initialPressure ?? new Float32Array(count)
  );
  const velocity = guarded(
    'velocity',
    'float32x2',
    options.initialVelocity ?? new Float32Array(2 * count)
  );
  const elapsed = output(1);
  elapsed.write(new Uint32Array([options.initialElapsedSteps ?? 0]));
  const peak = output(count);
  const validity = output(count);
  const statusBuffers = STATUS_FIELDS.map(() => {
    const buffer = output(1);
    buffer.write(new Uint32Array([0xffffffff]));
    return buffer;
  });
  const status = Object.fromEntries(
    STATUS_FIELDS.map((field, index) => [
      field,
      importGraphBuffer(graph, field, statusBuffers[index], 'uint32', 1)
    ])
  ) as GPUAcousticWaveFieldStatus;
  const locations = (cells: readonly number[]) =>
    cells.map(cell => ({column: cell % width, row: Math.floor(cell / width)}));
  const speed = input(options.speed);
  const speedValidity = options.speedValidity && input(options.speedValidity);
  const walls = options.rigidWall && input(options.rigidWall);
  const waveforms = options.sources && input(options.sources.samples);
  const receiverOutput =
    options.receivers &&
    guarded(
      'receiver-samples',
      'float32',
      new Float32Array(Math.max(1, options.receivers.length * options.stepCount) + 1).fill(GUARD)
    );
  const contributor = new GPUAcousticWaveField({
    grid,
    timeStep: options.timeStep,
    minimumSoundSpeed: options.minimumSoundSpeed,
    maximumSoundSpeed: options.maximumSoundSpeed,
    maximumFrequency: options.maximumFrequency,
    maximumPropagationWavelengths: options.maximumPropagationWavelengths,
    stepCount: options.stepCount,
    parameters: parameterBuffer.importToGraph(graph),
    soundSpeed: {
      id: 'speed',
      format: 'float32',
      storage: {kind: 'buffer', values: importGraphBuffer(graph, 'speed', speed, 'float32', count)},
      validity:
        speedValidity && importGraphBuffer(graph, 'speed-validity', speedValidity, 'uint32', count),
      scale: options.speedScale,
      offset: options.speedOffset,
      noDataValue: options.speedNoDataValue
    },
    rigidWall: walls && importGraphBuffer(graph, 'walls', walls, 'uint32', count),
    state: {
      particleVelocity: velocity.view,
      elapsedStepCount: importGraphBuffer(graph, 'elapsed', elapsed, 'uint32', 1)
    },
    sources: options.sources &&
      waveforms && {
        locations: locations(options.sources.cells),
        samples: importGraphBuffer(
          graph,
          'waveforms',
          waveforms,
          'float32',
          options.sources.samples.length
        ),
        sampleCount: options.sources.samples.length / options.sources.cells.length
      },
    output: {
      pressure: pressure.view,
      peakPressure: importGraphBuffer(graph, 'peak', peak, 'float32', count),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32', count),
      receivers: options.receivers &&
        receiverOutput && {
          locations: locations(options.receivers),
          samples: receiverOutput.view
        },
      status
    }
  });
  let compiled: ReturnType<typeof graph.compile>;
  try {
    graph.add(contributor);
    compiled = graph.compile();
  } catch (error) {
    parameterBuffer.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
  return {
    maximumElapsedSteps: contributor.maximumElapsedSteps,
    submit: () => submitGraph(device, compiled),
    setWaveforms: (values: Float32Array) => waveforms?.write(values),
    setSpeed: (values: Float32Array) => speed.write(values),
    setSpeedValidity: (values: Uint32Array) => speedValidity?.write(values),
    setWalls: (values: Uint32Array) => walls?.write(values),
    setElapsed: (value: number) => elapsed.write(new Uint32Array([value])),
    setPressure: (values: Float32Array) => pressure.buffer.write(values, 4),
    setVelocity: (values: Float32Array) => velocity.buffer.write(values, 4),
    writeParameters: (values: Float32Array) => parameterBuffer.write(values),
    setFrame: (frame: GPUAcousticWaveFieldFrameSettings) =>
      parameterBuffer.write(getGPUAcousticWaveFieldParameterValues(options, grid, frame)),
    read: async () => {
      const [
        pressureValues,
        velocityValues,
        peakPressure,
        valid,
        elapsedSteps,
        receiverValues,
        ...words
      ] = await Promise.all([
        readFloat32(pressure.buffer),
        readFloat32(velocity.buffer),
        readFloat32(peak),
        readUint32(validity),
        readUint32(elapsed),
        receiverOutput ? readFloat32(receiverOutput.buffer) : [],
        ...statusBuffers.map(buffer => readUint32(buffer))
      ]);
      return {
        pressure: pressureValues.slice(1, -1),
        particleVelocity: velocityValues.slice(1, -1),
        peakPressure,
        validity: valid,
        samples: receiverValues.slice(1, -1),
        elapsedStepCount: elapsedSteps[0],
        guards: [
          pressureValues[0],
          pressureValues.at(-1),
          velocityValues[0],
          velocityValues.at(-1),
          ...(receiverOutput ? [receiverValues[0], receiverValues.at(-1)] : [])
        ],
        status: Object.fromEntries(STATUS_FIELDS.map((field, index) => [field, words[index][0]]))
      };
    },
    destroy: () => {
      compiled.destroy();
      parameterBuffer.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectFloat32(
  actual: readonly number[],
  expected: ArrayLike<number>,
  tolerance = 4e-6
): void {
  expect(actual).toHaveLength(expected.length);
  let maximumError = 0;
  for (const [index, value] of actual.entries()) {
    if (Number.isNaN(expected[index])) {
      expect(value).toBeNaN();
    } else {
      expect(Number.isFinite(value), `element ${index}`).toBe(true);
      maximumError = Math.max(maximumError, Math.abs(value - expected[index]));
    }
  }
  expect(maximumError).toBeLessThanOrEqual(tolerance);
}

function expectReference(
  actual: Awaited<ReturnType<ReturnType<typeof createWaveFixture>['read']>>,
  expected: ReturnType<typeof advanceAcousticWaveReference>
): void {
  expectFloat32(actual.pressure, expected.pressure);
  expectFloat32(actual.particleVelocity, expected.particleVelocity);
  expectFloat32(actual.peakPressure, expected.peakPressure);
  expectFloat32(actual.samples.slice(0, expected.samples.length), expected.samples);
  expect(actual.validity).toEqual(Array.from(expected.validity));
  expect(actual.elapsedStepCount).toBe(expected.elapsedStepCount);
}

it('preserves the two-dimensional pressure, velocity and receiver words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createWaveFixture(device, {
    width: 2,
    height: 2,
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    stepCount: 1,
    spongeWidth: 0,
    speed: new Float32Array(4).fill(1),
    initialPressure: new Float32Array([1, 0, 0, 0]),
    sources: {cells: [3], samples: new Float32Array([0.125])},
    receivers: [1, 0, 3]
  });
  try {
    await fixture.submit();
    const result = await fixture.read();
    const words = (values: readonly number[]) => [
      ...new Uint32Array(Float32Array.from(values).buffer)
    ];
    // Two 1/2 outgoing velocities remove 1/2 at the corner and deliver 1/4 to each
    // neighbor. The diagonal cell receives only its 1/8 source increment.
    expect(words(result.pressure)).toEqual([0x3f000000, 0x3e800000, 0x3e800000, 0x3e000000]);
    expect(words(result.particleVelocity)).toEqual([0x3f000000, 0x3f000000, 0, 0, 0, 0, 0, 0]);
    expect(words(result.samples.slice(0, 3))).toEqual([0x3e800000, 0x3f000000, 0x3e000000]);
  } finally {
    fixture.destroy();
  }
});

it('preserves two-step anisotropic raster words with sponge drag and cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 5;
  const height = 5;
  const cellCount = width * height;
  const center = 2 * width + 2;
  const east = center + 1;
  const west = center - 1;
  const north = center - width;
  const rigidWall = new Uint32Array(cellCount).fill(1);
  for (const cell of [0, center, east, west, north]) rigidWall[cell] = 0;
  const initialPressure = new Float32Array(cellCount);
  initialPressure[0] = 121;
  const initialVelocity = new Float32Array(2 * cellCount);
  initialVelocity[2 * center] = 2 ** 25;
  initialVelocity[2 * west] = 1;
  initialVelocity[2 * north + 1] = 2 ** 26;
  const fixture = createWaveFixture(device, {
    width,
    height,
    affine: [1, 0, 0, 0, 2, 0],
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 32,
    stepCount: 2,
    spongeWidth: 1,
    speed: new Float32Array(cellCount).fill(1),
    rigidWall,
    initialPressure,
    initialVelocity,
    receivers: [center, 0]
  });
  try {
    await fixture.submit();
    const result = await fixture.read();
    // The pre-volume stencil's first compensated divergence is -1/2. Its second is
    // -3 * 2^20 - 1/4. The isolated corner applies drag 3/8, giving 121 → 55 → 25.
    const pressureWords = new Uint32Array(cellCount);
    pressureWords[0] = 0x41c80000;
    pressureWords[center] = 0x4a400003;
    pressureWords[east] = 0x4be00000;
    pressureWords[west] = 0xbf400000;
    pressureWords[north] = 0xcbf80000;
    const velocityWords = new Uint32Array(2 * cellCount);
    velocityWords[2 * center] = 0x4bc00000;
    velocityWords[2 * west] = 0x3f000000;
    velocityWords[2 * north + 1] = 0x4c700000;
    const words = (values: readonly number[]) => new Uint32Array(Float32Array.from(values).buffer);
    expect(result.status).toMatchObject({stepCount: 2, complete: 1, invalidCount: 0});
    expect(words(result.pressure)).toEqual(pressureWords);
    expect(words(result.particleVelocity)).toEqual(velocityWords);
    expect(words(result.samples.slice(0, 4))).toEqual(
      new Uint32Array([0x3f000000, 0x425c0000, 0x4a400003, 0x41c80000])
    );
  } finally {
    fixture.destroy();
  }
});

it('matches calibrated anisotropic staggered updates, rigid faces and waveform replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 9;
  const height = 7;
  const count = width * height;
  const rigidWall = new Uint32Array(count);
  const wall = 3 * width + 4;
  rigidWall[wall] = 9;
  const speed = Float32Array.from({length: count}, (_, cell) => cell % 5);
  speed[wall] = NaN;
  const speedValidity = new Uint32Array(count).fill(7);
  speedValidity[wall] = 0;
  const soundSpeed = Float32Array.from(speed, value => 0.75 + 0.125 * value);
  const sources = {
    cells: [width + 1, 4 * width + 6],
    samples: new Float32Array([0.25, -1, 0.5, 0.125, -0.125, 0, 0, 0.25])
  };
  const receivers = [sources.cells[1], wall, sources.cells[0], 4 * width + 5];
  const stepCount = 3;
  const initialPressure = new Float32Array(count);
  initialPressure[wall] = NaN;
  initialPressure[4 * width + 6] = 0.125;
  const initialVelocity = new Float32Array(2 * count);
  initialVelocity[(wall - 1) * 2] = NaN; // The east face of the open cell is closed by the wall.
  initialVelocity[2 * (width + 1) + 1] = 0.125;
  const options = {
    width,
    height,
    stepCount,
    sources,
    receivers,
    speed,
    speedValidity,
    rigidWall,
    initialPressure,
    initialVelocity,
    timeStep: 0.5,
    maximumSoundSpeed: 1.25,
    minimumSoundSpeed: 0.75,
    maximumFrequency: 0.03125,
    spongeWidth: 2,
    speedScale: 0.125,
    speedOffset: 0.75,
    affine: [0, -1.5, 120, 1, 0, -22] as const
  };
  const fixture = createWaveFixture(device, options);
  try {
    const reference = {...options, soundSpeed, columnSpacing: 1, rowSpacing: 1.5};
    let expected = advanceAcousticWaveReference({
      ...reference,
      pressure: initialPressure,
      particleVelocity: initialVelocity
    });
    const success = {
      stepCount,
      invalidCount: 0,
      complete: 1,
      approximation: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 0
    };
    for (let run = 0; run < 2; run++) {
      fixture.submit();
      const actual = await fixture.read();
      expectReference(actual, expected);
      expect(actual.status).toEqual(success);
      expect(actual.samples.at(-1)).toBe(GUARD);
      expect(actual.guards).toEqual(new Array(6).fill(GUARD));
      expected = advanceAcousticWaveReference({
        ...reference,
        pressure: expected.pressure,
        particleVelocity: expected.particleVelocity,
        elapsedStepCount: expected.elapsedStepCount
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps the committed prefix across workgroups when a waveform fails or the wavelength budget ends', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 65;
  const height = 3;
  const count = width * height;
  const stepCount = 3;
  const speed = new Float32Array(count).fill(1);
  const speedValidity = new Uint32Array(count).fill(1);
  const rigidWall = new Uint32Array(count);
  const sources = {
    cells: [1, width + 63],
    samples: new Float32Array([1, -0.5, 0.25, NaN, -0.625, 0.125])
  };
  const receivers = [1, width + 63];
  const options = {
    width,
    height,
    stepCount,
    speed,
    speedValidity,
    rigidWall,
    sources,
    receivers,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 0.0625,
    maximumPropagationWavelengths: 0.09375,
    spongeWidth: 0
  };
  const fixture = createWaveFixture(device, options);
  const reference = {...options, soundSpeed: speed};
  try {
    expect(fixture.maximumElapsedSteps).toBe(3);
    fixture.submit();
    const partial = await fixture.read();
    const first = advanceAcousticWaveReference({...reference, stepCount: 1});
    expectReference(partial, first);
    expect(partial.status).toEqual({
      stepCount: 1,
      invalidCount: 0,
      complete: 0,
      approximation: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 1
    });
    expect(partial.samples.slice(first.samples.length)).toEqual(new Array(5).fill(GUARD));

    sources.samples[3] = 0.125;
    fixture.setWaveforms(sources.samples);
    fixture.submit();
    const capped = await fixture.read();
    const second = advanceAcousticWaveReference({
      ...reference,
      stepCount: 2,
      pressure: first.pressure,
      particleVelocity: first.particleVelocity,
      elapsedStepCount: first.elapsedStepCount
    });
    expectReference(capped, second);
    expect(capped.status).toEqual({
      stepCount: 2,
      invalidCount: 0,
      complete: 0,
      approximation: 1,
      propagationLimitReached: 1,
      cursorLimitReached: 0,
      numericalFailure: 0
    });
    expect(capped.samples.slice(second.samples.length)).toEqual(new Array(3).fill(GUARD));

    fixture.submit();
    const exhausted = await fixture.read();
    expect(exhausted.status).toEqual({...capped.status, stepCount: 0});
    expect(exhausted.samples).toEqual(capped.samples);
    expect(exhausted.guards).toEqual(new Array(6).fill(GUARD));
    expectFloat32(exhausted.pressure, second.pressure);
    expectFloat32(exhausted.peakPressure, second.pressure.map(Math.abs));
    expect(exhausted.elapsedStepCount).toBe(3);

    rigidWall[sources.cells[0]] = 1;
    fixture.setWalls(rigidWall);
    speed[2] = 1.25;
    fixture.setSpeed(speed);
    fixture.setElapsed(4);
    fixture.submit();
    const invalid = await fixture.read();
    expect(invalid.status).toEqual({
      stepCount: 0,
      invalidCount: 3,
      complete: 0,
      approximation: 0,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 0
    });
    expect(invalid.pressure).toEqual(exhausted.pressure);
    expect(invalid.particleVelocity).toEqual(exhausted.particleVelocity);
    expect(invalid.samples).toEqual(exhausted.samples);
    expect(invalid.validity).toEqual(new Array(count).fill(0));
    expect(invalid.peakPressure.every(Number.isNaN)).toBe(true);
    expect(invalid.elapsedStepCount).toBe(4);
  } finally {
    fixture.destroy();
  }
});

it('publishes a valid zero-step snapshot without altering persistent state or sampling receivers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initialPressure = new Float32Array([0.5, -0.25, 0]);
  const initialVelocity = new Float32Array([0.125, 0, -0.25, 0, 0, 0]);
  const fixture = createWaveFixture(device, {
    width: 3,
    height: 1,
    stepCount: 0,
    speed: new Float32Array([1, 1, 1]),
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 0.0625,
    spongeWidth: 0,
    initialPressure,
    initialVelocity,
    receivers: [1]
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    expect(actual.status).toEqual({
      stepCount: 0,
      invalidCount: 0,
      complete: 1,
      approximation: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 0
    });
    expect(actual.pressure).toEqual(Array.from(initialPressure));
    expect(actual.particleVelocity).toEqual(Array.from(initialVelocity));
    expect(actual.peakPressure).toEqual([0.5, 0.25, 0]);
    expect(actual.validity).toEqual([1, 1, 1]);
    expect(actual.samples).toEqual([GUARD, GUARD]);
    expect(actual.elapsedStepCount).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('matches the positive image-source reflection across a wall over multiple crossings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 33;
  const height = 19;
  const wallColumn = 11;
  const sourceColumn = 14;
  const sourceRow = 9;
  const source = width * sourceRow + sourceColumn;
  const image = width * sourceRow + 2 * wallColumn + 1 - sourceColumn;
  const speed = new Float32Array(width * height).fill(1);
  const rigidWall = Uint32Array.from(speed, (_, cell) => Number(cell % width === wallColumn));
  const options = {
    width,
    height,
    speed,
    rigidWall,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 0.0625,
    spongeWidth: 0,
    stepCount: 18,
    receivers: [source],
    sources: {cells: [source], samples: new Float32Array([1])}
  };
  const fixture = createWaveFixture(device, options);
  try {
    fixture.submit();
    const actual = await fixture.read();
    const reference = {...options, soundSpeed: speed};
    expectReference(actual, advanceAcousticWaveReference(reference));
    expect(actual.status).toEqual({
      stepCount: options.stepCount,
      invalidCount: 0,
      complete: 1,
      approximation: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 0
    });
    const mirrored = advanceAcousticWaveReference({
      ...reference,
      rigidWall: undefined,
      sources: {cells: [source, image], samples: new Float32Array([1, 1])}
    });
    expectFloat32(actual.samples.slice(0, options.stepCount), mirrored.samples);
    const freeField = advanceAcousticWaveReference({...reference, rigidWall: undefined});
    expect(
      Math.max(...mirrored.samples.map((value, step) => Math.abs(value - freeField.samples[step])))
    ).toBeGreaterThan(0.01);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rowSpacing: 1, east: 2 ** 26, west: 1, north: 2 ** 26},
  {rowSpacing: 1.5, east: 2 ** 25, west: 0, north: 3 * 2 ** 24}
])('retains the exact GPU receiver sample with row spacing $rowSpacing', async faces => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initialVelocity = new Float32Array(18);
  initialVelocity[8] = faces.east; // Cell 4's positive column face.
  initialVelocity[6] = faces.west; // Cell 3's positive column face.
  initialVelocity[3] = faces.north; // Cell 1's positive row face.
  const fixture = createWaveFixture(device, {
    width: 3,
    height: 3,
    affine: [1, 0, 0, 0, faces.rowSpacing, 0],
    speed: new Float32Array(9).fill(1),
    initialVelocity,
    stepCount: 1,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 1 / 32,
    spongeWidth: 0,
    receivers: [4]
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    // The weighted divergence is -0.5 on both grids, including the packed row Courant.
    expect(actual.status).toMatchObject({stepCount: 1, complete: 1, invalidCount: 0});
    expectFloat32(actual.particleVelocity, initialVelocity, 0);
    expect(actual.pressure[4]).toBe(0.5);
    expect(actual.samples[0]).toBe(0.5);
  } finally {
    fixture.destroy();
  }
});

it('applies the closed-form one-step sponge decrement to an isolated corner cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rigidWall = new Uint32Array(64).fill(1);
  rigidWall[0] = 0;
  const initialPressure = new Float32Array(64);
  initialPressure[0] = 1;
  const fixture = createWaveFixture(device, {
    width: 8,
    height: 8,
    rigidWall,
    initialPressure,
    speed: new Float32Array(64).fill(1),
    stepCount: 1,
    timeStep: 2 ** -25,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    maximumPropagationWavelengths: 1 / 32,
    spongeWidth: 4,
    receivers: [0]
  });
  try {
    fixture.submit();
    const actual = await fixture.read();
    const halfDrag = 147 / 2 ** 33;
    const expected = Math.fround((1 - halfDrag) / (1 + halfDrag));
    expect(expected).toBe(1 - 2 ** -24);
    expect(actual.pressure[0]).toBe(expected);
    expect(actual.samples[0]).toBe(expected);
    expect(actual.peakPressure[0]).toBe(1);
    expect(actual.status).toMatchObject({stepCount: 1, complete: 1, invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('reuses one graph for two active affines and sponge widths and refuses an invalid packet', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 5;
  const height = 5;
  const speed = new Float32Array(width * height).fill(1);
  const initialPressure = new Float32Array(speed.length);
  initialPressure[0] = 1;
  const initialVelocity = new Float32Array(2 * speed.length);
  const options = {
    width,
    height,
    speed,
    initialPressure,
    initialVelocity,
    stepCount: 2,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 0.03125,
    spongeWidth: 0,
    receivers: [0, 1, width]
  };
  const reference = {...options, soundSpeed: speed, pressure: initialPressure};
  const fixture = createWaveFixture(device, options);
  try {
    fixture.submit();
    const first = await fixture.read();
    expectReference(first, advanceAcousticWaveReference(reference));
    expect(first.status).toMatchObject({complete: 1, invalidCount: 0});

    fixture.setPressure(initialPressure);
    fixture.setVelocity(initialVelocity);
    fixture.setElapsed(0);
    fixture.setFrame({affine: [0, -1.25, 123, 1.5, 0, 456], spongeWidth: 2});
    fixture.submit();
    const second = await fixture.read();
    const active = {...reference, columnSpacing: 1.5, rowSpacing: 1.25, spongeWidth: 2};
    expectReference(second, advanceAcousticWaveReference(active));
    expect(second.status).toMatchObject({complete: 1, invalidCount: 0});
    const withoutSponge = advanceAcousticWaveReference({...active, spongeWidth: 0});
    const sameSpacing = advanceAcousticWaveReference({...reference, spongeWidth: 2});
    expect(Math.abs(second.pressure[0] - withoutSponge.pressure[0])).toBeGreaterThan(0.01);
    expect(Math.abs(second.pressure[0] - sameSpacing.pressure[0])).toBeGreaterThan(0.01);

    for (const invalid of [
      new Float32Array([0.6, 0.5, 1]), // Active column spacing below the reference.
      new Float32Array([0.5, 0.125, 1]), // Rows are too coarse to resolve the shortest wavelength.
      new Float32Array([0.5, 0.5, 0.5]) // Fractional sponge width.
    ]) {
      fixture.writeParameters(invalid);
      fixture.submit();
      const refused = await fixture.read();
      expect(refused.status).toMatchObject({stepCount: 0, invalidCount: 1, complete: 0});
      expect(refused.validity).toEqual(new Array(speed.length).fill(0));
      expect(refused.pressure).toEqual(second.pressure);
      expect(refused.particleVelocity).toEqual(second.particleVelocity);
      expect(refused.samples).toEqual(second.samples);
      expect(refused.elapsedStepCount).toBe(second.elapsedStepCount);
    }
  } finally {
    fixture.destroy();
  }
});

it('advances a short run and reports cursor exhaustion independently of the wavelength limit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pressure = new Float32Array([0, 1, 0]);
  const fixture = createWaveFixture(device, {
    width: 3,
    height: 1,
    speed: new Float32Array([1, 1, 1]),
    initialPressure: pressure,
    stepCount: 1,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 2 ** -20,
    spongeWidth: 0,
    receivers: [1]
  });
  try {
    const cap = GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS;
    expect(fixture.maximumElapsedSteps).toBe(cap);
    fixture.submit();
    const first = await fixture.read();
    expect(first.pressure).toEqual([0.25, 0.5, 0.25]);
    expect(first.elapsedStepCount).toBe(1);
    const success = {stepCount: 1, complete: 1, propagationLimitReached: 0, cursorLimitReached: 0};
    expect(first.status).toMatchObject(success);

    fixture.setElapsed(cap - 1);
    fixture.submit();
    const last = await fixture.read();
    expect(last.elapsedStepCount).toBe(cap);
    expect(last.status).toMatchObject(success);

    fixture.submit();
    const refused = await fixture.read();
    expect(refused.status).toMatchObject({
      stepCount: 0,
      complete: 0,
      invalidCount: 0,
      propagationLimitReached: 0,
      cursorLimitReached: 1
    });
    expect(refused.elapsedStepCount).toBe(cap);
    expect(refused.pressure).toEqual(last.pressure);
    expect(refused.particleVelocity).toEqual(last.particleVelocity);
    expect(refused.samples).toEqual(last.samples);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'velocity',
  'pressure'
] as const)('rolls back on a source-free %s trial failure from a later workgroup', async stage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 70;
  const height = 1;
  const failingCell = 65;
  const limit = GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE;
  const speed = new Float32Array(width).fill(1);
  const rigidWall = new Uint32Array(width).fill(1);
  const pressure = new Float32Array(width);
  const particleVelocity = new Float32Array(2 * width);
  rigidWall.fill(0, 0, 2);
  pressure[0] = 0.25;
  rigidWall.fill(0, failingCell, failingCell + 2);
  if (stage === 'velocity') {
    pressure.set([limit, -limit], failingCell);
    particleVelocity[2 * failingCell] = limit;
  } else {
    rigidWall[failingCell - 1] = 0;
    pressure.fill(limit, failingCell - 1, failingCell + 2);
    particleVelocity[2 * (failingCell - 1)] = limit;
    particleVelocity[2 * failingCell] = -limit;
  }
  const options = {
    width,
    height,
    rigidWall,
    speed,
    initialPressure: pressure,
    initialVelocity: particleVelocity,
    stepCount: 3,
    timeStep: 0.5,
    maximumSoundSpeed: 1,
    minimumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    receivers: [0, failingCell]
  };
  const unguarded = advanceAcousticWaveReference({
    ...options,
    stepCount: 1,
    soundSpeed: speed,
    pressure,
    particleVelocity
  });
  const peak = (values: Float32Array) => Math.max(...values.map(Math.abs));
  expect(peak(unguarded.particleVelocity) > limit).toBe(stage === 'velocity');
  expect(peak(unguarded.pressure) > limit).toBe(stage === 'pressure');
  expect(unguarded.pressure[0]).not.toBe(pressure[0]);

  const fixture = createWaveFixture(device, options);
  try {
    fixture.submit();
    const actual = await fixture.read();
    expect(actual.status).toEqual({
      stepCount: 0,
      invalidCount: 0,
      complete: 0,
      approximation: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0,
      numericalFailure: 1
    });
    expect(actual.pressure).toEqual(Array.from(pressure));
    expect(actual.particleVelocity).toEqual(Array.from(particleVelocity));
    expect(actual.elapsedStepCount).toBe(0);
    expect(actual.samples).toEqual(new Array(7).fill(GUARD));
  } finally {
    fixture.destroy();
  }
});

it.each([
  'validity',
  'raw no-data'
] as const)('refuses an open speed cell with %s before advancing state', async missing => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 3;
  const height = 2;
  const count = width * height;
  const hasNoData = missing === 'raw no-data';
  const speed = new Float32Array(count).fill(hasNoData ? 8 : 1);
  const speedValidity = hasNoData ? undefined : new Uint32Array(count).fill(1);
  const fixture = createWaveFixture(device, {
    width,
    height,
    speed,
    speedValidity,
    speedNoDataValue: hasNoData ? 7 : undefined,
    speedScale: hasNoData ? 0.125 : undefined,
    speedOffset: hasNoData ? 0.125 : undefined,
    stepCount: 1,
    spongeWidth: 0,
    minimumSoundSpeed: 0.75,
    maximumSoundSpeed: 1.25,
    timeStep: 0.5,
    maximumFrequency: 0.03125,
    initialPressure: new Float32Array([1, 0, 0, 0, 0, 0]),
    receivers: [0]
  });
  try {
    fixture.submit();
    const accepted = await fixture.read();
    expect(accepted.status).toMatchObject({stepCount: 1, complete: 1, invalidCount: 0});
    const openCell = 1;
    if (speedValidity) {
      speedValidity[openCell] = 0; // Its finite, calibrated value remains in range.
      fixture.setSpeedValidity(speedValidity);
    } else {
      speed[openCell] = 7; // Calibrates to 1 if the native no-data check is skipped.
      fixture.setSpeed(speed);
    }
    fixture.submit();
    const refused = await fixture.read();
    expect(refused.status).toMatchObject({
      stepCount: 0,
      complete: 0,
      invalidCount: 1,
      approximation: 0
    });
    expect(refused.validity).toEqual(new Array(count).fill(0));
    expect(refused.pressure).toEqual(accepted.pressure);
    expect(refused.particleVelocity).toEqual(accepted.particleVelocity);
    expect(refused.elapsedStepCount).toBe(accepted.elapsedStepCount);
    expect(refused.samples).toEqual(accepted.samples);
  } finally {
    fixture.destroy();
  }
});
