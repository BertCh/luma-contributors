// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {expect, expectTypeOf, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUAcousticWaveVolumeParameterValues,
  GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE,
  GPU_ACOUSTIC_WAVE_VOLUME_PARAMETER_LENGTH,
  type GPUAcousticWaveFieldSettings
} from '../../../src/raster-analysis/acoustic-wave/acoustic-wave-parameters';
import {
  GPUAcousticWaveField,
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
import {
  advanceAcousticVolumeReference,
  getDAlembertPressure,
  getSphericalPressure,
  getSphericalSourceRate,
  getVolumeCell
} from './acoustic-wave-volume-oracle';

const GUARD = -123.5;
const STATUS_FIELDS = [
  'stepCount',
  'complete',
  'invalidCount',
  'approximation',
  'propagationLimitReached',
  'cursorLimitReached',
  'numericalFailure'
] as const satisfies readonly (keyof GPUAcousticWaveFieldStatus)[];

type VolumeFixtureOptions = GPUAcousticWaveFieldSettings & {
  dimensions: readonly [number, number, number];
  spacing: readonly [number, number, number];
  activeLayerSpacing?: number;
  soundSpeed?: Float32Array;
  rigidWall?: Uint32Array;
  pressure?: Float32Array;
  particleVelocity?: Float32Array;
  spongeWidth: number;
  stepCount: number;
  sourceCells?: readonly number[];
  sourceSamples?: Float32Array;
  receiverCells: readonly number[];
};

function createVolumeFixture(device: Device, options: VolumeFixtureOptions) {
  const [width, height, depth] = options.dimensions;
  const cellCount = width * height * depth;
  const [columnSpacing, rowSpacing, layerSpacing] = options.spacing;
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
  const guarded = <Format extends 'float32' | 'float32x3'>(
    name: string,
    format: Format,
    values: Float32Array
  ) => {
    const words = new Float32Array(values.length + 2).fill(GUARD);
    words.set(values, 1);
    const buffer = output(words.length);
    buffer.write(words);
    const scalarView = importGraphBuffer(graph, name, buffer, 'float32', words.length);
    const view = graph.createDataView(scalarView.buffer, {
      format,
      length: values.length / (format === 'float32x3' ? 3 : 1),
      byteOffset: 4
    });
    return {buffer, view};
  };
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: [columnSpacing, 0, 0, 0, rowSpacing, 0],
    pixelInterpretation: 'area'
  };
  const volume = {depth, layerSpacing};
  const packedParameters = getGPUAcousticWaveVolumeParameterValues(options, grid, volume, {
    spongeWidth: options.spongeWidth,
    layerSpacing: options.activeLayerSpacing
  });
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: GPU_ACOUSTIC_WAVE_VOLUME_PARAMETER_LENGTH,
    values: packedParameters
  });
  try {
    const pressure = guarded(
      'pressure',
      'float32',
      options.pressure ?? new Float32Array(cellCount)
    );
    const velocity = guarded(
      'velocity',
      'float32x3',
      options.particleVelocity ?? new Float32Array(3 * cellCount)
    );
    const receiverCapacity = options.stepCount * options.receiverCells.length + 1;
    const samples = guarded('samples', 'float32', new Float32Array(receiverCapacity).fill(GUARD));
    const elapsed = output(1);
    elapsed.write(new Uint32Array([0]));
    const peak = output(cellCount);
    const validity = output(cellCount);
    const statusBuffers = STATUS_FIELDS.map(() => output(1));
    const status = Object.fromEntries(
      STATUS_FIELDS.map((name, index) => [
        name,
        importGraphBuffer(graph, name, statusBuffers[index], 'uint32', 1)
      ])
    ) as GPUAcousticWaveFieldStatus;
    const speed = input(
      options.soundSpeed ?? new Float32Array(cellCount).fill(options.maximumSoundSpeed)
    );
    const wallBuffer = options.rigidWall && input(options.rigidWall);
    const locations = (cells: readonly number[]) =>
      cells.map(cell => ({
        column: cell % width,
        row: Math.floor(cell / width) % height,
        layer: Math.floor(cell / (width * height))
      }));
    const waveform = options.sourceSamples && input(options.sourceSamples);
    graph.add(
      new GPUAcousticWaveField({
        ...options,
        grid,
        volume,
        parameters: parameters.importToGraph(graph),
        soundSpeed: {
          id: 'speed',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(graph, 'speed', speed, 'float32', cellCount)
          }
        },
        rigidWall: wallBuffer && importGraphBuffer(graph, 'wall', wallBuffer, 'uint32', cellCount),
        state: {
          particleVelocity: velocity.view,
          elapsedStepCount: importGraphBuffer(graph, 'elapsed', elapsed, 'uint32', 1)
        },
        sources: waveform &&
          options.sourceCells &&
          options.sourceSamples && {
            locations: locations(options.sourceCells),
            sampleCount: options.sourceSamples.length / options.sourceCells.length,
            samples: importGraphBuffer(
              graph,
              'waveform',
              waveform,
              'float32',
              options.sourceSamples.length
            )
          },
        output: {
          pressure: pressure.view,
          peakPressure: importGraphBuffer(graph, 'peak', peak, 'float32', cellCount),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', cellCount),
          receivers: {locations: locations(options.receiverCells), samples: samples.view},
          status
        }
      })
    );
    const compiled = graph.compile();
    return {
      submit: () => submitGraph(device, compiled),
      setLayerCourant: (value: number) => {
        const packet = packedParameters.slice();
        packet[3] = value;
        parameters.write(packet);
      },
      read: async () => {
        const [
          pressureWords,
          velocityWords,
          receiverWords,
          peakPressure,
          valid,
          cursor,
          ...statusWords
        ] = await Promise.all([
          readFloat32(pressure.buffer),
          readFloat32(velocity.buffer),
          readFloat32(samples.buffer),
          readFloat32(peak),
          readUint32(validity),
          readUint32(elapsed),
          ...statusBuffers.map(buffer => readUint32(buffer))
        ]);
        return {
          pressure: pressureWords.slice(1, -1),
          particleVelocity: velocityWords.slice(1, -1),
          receiverSamples: receiverWords.slice(1, -1),
          peakPressure,
          validity: valid,
          elapsedStepCount: cursor[0],
          guards: [pressureWords, velocityWords, receiverWords].flatMap(words => [
            words[0],
            words.at(-1)
          ]),
          status: Object.fromEntries(
            STATUS_FIELDS.map((name, index) => [name, statusWords[index][0]])
          ) as Record<(typeof STATUS_FIELDS)[number], number>
        };
      },
      destroy: () => {
        compiled.destroy();
        parameters.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    parameters.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function expectClose(actual: ArrayLike<number>, expected: ArrayLike<number>, tolerance: number) {
  expect(actual.length).toBe(expected.length);
  let maximumError = 0;
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `element ${index}`).toBe(true);
      maximumError = Math.max(maximumError, Math.abs(actual[index] - expected[index]));
    }
  }
  expect(maximumError).toBeLessThanOrEqual(tolerance);
}

function expectReference(
  result: Awaited<ReturnType<ReturnType<typeof createVolumeFixture>['read']>>,
  reference: ReturnType<typeof advanceAcousticVolumeReference>
) {
  expectClose(result.pressure, reference.pressure, 6e-6);
  expectClose(result.particleVelocity, reference.particleVelocity, 6e-6);
  expectClose(result.peakPressure, reference.peakPressure, 6e-6);
  expectClose(
    result.receiverSamples.slice(0, reference.receiverSamples.length),
    reference.receiverSamples,
    6e-6
  );
  expect(result.validity).toEqual([...reference.validity]);
  expect(result.guards).toEqual(new Array(6).fill(GUARD));
}

it('preserves the half-unit receiver sample from the packed transverse Courant coefficients', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 3] as const;
  const center = getVolumeCell(dimensions, 1, 1, 1);
  const precedingRow = getVolumeCell(dimensions, 1, 0, 1);
  const particleVelocity = new Float32Array(3 * 27);
  particleVelocity[3 * center] = 2 ** 25;
  particleVelocity[3 * precedingRow + 1] = 3 * 2 ** 24;
  const options = {
    dimensions,
    spacing: [1, 1.5, 1],
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 32,
    spongeWidth: 0,
    stepCount: 1,
    particleVelocity,
    receiverCells: [center]
  } satisfies VolumeFixtureOptions;
  // Incoming row flux is (1/3 + 1/(3*2^25)) * (3*2^24); outgoing column flux is 2^24.
  const reference = advanceAcousticVolumeReference(options);
  expect(reference.receiverSamples[0]).toBe(0.5);
  const fixture = createVolumeFixture(device, options);
  try {
    await fixture.submit();
    const result = await fixture.read();
    expect(result.status).toMatchObject({stepCount: 1, complete: 1, invalidCount: 0});
    expect(result.particleVelocity).toEqual([...particleVelocity]);
    expect(result.pressure[center]).toBe(0.5);
    expect(result.receiverSamples[0]).toBe(0.5);
  } finally {
    fixture.destroy();
  }
});

it('refuses extreme volume cancellation inputs outside the amplitude limit before committing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 3, 3] as const;
  const center = getVolumeCell(dimensions, 1, 1, 1);
  const precedingColumn = getVolumeCell(dimensions, 0, 1, 1);
  const precedingLayer = getVolumeCell(dimensions, 1, 1, 0);
  const largeFace = 1n << 80n;
  const smallerFace = 1n << 54n;
  const rowFace = 1n;
  // Exact arithmetic would give this receiver sample. Ordinary float32 and float64
  // accumulation orders can instead cancel to zero, so admission refuses this input.
  const exactDivergence = Number(largeFace - smallerFace + rowFace + smallerFace - largeFace) / 2;
  expect(-exactDivergence).toBe(-0.5);
  const particleVelocity = new Float32Array(3 * 27);
  particleVelocity[3 * center] = Number(largeFace);
  particleVelocity[3 * precedingColumn] = Number(smallerFace);
  particleVelocity[3 * center + 1] = Number(rowFace);
  particleVelocity[3 * center + 2] = Number(smallerFace);
  particleVelocity[3 * precedingLayer + 2] = Number(largeFace);
  const fixture = createVolumeFixture(device, {
    dimensions,
    spacing: [1, 1, 1],
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    stepCount: 1,
    particleVelocity,
    receiverCells: [center]
  });
  try {
    await fixture.submit();
    const result = await fixture.read();
    expect(result.status).toMatchObject({
      stepCount: 0,
      complete: 0,
      invalidCount: 3,
      approximation: 0,
      numericalFailure: 0
    });
    expect(result.elapsedStepCount).toBe(0);
    expect(result.particleVelocity).toEqual([...particleVelocity]);
    expect(result.pressure).toEqual(new Array(27).fill(0));
    expect(result.receiverSamples).toEqual([GUARD, GUARD]);
  } finally {
    fixture.destroy();
  }
});

it('rejects a nonfinite open layer face before a zero-step submission can complete', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const pressure = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const particleVelocity = new Float32Array(3 * pressure.length);
  particleVelocity[2] = NaN; // The positive layer face of voxel (0, 0, 0) opens into layer 1.
  const fixture = createVolumeFixture(device, {
    dimensions: [2, 2, 2],
    spacing: [1, 1, 1],
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    stepCount: 0,
    pressure,
    particleVelocity,
    receiverCells: [0]
  });
  try {
    await fixture.submit();
    const result = await fixture.read();
    expect(result.status).toMatchObject({
      stepCount: 0,
      complete: 0,
      invalidCount: 1,
      approximation: 0,
      numericalFailure: 0
    });
    expect(result.validity).toEqual(new Array(8).fill(0));
    expect(result.peakPressure.every(Number.isNaN)).toBe(true);
    expect(result.elapsedStepCount).toBe(0);
    expect(result.pressure).toEqual([...pressure]);
    expect(result.particleVelocity).toEqual([...particleVelocity]);
    expect(result.receiverSamples).toEqual([GUARD]);
  } finally {
    fixture.destroy();
  }
});

it('publishes an incomplete receiver prefix when the volume travel budget is exhausted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createVolumeFixture(device, {
    dimensions: [2, 2, 2],
    spacing: [1, 1, 1],
    timeStep: 1 / 4,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 2,
    maximumFrequency: 1 / 16,
    maximumPropagationWavelengths: 1 / 16,
    spongeWidth: 0,
    stepCount: 3,
    receiverCells: [0]
  });
  try {
    await fixture.submit();
    const result = await fixture.read();
    // The travel budget is one unit, or two steps of half a unit each.
    expect(result.status).toMatchObject({
      stepCount: 2,
      complete: 0,
      invalidCount: 0,
      approximation: 1,
      numericalFailure: 0,
      propagationLimitReached: 1,
      cursorLimitReached: 0
    });
    expect(result.elapsedStepCount).toBe(2);
    expect(result.receiverSamples).toEqual([0, 0, GUARD, GUARD]);
  } finally {
    fixture.destroy();
  }
});

it('matches anisotropic volume fluxes, all sponge faces, rigid layer faces and offset views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [5, 4, 3] as const;
  const cellCount = 60;
  const wall = getVolumeCell(dimensions, 2, 2, 1);
  const faceIntoWall = 3 * (wall - dimensions[0] * dimensions[1]) + 2;
  const upperBoundaryFace = 3 * (cellCount - 1) + 2;
  const rigidWall = new Uint32Array(cellCount);
  rigidWall[wall] = 1;
  const particleVelocity = Float32Array.from(
    {length: 3 * cellCount},
    (_, word) => ((word % 5) - 2) / 32
  );
  particleVelocity[faceIntoWall] = NaN;
  particleVelocity[upperBoundaryFace] = NaN;
  const options = {
    dimensions,
    spacing: [1, 1.5, 2],
    activeLayerSpacing: 2.25,
    rigidWall,
    particleVelocity,
    pressure: Float32Array.from({length: cellCount}, (_, cell) => ((cell % 9) - 4) / 16),
    soundSpeed: Float32Array.from({length: cellCount}, (_, cell) => (cell % 2 ? 0.75 : 1.25)),
    timeStep: 0.5,
    minimumSoundSpeed: 0.75,
    maximumSoundSpeed: 1.25,
    maximumFrequency: 0.02,
    spongeWidth: 1,
    stepCount: 4,
    sourceCells: [7, 47],
    sourceSamples: new Float32Array([0.25, -0.125, -0.25, 0.125]),
    receiverCells: [7, wall, 47, 19]
  } satisfies VolumeFixtureOptions;
  const reference = advanceAcousticVolumeReference({...options, spacing: [1, 1.5, 2.25]});
  const fixture = createVolumeFixture(device, options);
  try {
    await fixture.submit();
    const result = await fixture.read();
    expectReference(result, reference);
    expect(result.particleVelocity[faceIntoWall]).toBe(0);
    expect(result.particleVelocity[upperBoundaryFace]).toBe(0);
    expect(result.receiverSamples.at(-1)).toBe(GUARD);
    expect(result.elapsedStepCount).toBe(4);
    expect(result.status).toEqual({
      stepCount: 4,
      complete: 1,
      approximation: 1,
      invalidCount: 0,
      numericalFailure: 0,
      propagationLimitReached: 0,
      cursorLimitReached: 0
    });
  } finally {
    fixture.destroy();
  }
});

it.each([
  NaN,
  2 * GPU_ACOUSTIC_WAVE_VOLUME_MAXIMUM_AMPLITUDE
])('preserves the committed volume and rewrites status after a trial with source increment %s', async invalidIncrement => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {
    dimensions: [2, 3, 4],
    spacing: [1, 1, 1],
    timeStep: 0.5,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    stepCount: 3,
    sourceCells: [9],
    sourceSamples: new Float32Array([1, invalidIncrement, 2]),
    receiverCells: [9, 15]
  } satisfies VolumeFixtureOptions;
  const fixture = createVolumeFixture(device, options);
  try {
    await fixture.submit();
    const result = await fixture.read();
    expectReference(result, advanceAcousticVolumeReference({...options, stepCount: 1}));
    expect(result.elapsedStepCount).toBe(1);
    expect(result.receiverSamples.slice(2)).toEqual(new Array(5).fill(GUARD));
    expect(result.status).toEqual({
      stepCount: 1,
      complete: 0,
      approximation: 1,
      invalidCount: 0,
      numericalFailure: 1,
      propagationLimitReached: 0,
      cursorLimitReached: 0
    });

    fixture.setLayerCourant(0.75);
    await fixture.submit();
    const rejected = await fixture.read();
    expect(rejected.status).toEqual({
      stepCount: 0,
      complete: 0,
      approximation: 0,
      invalidCount: 1,
      numericalFailure: 0,
      propagationLimitReached: 0,
      cursorLimitReached: 0
    });
    expect(rejected.validity.every(value => value === 0)).toBe(true);
    expect(rejected.peakPressure.every(Number.isNaN)).toBe(true);
    expect(rejected.pressure).toEqual(result.pressure);
    expect(rejected.particleVelocity).toEqual(result.particleVelocity);
    expect(rejected.elapsedStepCount).toBe(1);
    expect(rejected.receiverSamples).toEqual(result.receiverSamples);
  } finally {
    fixture.destroy();
  }
});

it('reduces to the d’Alembert standing wave along layers with zero transverse velocity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [3, 2, 97] as const;
  const timeStep = 0.5;
  const waveNumber = (4 * Math.PI) / dimensions[2];
  const layerCellCount = dimensions[0] * dimensions[1];
  const cellCount = layerCellCount * dimensions[2];
  const pressure = Float32Array.from({length: cellCount}, (_, cell) =>
    Math.cos(waveNumber * (Math.floor(cell / layerCellCount) + 0.5))
  );
  const particleVelocity = Float32Array.from({length: 3 * cellCount}, (_, word) => {
    const layerFace = Math.floor(word / (3 * layerCellCount)) + 1;
    return word % 3 === 2
      ? -Math.sin(waveNumber * layerFace) * Math.sin((waveNumber * timeStep) / 2)
      : 0;
  });
  const options = {
    dimensions,
    spacing: [1, 1, 1],
    timeStep,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    stepCount: 48,
    pressure,
    particleVelocity,
    receiverCells: [0, 5, 49, 210, cellCount - 1]
  } satisfies VolumeFixtureOptions;
  const fixture = createVolumeFixture(device, options);
  try {
    await fixture.submit();
    const result = await fixture.read();
    const reference = advanceAcousticVolumeReference(options);
    expectReference(result, reference);
    const analytic = reference.receiverSamples.map((_, index) => {
      const receiverCount = options.receiverCells.length;
      const time = (Math.floor(index / receiverCount) + 1) * timeStep;
      const layer = Math.floor(options.receiverCells[index % receiverCount] / layerCellCount);
      return getDAlembertPressure(layer + 0.5, time, waveNumber);
    });
    // Second-order numerical phase differs from d'Alembert by about 0.002 at this duration.
    expectClose(result.receiverSamples.slice(0, analytic.length), analytic, 0.004);
    expect(result.particleVelocity.every((value, word) => word % 3 === 2 || value === 0)).toBe(
      true
    );
    expectTypeOf(result.status).toEqualTypeOf<Record<keyof GPUAcousticWaveFieldStatus, number>>();
    expect(result.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it('spreads a centered monopole symmetrically with pressure proportional to inverse radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const dimensions = [55, 55, 55] as const;
  const center = 27;
  const timeStep = 0.5;
  const duration = 32;
  const radii = [9, 18];
  const axialReceiverCount = 6;
  const receiversPerRadius = axialReceiverCount + 1;
  const receiverCells = radii.flatMap((radius, radiusIndex) => {
    const diagonalScale = radiusIndex + 1;
    return [
      getVolumeCell(dimensions, center + radius, center, center),
      getVolumeCell(dimensions, center - radius, center, center),
      getVolumeCell(dimensions, center, center + radius, center),
      getVolumeCell(dimensions, center, center - radius, center),
      getVolumeCell(dimensions, center, center, center + radius),
      getVolumeCell(dimensions, center, center, center - radius),
      getVolumeCell(
        dimensions,
        center + 6 * diagonalScale,
        center + 6 * diagonalScale,
        center + 3 * diagonalScale
      )
    ];
  });
  const options = {
    dimensions,
    spacing: [1, 1, 1],
    timeStep,
    minimumSoundSpeed: 1,
    maximumSoundSpeed: 1,
    maximumFrequency: 1 / 16,
    spongeWidth: 0,
    stepCount: 72,
    sourceCells: [getVolumeCell(dimensions, center, center, center)],
    sourceSamples: Float32Array.from(
      {length: duration / timeStep},
      (_, step) => timeStep * getSphericalSourceRate((step + 0.5) * timeStep, duration)
    ),
    receiverCells
  } satisfies VolumeFixtureOptions;
  const fixture = createVolumeFixture(device, options);
  try {
    await fixture.submit();
    const result = await fixture.read();
    const reference = advanceAcousticVolumeReference(options);
    expectClose(
      result.receiverSamples.slice(0, reference.receiverSamples.length),
      reference.receiverSamples,
      2e-6
    );
    const peaks = radii.map((radius, radiusIndex) => {
      const axialTrace: number[] = [];
      const diagonalTrace: number[] = [];
      const analyticalTrace: number[] = [];
      for (let step = 0; step < options.stepCount; step++) {
        const start = step * receiverCells.length + receiversPerRadius * radiusIndex;
        const axial = result.receiverSamples[start];
        expectClose(
          result.receiverSamples.slice(start, start + axialReceiverCount),
          new Array(axialReceiverCount).fill(axial),
          2e-7
        );
        axialTrace.push(axial);
        diagonalTrace.push(result.receiverSamples[start + axialReceiverCount]);
        analyticalTrace.push(getSphericalPressure(radius, (step + 1) * timeStep, duration));
      }
      const analyticalPeak = getSphericalPressure(radius, radius + duration / 3, duration);
      const arrivalThreshold = analyticalPeak / 2;
      const arrivalStep = (trace: readonly number[]) =>
        trace.findIndex(value => value >= arrivalThreshold);
      const analyticalArrival = arrivalStep(analyticalTrace);
      const axialArrival = arrivalStep(axialTrace);
      const diagonalArrival = arrivalStep(diagonalTrace);
      expect(analyticalArrival).toBeGreaterThanOrEqual(0);
      expect(axialArrival).toBeGreaterThanOrEqual(0);
      expect(diagonalArrival).toBeGreaterThanOrEqual(0);
      // Half-height arrival can differ by up to 2 time units due to directional dispersion.
      expect(Math.abs(diagonalArrival - axialArrival) * timeStep).toBeLessThanOrEqual(2);
      expect(Math.abs(diagonalArrival - analyticalArrival) * timeStep).toBeLessThanOrEqual(2);
      expect(Math.abs(axialArrival - analyticalArrival) * timeStep).toBeLessThanOrEqual(2);
      // The positive lobe stays inside this window before geometric reflections can return.
      const positivePeak = (trace: readonly number[]) =>
        Math.max(
          ...trace.filter((_, step) => Math.abs((step + 1) * timeStep - radius - duration / 3) <= 4)
        );
      const axialPeak = positivePeak(axialTrace);
      const diagonalPeak = positivePeak(diagonalTrace);
      for (const peak of [axialPeak, diagonalPeak]) {
        expect(Math.abs(peak / analyticalPeak - 1)).toBeLessThan(0.25);
      }
      expect(Math.abs(diagonalPeak / axialPeak - 1)).toBeLessThan(0.15);
      return axialPeak;
    });
    expect(peaks[0] / peaks[1]).toBeGreaterThan(1.7);
    expect(peaks[0] / peaks[1]).toBeLessThan(2.3);
    expect(result.status.complete).toBe(1);
  } finally {
    fixture.destroy();
  }
}, 60_000);
