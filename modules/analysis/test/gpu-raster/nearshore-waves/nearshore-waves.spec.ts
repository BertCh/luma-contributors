// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  buildNearshoreWavesInitialState,
  computeNearshoreWavesOnCPU,
  getGPUNearshoreWavesParameterValues,
  getNearshoreWavesTimeStep,
  GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH,
  GPU_NEARSHORE_WAVES_PARAMETER_LENGTH,
  GPUNearshoreWaves,
  makeGPURasterMetadata,
  type GPUNearshoreWavesSettings,
  type NearshoreWavesOptions
} from '../../../src/raster-analysis/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  MADSEN_SORENSEN_DISPERSION,
  MADSEN_SORENSEN_INERTIA
} from '../../../src/raster-analysis/nearshore-waves/ms-wave-step';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {
  addBerkhoffSection3Probes,
  BERKHOFF_SECTION_3_OBSERVATIONS,
  getBerkhoffHeights,
  makeBerkhoffFixture,
  makeBerkhoffPeakFixture,
  makeBerkhoffSection3Errors,
  measureBerkhoffSection3
} from './berkhoff-fixture';
import {
  getAiryReference,
  makeCompactSolitaryCase,
  makePlaneSlopeCase,
  measurePlaneSlope,
  measureSolitary
} from './coastal-reference';
import {
  getResetReference,
  makeNearshoreResetCases,
  RESET_HEIGHT,
  RESET_ROUNDOFF,
  RESET_WIDTH
} from './nearshore-reference';

function createWaveGraph(
  device: Device,
  grid: GPURasterMetadata,
  bed: Float32Array,
  options: NearshoreWavesOptions,
  diagnostics?: {
    statistics?: boolean;
    gauges?: {cells: Uint32Array; sampleCapacity: number};
    initialState?: Float32Array;
    validity?: Uint32Array;
    useManningParameter?: boolean;
  }
) {
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  };
  const result = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x2'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, (format.endsWith('x2') ? 2 : 1) * length);
    owned.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: diagnostics?.useManningParameter
      ? GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH
      : GPU_NEARSHORE_WAVES_PARAMETER_LENGTH
  });
  const componentCapacity = options.maximumComponentCount ?? 64;
  const componentBuffer = options.waveMakerSide
    ? input(new Float32Array(4 * componentCapacity))
    : undefined;
  const count = grid.width * grid.height;
  const bedBuffer = input(bed);
  const initialBuffer = diagnostics?.initialState ? input(diagnostics.initialState) : undefined;
  const validityBuffer = diagnostics?.validity ? input(diagnostics.validity) : undefined;
  const elevation: GPURasterBand<'float32'> = {
    id: 'bed',
    format: 'float32',
    validity:
      validityBuffer && importGraphBuffer(graph, 'bedValidity', validityBuffer, 'uint32', count),
    storage: {kind: 'buffer', values: importGraphBuffer(graph, 'bed', bedBuffer, 'float32', count)}
  };
  const surfaceElevation = result('surfaceElevation', 'float32', count);
  const wet = result('wet', 'uint32', count);
  const velocity = result('velocity', 'float32x2', count);
  const breaking = result('breaking', 'float32', count);
  const unstable = result('unstable', 'uint32', 1);
  const statistics = diagnostics?.statistics
    ? {
        significantHeight: result('significantHeight', 'float32', count),
        maximumCrest: result('maximumCrest', 'float32', count),
        breakingShare: result('breakingShare', 'float32', count),
        meanCurrent: result('meanCurrent', 'float32x2', count)
      }
    : undefined;
  const gaugeOptions = diagnostics?.gauges;
  const gauges = gaugeOptions
    ? {
        surfaceElevation: result(
          'gauges',
          'float32',
          gaugeOptions.cells.length * gaugeOptions.sampleCapacity
        ),
        time: result('gaugeTime', 'float32', gaugeOptions.sampleCapacity),
        cursor: result('gaugeCursor', 'uint32x2', 1)
      }
    : undefined;
  const contributor = new GPUNearshoreWaves({
    ...options,
    grid,
    elevation,
    parameters: parameters.importToGraph(graph),
    useManningParameter: diagnostics?.useManningParameter,
    components: componentBuffer
      ? importGraphBuffer(graph, 'components', componentBuffer, 'float32x4', componentCapacity)
      : undefined,
    initialState:
      initialBuffer && importGraphBuffer(graph, 'initialState', initialBuffer, 'float32x4', count),
    output: {
      surfaceElevation: surfaceElevation.view,
      wet: wet.view,
      velocity: velocity.view,
      breaking: breaking.view,
      status: {unstable: unstable.view},
      statistics: statistics && {
        significantHeight: statistics.significantHeight.view,
        maximumCrest: statistics.maximumCrest.view,
        breakingShare: statistics.breakingShare.view,
        meanCurrent: statistics.meanCurrent.view
      },
      gauges: gauges &&
        gaugeOptions && {
          cells: importGraphBuffer(
            graph,
            'gaugeCells',
            input(gaugeOptions.cells),
            'uint32',
            gaugeOptions.cells.length
          ),
          sampleCapacity: gaugeOptions.sampleCapacity,
          surfaceElevation: gauges.surfaceElevation.view,
          time: gauges.time.view,
          cursor: gauges.cursor.view
        }
    }
  });
  graph.add(contributor);
  const compileStart = performance.now();
  const compiled = graph.compile();
  const compileMilliseconds = performance.now() - compileStart;
  const readStatus = async () => (await readUint32(unstable.buffer))[0];
  return {
    compileMilliseconds,
    lineReductionsPerStage: contributor.pressureIterationCount,
    writeBed(values: Float32Array) {
      bedBuffer.write(values);
    },
    writeValidity(values: Uint32Array) {
      if (!validityBuffer) throw new Error('No bed validity buffer');
      validityBuffer.write(values);
    },
    writeInitialState(values: Float32Array) {
      if (!initialBuffer) throw new Error('No initial-state buffer');
      initialBuffer.write(values);
    },
    seedStatisticsOutputs(value: number) {
      for (const {buffer} of Object.values(statistics ?? {})) {
        buffer.write(new Float32Array(buffer.byteLength / 4).fill(value));
      }
    },
    run(
      settings: GPUNearshoreWavesSettings,
      repetitions = 1,
      components?: Float32Array,
      settingsGrid = grid
    ) {
      if (components) componentBuffer?.write(components);
      parameters.write(getGPUNearshoreWavesParameterValues(settings, settingsGrid));
      // Keep encoder size bounded for long laboratory cases. All commands share the same frame inputs.
      for (let start = 0; start < repetitions; start += 16) {
        const encoder = device.createCommandEncoder();
        for (let iteration = start; iteration < Math.min(start + 16, repetitions); iteration++) {
          compiled.encode(encoder, {parameters: undefined});
        }
        device.submit(encoder.finish());
      }
    },
    readStatus,
    async read() {
      return {
        surfaceElevation: await readFloat32(surfaceElevation.buffer),
        wet: await readUint32(wet.buffer),
        velocity: await readFloat32(velocity.buffer),
        breaking: await readFloat32(breaking.buffer),
        unstable: await readStatus(),
        statistics: statistics && {
          significantHeight: await readFloat32(statistics.significantHeight.buffer),
          maximumCrest: await readFloat32(statistics.maximumCrest.buffer),
          breakingShare: await readFloat32(statistics.breakingShare.buffer),
          meanCurrent: await readFloat32(statistics.meanCurrent.buffer)
        },
        gauges: gauges && {
          surfaceElevation: await readFloat32(gauges.surfaceElevation.buffer),
          time: await readFloat32(gauges.time.buffer),
          cursor: await readUint32(gauges.cursor.buffer)
        }
      };
    },
    async readBits() {
      return await Promise.all(
        [
          surfaceElevation,
          wet,
          velocity,
          breaking,
          unstable,
          ...Object.values(statistics ?? {}),
          ...Object.values(gauges ?? {})
        ].map(({buffer}) => readUint32(buffer))
      );
    },
    async readGaugeSamples() {
      if (!gauges) throw new Error('Gauge views were not compiled');
      return Float32Array.from(await readFloat32(gauges.surfaceElevation.buffer));
    },
    destroy() {
      compiled.destroy();
      contributor.destroy();
      parameters.destroy();
      for (const buffer of owned) buffer.destroy();
    }
  };
}

function getMaximumError(received: ArrayLike<number>, expected: ArrayLike<number>): number {
  expect(received.length).toBe(expected.length);
  let maximum = 0;
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(Number.isNaN(received[index])).toBe(true);
    } else {
      maximum = Math.max(maximum, Math.abs(received[index] - expected[index]));
    }
  }
  return maximum;
}

it('compares resident GPU state, replay, windows, and wrapped gauges with the CPU twin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 54;
  const height = 12;
  const grid = makeGPURasterMetadata({width, height, cellSize: 0.5, origin: [100, 200]});
  const elevation = Float32Array.from({length: width * height}, (_, index) =>
    Math.min(0.11, -1 + Math.max(0, (index % width) - 33) * 0.081)
  );
  elevation[3] = NaN;
  elevation[4] = 0.3;
  elevation[21] = NaN;
  const options = {
    maximumDepth: 1.4,
    maximumComponentCount: 2,
    waveMakerSide: 'west' as const,
    spongeWidth: 9,
    solidSides: ['first-row', 'last-row', 'east'] as const
  };
  const gauges = {cells: new Uint32Array([5, 10, width * 5 + 18, 0xffffffff]), sampleCapacity: 23};
  const graph = createWaveGraph(device, grid, elevation, options, {statistics: true, gauges});
  const reset = {reset: true, resetStatistics: true, waterLevel: 0.01};
  const first = {
    timeStep: 0.036,
    steps: 136,
    componentCount: 1,
    rampDuration: 1,
    waterLevel: 0.01,
    waveMakerDepth: 1,
    components: new Float32Array([0.035, 3.6, 270, 0.27])
  };
  const second = {
    ...first,
    steps: 110,
    timeStep: 0.041,
    accumulateStatistics: true,
    componentCount: 2,
    components: new Float32Array([0.028, 4.2, 260, 0.5, 0.014, 2.6, 290, -0.75])
  };
  const last = {...second, steps: 30, accumulateStatistics: false};
  try {
    graph.run(reset);
    graph.run(first, first.steps, first.components);
    graph.run(second, second.steps, second.components);
    graph.run(last, last.steps);
    const received = await graph.read();
    const originalBits = await graph.readBits();
    const expected = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      ...options,
      statistics: true,
      gauges,
      frames: [reset, first, second, last]
    });
    expect(received.unstable).toBe(0);
    expect(expected.unstable).toBe(false);
    expect(received.wet).toEqual(Array.from(expected.wet));
    expect(getMaximumError(received.surfaceElevation, expected.surfaceElevation)).toBeLessThan(
      0.0004
    );
    expect(getMaximumError(received.velocity, expected.velocity)).toBeLessThan(0.0009);
    expect(getMaximumError(received.breaking, expected.breaking)).toBeLessThan(0.003);
    expect(
      getMaximumError(
        received.statistics!.significantHeight,
        expected.statistics!.significantHeight
      )
    ).toBeLessThan(0.0004);
    expect(
      getMaximumError(received.statistics!.maximumCrest, expected.statistics!.maximumCrest)
    ).toBeLessThan(0.0004);
    expect(
      getMaximumError(received.statistics!.meanCurrent, expected.statistics!.meanCurrent)
    ).toBeLessThan(0.0007);
    expect(
      getMaximumError(received.statistics!.breakingShare, expected.statistics!.breakingShare)
    ).toBeLessThan(0.02);
    expect(received.gauges!.cursor).toEqual(Array.from(expected.gauges!.cursor));
    expect(getMaximumError(received.gauges!.time, expected.gauges!.time)).toBeLessThan(0.0001);
    expect(
      getMaximumError(received.gauges!.surfaceElevation, expected.gauges!.surfaceElevation)
    ).toBeLessThan(0.0004);
    graph.run({...first, reset: true, timeStep: 10});
    expect(await graph.read()).toEqual({...received, unstable: 1});
    graph.run(first);
    expect(await graph.readStatus()).toBe(1);
    graph.run(reset);
    const restarted = await graph.read();
    const rest = computeNearshoreWavesOnCPU({grid, elevation, ...options, frames: [reset]});
    expect(restarted.unstable).toBe(0);
    expect(getMaximumError(restarted.surfaceElevation, rest.surfaceElevation)).toBe(0);
    expect(restarted.gauges!.cursor).toEqual([0, 0]);
    expect(restarted.statistics!.maximumCrest.every(Number.isNaN)).toBe(true);
    graph.run(first, first.steps, first.components);
    graph.run(second, second.steps, second.components);
    // No solver time, statistics or gauge samples should elapse in an omitted step.
    graph.run({waterLevel: second.waterLevel});
    graph.run(last, last.steps);
    expect(await graph.read()).toEqual(received);
    expect(await graph.readBits()).toEqual(originalBits);
  } finally {
    graph.destroy();
  }
}, 60000);

it('matches the CPU in a two-row channel driven by an oblique maker', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 24, height: 2});
  const elevation = new Float32Array(48).fill(-1);
  const options = {
    maximumDepth: 2,
    waveMakerSide: 'west' as const,
    spongeWidth: 6,
    solidSides: ['first-row', 'last-row'] as const
  };
  const frame = {
    timeStep: 0.05,
    componentCount: 1,
    waveMakerDepth: 1,
    steps: 1,
    components: Float32Array.of(0.3, 3, 245, 0)
  };
  const graph = createWaveGraph(device, grid, elevation, options);
  try {
    graph.run({reset: true});
    graph.run(frame, 1, frame.components);
    const received = await graph.read();
    const expected = computeNearshoreWavesOnCPU({grid, elevation, ...options, frames: [frame]});
    expect(received.unstable).toBe(0);
    expect(expected.unstable).toBe(false);
    expect(getMaximumError(received.surfaceElevation, expected.surfaceElevation)).toBeLessThan(
      0.00002
    );
    expect(getMaximumError(received.velocity, expected.velocity)).toBeLessThan(0.00005);
  } finally {
    graph.destroy();
  }
}, 60000);

it('matches the CPU with a lateral maker, a Froude bound, drag at all depths and other breaking constants', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 40;
  const height = 24;
  const grid = makeGPURasterMetadata({width, height});
  const north = grid.affine[4] < 0 ? ('first-row' as const) : ('last-row' as const);
  // A plane beach rising to the east from 1 m of water, dry over its last columns.
  const elevation = Float32Array.from({length: width * height}, (_, cell) =>
    Math.min(0.3, -1 + Math.max(0, (cell % width) - 12) * 0.06)
  );
  const options = {
    maximumDepth: 2.5,
    waveMakerSide: 'west' as const,
    lateralWaveMakerSide: north,
    spongeWidth: 8,
    maximumFroude: 3,
    manningAtAllDepths: true,
    breakingViscosity: 2,
    breakingCessationRatio: 0.3,
    breakingDiffusionLimit: 0.2
  };
  const frame = {
    timeStep: 0.04,
    componentCount: 2,
    waveMakerDepth: 1,
    breakingThreshold: 0.2,
    steps: 160,
    accumulateStatistics: true,
    components: Float32Array.of(0.25, 3, 300, 0, 0.1, 2.2, 255, 1.3)
  };
  const graph = createWaveGraph(device, grid, elevation, options, {statistics: true});
  try {
    graph.run({reset: true, resetStatistics: true});
    graph.run(frame, frame.steps, frame.components);
    const received = await graph.read();
    const expected = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      ...options,
      statistics: true,
      frames: [{...frame, resetStatistics: true}]
    });
    expect(received.unstable).toBe(0);
    expect(expected.unstable).toBe(false);
    // The case must exercise what it names: breaking water and a wet-dry shore.
    expect(expected.statistics!.breakingShare.some(value => value > 0.02)).toBe(true);
    expect(
      getMaximumError(received.statistics!.breakingShare, expected.statistics!.breakingShare)
    ).toBeLessThan(0.02);
    expect(expected.wet.includes(0) && expected.wet.includes(1)).toBe(true);
    expect(getMaximumError(received.surfaceElevation, expected.surfaceElevation)).toBeLessThan(
      0.0005
    );
    expect(getMaximumError(received.velocity, expected.velocity)).toBeLessThan(0.002);
  } finally {
    graph.destroy();
  }
}, 120000);

it.each([
  {kind: 'dry', sill: 1, level: 0.4, disturbed: false},
  {kind: 'dry', sill: Math.fround(0.73), level: Math.fround(0.371), disturbed: false},
  {kind: 'masked', sill: NaN, level: 0.4, disturbed: false},
  {kind: 'dry', sill: 1, level: 0.4, disturbed: true}
])('preserves independent GPU lakes across a $kind corner (sill $sill, disturbed: $disturbed)', async ({
  sill,
  level,
  disturbed
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 12;
  const grid = makeGPURasterMetadata({width, height: width});
  const elevation = new Float32Array(width * width);
  const initialState = new Float32Array(4 * elevation.length);
  const stillCells: number[] = [];
  const closedCells: number[] = [];
  for (let cell = 0; cell < elevation.length; cell++) {
    const east = cell % width >= 6;
    const south = Math.floor(cell / width) >= 6;
    elevation[cell] = east === south ? -1 : sill;
    initialState[4 * cell] = east === south ? (east ? level : 0) : sill;
    if ((!east && !south) || (!disturbed && east && south)) stillCells.push(cell);
    if (east !== south) closedCells.push(cell);
  }
  const disturbedCell = 6 * width + 6;
  if (disturbed) initialState[4 * disturbedCell] = 0.42;
  const graph = createWaveGraph(device, grid, elevation, {maximumDepth: 2}, {initialState});
  try {
    graph.run({reset: true});
    let completedSteps = 0;
    for (const steps of [0, 1, 199]) {
      if (steps > 0) graph.run({timeStep: 0.05}, steps);
      completedSteps += steps;
      const received = await graph.read();
      expect(received.unstable).toBe(0);
      if (disturbed && completedSteps > 0) {
        expect(received.surfaceElevation[disturbedCell]).not.toBe(initialState[4 * disturbedCell]);
      }
      for (const cell of stillCells) {
        const location = `row ${Math.floor(cell / width)}, column ${cell % width}, after ${completedSteps} steps`;
        expect(received.surfaceElevation[cell], `surface at ${location}`).toBe(
          initialState[4 * cell]
        );
        expect(Math.abs(received.velocity[2 * cell]), `column velocity at ${location}`).toBe(0);
        expect(Math.abs(received.velocity[2 * cell + 1]), `row velocity at ${location}`).toBe(0);
      }
      expect(stillCells.map(cell => received.breaking[cell])).toEqual(stillCells.map(() => 0));
      expect(stillCells.map(cell => received.wet[cell])).toEqual(stillCells.map(() => 1));
      expect(closedCells.map(cell => received.surfaceElevation[cell])).toEqual(
        closedCells.map(() => sill)
      );
      expect(closedCells.map(cell => received.wet[cell])).toEqual(closedCells.map(() => 0));
    }
  } finally {
    graph.destroy();
  }
}, 120000);

it('matches CPU thin-film swash with per-frame Manning roughness', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 64, height: 2, cellSize: 0.5});
  const elevation = Float32Array.from({length: grid.width * grid.height}, (_, cell) =>
    Math.max(-0.7, (((cell % grid.width) + 0.5) * 0.5 - 27) / 20)
  );
  const components = Float32Array.of(0.055, 4, 270, 0.7);
  const waveMakerDepth = 0.7;
  const initialState = buildNearshoreWavesInitialState({
    grid,
    elevation,
    components,
    waveMakerDepth
  });
  const options = {
    maximumDepth: 0.95,
    waveMakerSide: 'west' as const,
    spongeWidth: 25,
    solidSides: ['east', 'first-row', 'last-row'] as const
  };
  const graph = createWaveGraph(device, grid, elevation, options, {
    initialState,
    useManningParameter: true
  });
  try {
    const frames = [
      {reset: true, manning: 0.025},
      {timeStep: 0.06, waveMakerDepth, componentCount: 1, components, manning: 0.025, steps: 160},
      {timeStep: 0.06, waveMakerDepth, componentCount: 1, components, manning: 0.035, steps: 100}
    ];
    for (const frame of frames) graph.run(frame, frame.steps ?? 1, frame.components);
    const actual = await graph.read();
    const expected = computeNearshoreWavesOnCPU({
      ...options,
      grid,
      elevation,
      initialState,
      frames
    });
    expect(actual.unstable).toBe(0);
    expect(expected.unstable).toBe(false);
    expect(actual.wet).toEqual(Array.from(expected.wet));
    expect(
      Math.max(
        ...actual.surfaceElevation.map((value, cell) =>
          Math.abs(value - expected.surfaceElevation[cell])
        )
      )
    ).toBeLessThan(0.0002);
    expect(
      Math.max(...actual.velocity.map((value, word) => Math.abs(value - expected.velocity[word])))
    ).toBeLessThan(0.006);
  } finally {
    graph.destroy();
  }
}, 120000);

it.runIf(import.meta.env['VITE_COAST07_DIAGONAL_PHASE'] === '1')(
  'keeps WebGPU diagonal phase speed within 2% of standard MS at kh = 3',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const width = 34;
    const grid = makeGPURasterMetadata({width, height: width});
    const axialWaveNumber = (2 * Math.PI) / width;
    const waveNumber = Math.SQRT2 * axialWaveNumber;
    const depth = 3 / waveNumber;
    const maximumDepth = 1.025 * depth;
    const elevation = new Float32Array(width * width).fill(-depth);
    const initialState = new Float32Array(4 * elevation.length);
    for (let cell = 0; cell < elevation.length; cell++) {
      initialState[4 * cell] =
        0.001 *
        depth *
        Math.cos(axialWaveNumber * ((cell % width) + 0.5)) *
        Math.cos(axialWaveNumber * (Math.floor(cell / width) + 0.5));
    }
    const expectedSpeed = Math.sqrt(
      (WAVE_GRAVITY * depth * (1 + 9 * MADSEN_SORENSEN_DISPERSION)) /
        (1 + 9 * MADSEN_SORENSEN_INERTIA)
    );
    const period = (2 * Math.PI) / (waveNumber * expectedSpeed);
    const periodSteps = Math.ceil((period * Math.sqrt(WAVE_GRAVITY * maximumDepth)) / 0.28);
    const timeStep = period / periodSteps;
    const steps = 6 * periodSteps;
    const cells = Uint32Array.of(0, width - 1, width * (width - 1), width * width - 1);
    const graph = createWaveGraph(
      device,
      grid,
      elevation,
      {maximumDepth},
      {
        initialState,
        gauges: {cells, sampleCapacity: steps}
      }
    );
    try {
      graph.run({reset: true});
      graph.run({timeStep}, steps);
      const received = await graph.read();
      expect(received.unstable).toBe(0);
      const crossings: number[] = [];
      const {time, surfaceElevation} = received.gauges!;
      let previous = initialState[0];
      let previousTime = 0;
      for (const [sample, clock] of time.entries()) {
        let displacement = 0;
        for (let gauge = 0; gauge < cells.length; gauge++) {
          displacement += surfaceElevation[sample * cells.length + gauge] / cells.length;
        }
        if (previous > 0 && displacement <= 0) {
          crossings.push(
            previousTime + ((clock - previousTime) * previous) / (previous - displacement)
          );
        }
        previous = displacement;
        previousTime = clock;
      }
      expect(crossings.length).toBeGreaterThanOrEqual(5);
      const measured = (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1);
      expect(Math.abs(period / measured - 1)).toBeLessThan(0.02);
    } finally {
      graph.destroy();
    }
  },
  300000
);

it('initializes reused statistics outputs and preserves per-cell samples across mask changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 8, height: 2});
  const bed = new Float32Array(16).fill(-1);
  bed[4] = NaN;
  const graph = createWaveGraph(device, grid, bed, {maximumDepth: 2}, {statistics: true});
  try {
    graph.seedStatisticsOutputs(9);
    graph.run({reset: true});
    const empty = (await graph.read()).statistics!;
    expect(empty.maximumCrest.every(Number.isNaN)).toBe(true);
    expect(empty.significantHeight.every(value => value === 0)).toBe(true);
    expect(empty.meanCurrent.every(value => value === 0)).toBe(true);
    graph.run({timeStep: 0.03, accumulateStatistics: true}, 2);

    bed[4] = 1;
    graph.writeBed(bed);
    graph.run({reset: true});
    graph.run({timeStep: 0.02, accumulateStatistics: true});
    const observed = (await graph.read()).statistics!;
    expect(observed.maximumCrest[4]).toBe(1);
    expect(observed.significantHeight[4]).toBe(0);

    bed[4] = NaN;
    graph.writeBed(bed);
    graph.run({reset: true});
    graph.run({timeStep: 0.04, accumulateStatistics: true});
    const missing = await graph.read();
    expect(missing.unstable).toBe(0);
    expect(missing.surfaceElevation[4]).toBeNaN();
    expect(missing.statistics!.maximumCrest[4]).toBe(1);
    expect(missing.statistics!.significantHeight[4]).toBe(0);
    graph.run({reset: true, resetStatistics: true, componentCount: 1});
    expect(await graph.read()).toEqual({...missing, unstable: 1});
  } finally {
    graph.destroy();
  }
}, 60000);

it('compares normalized wave height on eight Berkhoff sections against the CPU twin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {
    grid,
    elevation,
    options,
    start,
    periodSteps,
    heightIncident,
    cells: nearestCells,
    sections
  } = makeBerkhoffFixture(0.2);
  const {cells, probes} = addBerkhoffSection3Probes(grid, nearestCells);
  const sampleCapacity = 5 * periodSteps;
  const gauges = {cells, sampleCapacity};
  const graph = createWaveGraph(device, grid, elevation, options, {gauges});
  try {
    graph.run({reset: true});
    graph.run(start, 25 * periodSteps, start.components);
    graph.run(start, sampleCapacity);
    expect(await graph.readStatus()).toBe(0);
    const cpu = computeNearshoreWavesOnCPU({
      grid,
      elevation,
      ...options,
      gauges,
      frames: [{...start, steps: 30 * periodSteps}]
    });
    expect(cpu.unstable).toBe(false);
    // Thirty periods are an exact multiple of the five-period ring capacity.
    const gpuSamples = await graph.readGaugeSamples();
    const heightsGPU = getBerkhoffHeights(gpuSamples, cells.length, periodSteps, heightIncident);
    const heightsCPU = getBerkhoffHeights(
      cpu.gauges!.surfaceElevation,
      cells.length,
      periodSteps,
      heightIncident
    );
    expect(Math.max(...heightsCPU.subarray(0, nearestCells.length))).toBeGreaterThan(0);
    const gpuFocus = measureBerkhoffSection3(
      gpuSamples,
      cells.length,
      probes,
      periodSteps,
      heightIncident
    );
    const cpuFocus = measureBerkhoffSection3(
      cpu.gauges!.surfaceElevation,
      cells.length,
      probes,
      periodSteps,
      heightIncident
    );
    // This is the same coarse-grid CPU/GPU comparison as the nearest-cell transects.
    expect(getMaximumError(gpuFocus.fixedHeights, cpuFocus.fixedHeights)).toBeLessThan(0.035);
    expect(Math.abs(gpuFocus.peakOrdinate - cpuFocus.peakOrdinate)).toBeLessThanOrEqual(
      grid.affine[0]
    );
    let offset = 0;
    for (const [index, line] of sections.entries()) {
      const error = getMaximumError(
        heightsGPU.subarray(offset, offset + line.length),
        heightsCPU.subarray(offset, offset + line.length)
      );
      console.log(
        `Berkhoff section ${index + 1}: max CPU/GPU difference in H/H0 = ${error.toFixed(5)}`
      );
      expect(error).toBeLessThan(0.035);
      offset += line.length;
    }
  } finally {
    graph.destroy();
  }
}, 300000);

it.runIf(import.meta.env['VITE_COAST07_BERKHOFF_FINE'] === '1')(
  'checks both measured Berkhoff peaks on a 0.0625 m GPU grid',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {
      grid,
      elevation,
      options,
      start,
      periodSteps,
      heightIncident,
      gauges,
      sections,
      probes,
      upstreamCount
    } = makeBerkhoffPeakFixture(0.0625);
    const graph = createWaveGraph(device, grid, elevation, options, {gauges});
    try {
      graph.run({reset: true});
      for (let period = 0; period < 60; period++) {
        graph.run(start, periodSteps, period === 0 ? start.components : undefined);
        // Wait for the current batch so the queue cannot grow with the number of periods.
        expect(await graph.readStatus()).toBe(0);
      }
      const samples = await graph.readGaugeSamples();
      const heights = getBerkhoffHeights(samples, gauges.cells.length, periodSteps, heightIncident);
      const {observations, peakOrdinate, peakHeight} = makeBerkhoffSection3Errors(
        samples,
        gauges.cells.length,
        probes,
        periodSteps,
        heightIncident
      );
      for (const observation of observations) {
        console.log(
          `Berkhoff section 3 at plotted y=${observation.ordinate}: H/H0 ${observation.measured.toFixed(3)} vs ${observation.height}`
        );
        expect.soft(observation.relativeError).toBeLessThan(0.2);
      }
      const observedPeak = BERKHOFF_SECTION_3_OBSERVATIONS[1];
      expect.soft(Math.abs(peakHeight / observedPeak.height - 1)).toBeLessThan(0.2);
      // The nearest neighboring digitized observations localize the measured peak to ~0.25 m.
      expect.soft(Math.abs(peakOrdinate - observedPeak.ordinate)).toBeLessThan(0.25);
      const upstream = heights.subarray(0, upstreamCount);
      const incident = upstream.reduce((sum, height) => sum + height, 0) / upstreamCount;
      expect(Math.abs(incident - 1)).toBeLessThan(0.05);
      for (const measured of sections) {
        const peak = Math.max(...heights.subarray(measured.start, measured.end));
        console.log(
          `Berkhoff 0.0625 m section ${measured.section}: H/H0 ${peak.toFixed(3)} vs ${measured.normalizedHeight}; offshore H/H0 ${incident.toFixed(3)}`
        );
        expect.soft(Math.abs(peak / measured.normalizedHeight - 1)).toBeLessThan(0.2);
      }
    } finally {
      graph.destroy();
    }
  },
  1800000
);

const qualifyLaptopRate = import.meta.env['VITE_COAST07_LAPTOP_RATE'] === '1';
it(qualifyLaptopRate
  ? 'meets real time in the 512 by 512 laptop GPU qualification run'
  : 'keeps the 512 by 512 GPU solver stable through 44 steps', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({
    width: 512,
    height: 512,
    cellSize: 4
  });
  const elevation = new Float32Array(512 * 512).fill(-12);
  const maximumDepth = 15;
  const graph = createWaveGraph(
    device,
    grid,
    elevation,
    {
      maximumDepth,
      maximumComponentCount: 8,
      waveMakerSide: 'west',
      spongeWidth: 16
    },
    {statistics: true}
  );
  try {
    const settings = {
      timeStep: 0.9 * getNearshoreWavesTimeStep(4, maximumDepth),
      waveMakerDepth: 12,
      componentCount: 8,
      rampDuration: 4,
      accumulateStatistics: true
    };
    const firstUse = qualifyLaptopRate ? performance.now() : 0;
    graph.run({reset: true});
    const components = Float32Array.from({length: 32}, (_, word) => {
      const component = Math.floor(word / 4);
      return [0.025, 8.5 + 0.4 * component, 255 + 4 * component, 0.7 * component][word % 4];
    });
    graph.run(settings, 4, components);
    expect(await graph.readStatus()).toBe(0);
    if (qualifyLaptopRate) {
      console.log(
        `nearshore GPU 512 × 512: graph.compile() ${graph.compileMilliseconds.toFixed(1)} ms, reset + four steps + first status read ${(performance.now() - firstUse).toFixed(1)} ms`
      );
    }
    const start = qualifyLaptopRate ? performance.now() : 0;
    const steps = 40;
    graph.run(settings, steps);
    expect(await graph.readStatus()).toBe(0);
    if (qualifyLaptopRate) {
      const rate = (steps * 1000) / (performance.now() - start);
      const simulatedSecondsPerSecond = rate * Math.fround(settings.timeStep);
      expect(simulatedSecondsPerSecond).toBeGreaterThanOrEqual(1);
      console.log(
        `nearshore GPU 512 × 512: ${rate.toFixed(1)} steps/s, ${simulatedSecondsPerSecond.toFixed(2)} simulated s/s, ${graph.lineReductionsPerStage} line-reduction passes per RK stage`
      );
    }
  } finally {
    graph.destroy();
  }
}, 120000);

it('matches float64 reset and lake-at-rest oracles over 24 seeded beds on one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({
    width: RESET_WIDTH,
    height: RESET_HEIGHT,
    cellSize: 5
  });
  const count = grid.width * grid.height;
  const zeroState = new Float32Array(4 * count);
  const graph = createWaveGraph(
    device,
    grid,
    new Float32Array(count),
    {maximumDepth: 5},
    {
      initialState: zeroState,
      validity: new Uint32Array(count),
      gauges: {cells: Uint32Array.of(0, 1, 4, count), sampleCapacity: 1}
    }
  );
  try {
    graph.run({timeStep: 0.01});
    const unready = await graph.read();
    expect(unready.unstable).toBe(1);
    expect(unready.wet).toEqual(Array(count).fill(0));
    expect(unready.velocity.map(Math.abs)).toEqual(Array(2 * count).fill(0));
    expect(unready.surfaceElevation.every(Number.isNaN)).toBe(true);
    expect(unready.gauges!.cursor).toEqual([0, 0]);
    for (const fixture of makeNearshoreResetCases()) {
      graph.writeBed(fixture.elevation);
      graph.writeValidity(fixture.validity);
      graph.writeInitialState(fixture.initialState);
      graph.run({reset: true, waterLevel: fixture.waterLevel});
      const expected = getResetReference(grid.width, grid.height, fixture);
      const received = await graph.read();
      expect(received.unstable).toBe(0);
      expect(received.wet).toEqual(Array.from(expected.wet));
      expect(received.breaking).toEqual(Array(count).fill(0));
      expect(received.gauges!.cursor).toEqual([0, 0]);
      expect(getMaximumError(received.surfaceElevation, expected.surface)).toBeLessThan(
        RESET_ROUNDOFF
      );
      expect(getMaximumError(received.velocity, expected.velocity)).toBeLessThan(RESET_ROUNDOFF);

      graph.writeInitialState(zeroState);
      const timeStep = getNearshoreWavesTimeStep(5, 5);
      graph.run({reset: true, timeStep, waterLevel: fixture.waterLevel});
      const resting = await graph.read();
      const rest = getResetReference(grid.width, grid.height, {
        ...fixture,
        initialState: zeroState
      });
      expect(resting.unstable).toBe(0);
      expect(resting.wet).toEqual(Array.from(rest.wet));
      expect(resting.gauges!.cursor).toEqual([0, 1]);
      expect(resting.gauges!.time).toEqual([Math.fround(timeStep)]);
      expect(resting.gauges!.surfaceElevation).toEqual([
        Math.fround(rest.surface[0]),
        Math.fround(rest.surface[1]),
        Math.fround(rest.surface[4]),
        NaN
      ]);
      expect(resting.surfaceElevation).toEqual(Array.from(Float32Array.from(rest.surface)));
      expect(resting.breaking).toEqual(Array(count).fill(0));
      expect(resting.velocity.map(Math.abs)).toEqual(Array(2 * count).fill(0));
    }

    graph.writeBed(new Float32Array(count).fill(-4));
    graph.writeValidity(new Uint32Array(count).fill(1));
    const large = zeroState.slice();
    large[1] = 3e38;
    graph.writeInitialState(large);
    graph.run({reset: true});
    const overflow = await graph.read();
    expect(overflow.unstable).toBe(1);
    expect(overflow.gauges!.cursor).toEqual([0, 0]);
    expect(overflow.wet).toEqual(Array(count).fill(1));
    expect(overflow.velocity.every(Number.isFinite)).toBe(true);

    graph.writeInitialState(zeroState);
    graph.writeBed(Float32Array.of(-1, -1, 0, -1, -1, -1));
    graph.writeValidity(Uint32Array.of(0, 1, 1, 1, 1, 1));
    const runMasked = async (face: number, timeStep = 0) => {
      const initial = zeroState.slice();
      initial[1] = face;
      initial[2] = face;
      graph.writeInitialState(initial);
      graph.run({reset: true, timeStep});
      return await graph.read();
    };
    const masked = await runMasked(0);
    expect(masked.unstable).toBe(0);
    expect(masked.wet).toEqual([0, 1, 0, 1, 1, 1]);
    expect(masked.surfaceElevation).toEqual([NaN, 0, 0, 0, 0, 0]);
    expect(masked.velocity.map(Math.abs)).toEqual(Array(2 * count).fill(0));
    expect(await runMasked(2)).toEqual(masked);
    expect(await runMasked(NaN)).toEqual(masked);

    graph.writeValidity(new Uint32Array(count).fill(1));
    for (const invalid of [NaN, Infinity, -Infinity]) {
      graph.writeBed(Float32Array.of(invalid, -1, 0, -1, -1, -1));
      const state = await runMasked(2, 0.01);
      expect(state.unstable).toBe(0);
      expect(state.wet).toEqual(masked.wet);
      expect(state.surfaceElevation).toEqual(masked.surfaceElevation);
      expect(state.velocity).toEqual(masked.velocity);
      expect(state.gauges!.cursor).toEqual([0, 1]);
      expect(state.gauges!.surfaceElevation).toEqual([NaN, 0, 0, NaN]);
    }
  } finally {
    graph.destroy();
  }
}, 30000);

it('accepts the packed helper step on a two-by-two lake at a configured depth of 3 m', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 2, cellSize: 5});
  const maximumDepth = 3;
  const timeStep = getNearshoreWavesTimeStep(5, maximumDepth);
  const graph = createWaveGraph(
    device,
    grid,
    new Float32Array(4).fill(-1.5),
    {maximumDepth},
    {
      gauges: {cells: Uint32Array.of(3), sampleCapacity: 1}
    }
  );
  try {
    graph.run({reset: true, timeStep});
    const lake = await graph.read();
    expect(lake.unstable).toBe(0);
    expect(lake.wet).toEqual([1, 1, 1, 1]);
    expect(lake.surfaceElevation).toEqual([0, 0, 0, 0]);
    expect(lake.gauges!.cursor).toEqual([0, 1]);
    expect(lake.gauges!.time).toEqual([Math.fround(timeStep)]);
    expect(lake.gauges!.surfaceElevation).toEqual([0]);
    graph.writeBed(new Float32Array(4).fill(-Infinity));
    graph.run({reset: true, waterLevel: 3e38, timeStep: 0.001});
    const missing = await graph.read();
    expect(missing.unstable).toBe(0);
    expect(missing.gauges!.cursor).toEqual([0, 1]);
    expect(missing.gauges!.surfaceElevation).toEqual([NaN]);

    graph.writeBed(new Float32Array(4).fill(-3e38));
    graph.run({reset: true, waterLevel: 3e38, timeStep: 0.001});
    const overflow = await graph.read();
    expect(overflow.unstable).toBe(1);
    expect(overflow.wet).toEqual([0, 0, 0, 0]);
    expect(overflow.gauges!.cursor).toEqual([0, 0]);

    graph.run({reset: true, waterLevel: -3e38, timeStep: 0.001});
    const committed = await graph.read();
    expect(committed.unstable).toBe(0);
    expect(committed.gauges!.time).toEqual([Math.fround(0.001)]);
    graph.run({waterLevel: 3e38, timeStep: 0.001});
    expect(await graph.read()).toEqual({...committed, unstable: 1});
  } finally {
    graph.destroy();
  }
}, 30000);

it('publishes the far edge on the largest supported grid axis in one WebGPU step', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 1024;
  const grid = makeGPURasterMetadata({width, height: 2, cellSize: 1});
  const elevation = new Float32Array(2 * width).fill(-1);
  elevation[width - 1] = 0.75;
  elevation[2 * width - 1] = NaN;
  const gauges = {cells: Uint32Array.of(width - 2, width - 1, 2 * width - 1), sampleCapacity: 1};
  const graph = createWaveGraph(device, grid, elevation, {maximumDepth: 32}, {gauges});
  try {
    graph.run({reset: true, timeStep: 0.01});
    const state = await graph.read();
    expect(state.unstable).toBe(0);
    expect(state.wet.slice(width - 2, width + 1)).toEqual([1, 0, 1]);
    expect(state.wet[2 * width - 1]).toBe(0);
    expect(state.gauges!.cursor).toEqual([0, 1]);
    expect(state.gauges!.surfaceElevation).toEqual([0, 0.75, NaN]);
  } finally {
    graph.destroy();
  }
}, 30000);

it('drives the same gauges on physically equivalent point and area registrations', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({
    width: 9,
    height: 3,
    origin: [90, 130]
  });
  const pointGrid: GPURasterMetadata = {
    ...grid,
    affine: [1, 0, 90.5, 0, -1, 129.5],
    pixelInterpretation: 'point'
  };
  const period = 4;
  const phase = 0.83;
  const bearing = 300;
  const {waveNumber} = getAiryReference(period, 1);
  const secondPeriod = 6;
  const secondPhase = -0.42;
  const secondWaveNumber = getAiryReference(secondPeriod, 1).waveNumber;
  // For 300° from, travel is 120° clockwise from north. The shift of origin
  // along travel is (sin120° - cos120°)/2 on our south-advancing raster.
  const pointPhase = phase - (waveNumber * (Math.sqrt(3) + 1)) / 4;
  const options = {
    maximumDepth: 2,
    maximumComponentCount: 2,
    spongeWidth: 1,
    waveMakerSide: 'west' as const
  };
  const diagnostics = {
    gauges: {cells: Uint32Array.of(0, 9, 11), sampleCapacity: 8}
  };
  const settings = {timeStep: 0.04, componentCount: 2};
  const run = async (metadata: GPURasterMetadata, originPhase: number, point: boolean) => {
    const graph = createWaveGraph(
      device,
      metadata,
      new Float32Array(27).fill(-1),
      options,
      diagnostics
    );
    // The second component travels at 60°, so its row shift has the opposite sign.
    const secondOriginPhase = point
      ? secondPhase - (secondWaveNumber * (Math.sqrt(3) - 1)) / 4
      : secondPhase;
    const components = Float32Array.of(
      0.05,
      period,
      bearing,
      originPhase,
      0.012,
      secondPeriod,
      240,
      secondOriginPhase
    );
    try {
      graph.run({reset: true});
      graph.run(settings, 8, components);
      const driven = await graph.read();
      expect(driven.unstable).toBe(0);
      expect(driven.gauges!.cursor).toEqual([0, 8]);
      expect(driven.gauges!.surfaceElevation[0]).toBeGreaterThan(0);
      expect(
        Math.abs(driven.gauges!.surfaceElevation[0] - driven.gauges!.surfaceElevation[1])
      ).toBeGreaterThan(0.0001);
      graph.run({...settings, reset: true}, 1, components, point ? grid : pointGrid);
      expect(await graph.read()).toEqual({...driven, unstable: 1});
      if (point) {
        graph.run({reset: true});
        graph.run(settings, 8, components);
        graph.run({...settings, componentCount: 3});
        expect(await graph.read()).toEqual({...driven, unstable: 1});
        for (const period of [0, -2, NaN, Infinity]) {
          graph.run({reset: true});
          graph.run(settings, 8, components);
          const invalid = components.slice();
          invalid[5] = period;
          graph.run(settings, 1, invalid);
          expect(await graph.read()).toEqual({...driven, unstable: 1});
        }
      }
      return driven;
    } finally {
      graph.destroy();
    }
  };
  const area = await run(grid, phase, false);
  const point = await run(pointGrid, pointPhase, true);
  // The phase shift is below one radian. Allocate eight float32 ulps for dispersion,
  // trig and dot-product rounding, amplified by at most 8 relaxation steps.
  const heightRoundoff = 8 * 8 * 2 ** -24 * (0.05 + 0.012);
  expect(
    getMaximumError(point.gauges!.surfaceElevation, area.gauges!.surfaceElevation)
  ).toBeLessThan(heightRoundoff);
}, 30000);

it('reports finite thin-film reset velocity when the unscaled numerator overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeGPURasterMetadata({width: 2, height: 2, cellSize: 32});
  const initialState = new Float32Array(16);
  initialState[1] = 1.8e38;
  const graph = createWaveGraph(
    device,
    grid,
    new Float32Array(4).fill(-2),
    {maximumDepth: 5},
    {initialState}
  );
  try {
    graph.run({reset: true});
    const result = await graph.read();
    expect(result.unstable).toBe(0);
    expect(result.wet).toEqual([1, 1, 1, 1]);
    const expected = (Math.SQRT2 * 2 * initialState[1]) / Math.sqrt(2 ** 4 + 3.2 ** 4);
    // Scaling, normalization and inverse square root use fewer than 16 float32 unit roundoffs.
    for (const cell of [0, 1]) {
      expect(Math.abs(result.velocity[2 * cell] / expected - 1)).toBeLessThan(16 * 2 ** -24);
    }
    expect(result.velocity.slice(4)).toEqual([0, 0, 0, 0]);
  } finally {
    graph.destroy();
  }
}, 30000);

it('conserves solitary-pulse volume and transports its shape on WebGPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {
    grid,
    elevation,
    initialState,
    maximumDepth,
    timeStep,
    steps,
    amplitude,
    speed,
    origin,
    volume,
    squaredIntegral
  } = makeCompactSolitaryCase();
  const graph = createWaveGraph(device, grid, elevation, {maximumDepth}, {initialState});
  try {
    graph.run({reset: true});
    const initial = await graph.read();
    graph.run({timeStep}, steps);
    const advanced = await graph.read();
    const cellSize = grid.affine[0];
    for (const state of [initial, advanced]) {
      expect(state.unstable).toBe(0);
      expect(state.wet).toEqual(Array(elevation.length).fill(1));
      const measured = measureSolitary(state.surfaceElevation, grid.width, cellSize);
      // The finite-volume sum telescopes; 2e-5 covers accumulated float32 and quadrature error.
      expect(Math.abs(measured.rowVolume / volume - 1)).toBeLessThan(2e-5);
      expect(Math.abs(measured.volume / (volume * grid.height * cellSize) - 1)).toBeLessThan(2e-5);
      // Three stages per step, allowing eight unit roundoffs per stage in each row
      // for elevation update and blending at the pulse amplitude scale.
      expect(measured.rowDifference).toBeLessThan(2 * 3 * steps * 8 * 2 ** -24 * amplitude);
      // The squared integral is a pulse-shape criterion with 2% allowance for weak dispersion.
      expect(Math.abs(measured.squaredIntegral / squaredIntegral - 1)).toBeLessThan(0.02);
    }
    const {crest, crestPosition} = measureSolitary(advanced.surfaceElevation, grid.width, cellSize);
    const expectedTravel = steps * Math.fround(timeStep) * speed;
    expect(Math.abs(((crest + 0.5) * cellSize - origin) / expectedTravel - 1)).toBeLessThan(0.04);
    // The parabolic vertex resolves motion within one cell, so grid-centre alignment
    // cannot hide an error larger than 4% of the 4 m travel distance.
    expect(Math.abs((crestPosition - origin) / expectedTravel - 1)).toBeLessThan(0.04);
    expect(Math.abs(advanced.surfaceElevation[crest] / amplitude - 1)).toBeLessThan(0.12);
  } finally {
    graph.destroy();
  }
}, 60000);

it.runIf(import.meta.env['VITE_COAST07_PLANE_SLOPE'] === '1')(
  'conserves forward Airy flux and bounds reflection on a WebGPU plane slope',
  async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {grid, elevation, options, forcing, gauges} = makePlaneSlopeCase();
    const graph = createWaveGraph(device, grid, elevation, options, {gauges});
    try {
      graph.run({reset: true});
      for (let period = 0; period < 20; period++) {
        graph.run(forcing, 224, period === 0 ? forcing.components : undefined);
        expect(await graph.readStatus()).toBe(0);
      }
      const result = await graph.read();
      expect(result.gauges!.cursor).toEqual([0, 896]);
      const {offshore, onshore} = measurePlaneSlope(result.gauges!.surfaceElevation);
      expect(offshore.forward).toBeGreaterThan(0.001);
      // Allow 3% for finite cell spacing, weak nonlinearity and residual transients.
      expect(Math.abs(onshore.flux / offshore.flux - 1)).toBeLessThan(0.03);
      expect(offshore.reflection).toBeLessThan(0.03);
      expect(onshore.reflection).toBeLessThan(0.03);
    } finally {
      graph.destroy();
    }
  },
  120000
);
