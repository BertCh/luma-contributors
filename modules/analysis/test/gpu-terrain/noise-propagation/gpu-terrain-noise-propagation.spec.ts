// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import type {GPURasterCellSizeMode} from '../../../src/analysis-core/contracts/raster-grid';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTerrainNoisePropagation,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  getGPUTerrainNoisePropagationParameterValues
} from '../../../src/gpu-terrain/noise-propagation/index';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  computeTerrainNoise,
  makeSpectra,
  type TerrainNoiseOracleInput
} from './terrain-noise-oracle';

const RAW_BARRIER_NODATA = 42;

// Encode the physical fixture heights in the graph's raw storage units.
function encodeBarrierHeights(heights: Float32Array): Float32Array {
  return Float32Array.from(heights, height => 2 * (height - 1));
}

function createFixture(
  device: Device,
  initial: TerrainNoiseOracleInput & {declareBarrierNoData?: boolean},
  grid = makeGPURasterMetadata(initial),
  cellSizeMode: GPURasterCellSizeMode = 'uniform'
) {
  const {width, height} = grid;
  const cells = width * height;
  const graph = new GPUCommandGraph(device, {id: 'terrain-noise-test'});
  const elevation = createInputBuffer(device, initial.elevation);
  const elevationMask = createInputBuffer(device, new Uint32Array(cells).fill(1));
  const ground = initial.groundRaster ? createInputBuffer(device, initial.groundRaster) : undefined;
  const groundMask = ground ? createInputBuffer(device, new Uint32Array(cells).fill(1)) : undefined;
  const barrier = initial.barrierHeight
    ? createInputBuffer(device, encodeBarrierHeights(initial.barrierHeight))
    : undefined;
  const barrierMask = barrier
    ? createInputBuffer(device, new Uint32Array(cells).fill(1))
    : undefined;
  const positions = createInputBuffer(device, initial.sourcePositions);
  const spectra = createInputBuffer(device, initial.sourceSoundPowerLevels);
  const levels = createOutputBuffer(device, cells);
  const validity = createOutputBuffer(device, cells);
  const outOfRange = createOutputBuffer(device, cells);
  const complete = createOutputBuffer(device, 1);
  const approximation = createOutputBuffer(device, 1);
  const settings = new GPUParameterBuffer(device, {
    id: 'noise-settings',
    format: 'float32',
    length: GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
    values: getGPUTerrainNoisePropagationParameterValues({...initial, cellSizeMode}, grid)
  });
  const asBand = (name: string, values: typeof elevation, mask: typeof elevationMask) =>
    makeGPURasterBand(importGraphBuffer(graph, name, values, 'float32', cells), grid, {
      validity: importGraphBuffer(graph, `${name}-validity`, mask, 'uint32', cells)
    });
  const buffers = [
    elevation,
    elevationMask,
    positions,
    spectra,
    levels,
    validity,
    outOfRange,
    complete,
    approximation,
    ground,
    groundMask,
    barrier,
    barrierMask
  ];
  try {
    graph.add(
      new GPUTerrainNoisePropagation({
        grid,
        cellSizeMode,
        elevation: asBand('dem', elevation, elevationMask),
        groundFactor: ground && groundMask ? asBand('ground', ground, groundMask) : undefined,
        barrierHeight:
          barrier && barrierMask
            ? {
                ...asBand('barrier', barrier, barrierMask),
                noDataValue:
                  initial.declareBarrierNoData === false ? undefined : RAW_BARRIER_NODATA,
                scale: 0.5,
                offset: 1
              }
            : undefined,
        sourcePositions: importGraphBuffer(
          graph,
          'sources',
          positions,
          'float32x3',
          initial.sourcePositions.length / 3
        ),
        sourceSoundPowerLevels: importGraphBuffer(
          graph,
          'spectra',
          spectra,
          'float32',
          initial.sourceSoundPowerLevels.length
        ),
        parameters: settings.importToGraph(graph),
        maximumProfileSamples: initial.maximumProfileSamples,
        output: {
          soundPressureLevel: importGraphBuffer(graph, 'levels', levels, 'float32', cells),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32', cells),
          outOfRange: importGraphBuffer(graph, 'out-of-range', outOfRange, 'uint32', cells),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    return {
      async run(input: TerrainNoiseOracleInput, frameGrid = grid, frameMode = cellSizeMode) {
        elevation.write(input.elevation);
        elevationMask.write(input.elevationValidity ?? new Uint32Array(cells).fill(1));
        if (input.groundRaster) ground?.write(input.groundRaster);
        groundMask?.write(input.groundValidity ?? new Uint32Array(cells).fill(1));
        if (input.barrierHeight) barrier?.write(encodeBarrierHeights(input.barrierHeight));
        barrierMask?.write(input.barrierValidity ?? new Uint32Array(cells).fill(1));
        positions.write(input.sourcePositions);
        spectra.write(input.sourceSoundPowerLevels);
        settings.write(
          getGPUTerrainNoisePropagationParameterValues(
            {...input, cellSizeMode: frameMode},
            frameGrid
          )
        );
        submitGraph(device, compiled, undefined);
        return {
          levels: await readFloat32(levels),
          validity: await readUint32(validity),
          outOfRange: await readUint32(outOfRange),
          complete: await readUint32(complete),
          approximation: await readUint32(approximation)
        };
      },
      destroy() {
        compiled.destroy();
        settings.destroy();
        for (const buffer of buffers) buffer?.destroy();
      }
    };
  } catch (error) {
    settings.destroy();
    for (const buffer of buffers) buffer?.destroy();
    throw error;
  }
}

async function compare(
  fixture: ReturnType<typeof createFixture>,
  input: TerrainNoiseOracleInput,
  grid?: ReturnType<typeof makeGPURasterMetadata>
): Promise<number[]> {
  const result = await fixture.run(input, grid);
  const expected = computeTerrainNoise(input);
  const expectedValidity = Array.from(expected, level => Number(!Number.isNaN(level)));
  expect(result.validity).toEqual(expectedValidity);
  expect(result.complete).toEqual([expectedValidity.every(validity => validity !== 0) ? 1 : 0]);
  expect(result.approximation).toEqual([1]);
  expect(result.levels).toHaveLength(expected.length);
  for (const [index, level] of expected.entries()) {
    if (Number.isNaN(level)) {
      expect(result.levels[index], `receiver ${index}`).toBeNaN();
    } else if (level === -Infinity) {
      expect(result.levels[index], `receiver ${index}`).toBe(-Infinity);
    } else {
      // Absolute dB tolerance covers float32 geometry, attenuation and parallel summation.
      expect(Math.abs(result.levels[index] - level), `receiver ${index}`).toBeLessThan(0.003);
    }
  }
  return result.levels;
}

const INPUT: TerrainNoiseOracleInput = {
  width: 9,
  height: 3,
  cellSize: [10, 15],
  elevation: new Float32Array(27),
  sourcePositions: Float32Array.of(0, 1, 1),
  sourceSoundPowerLevels: makeSpectra({1000: 100}),
  atmosphericAbsorption: new Float32Array(8),
  receiverHeight: 1,
  groundFactor: 0,
  maximumProfileSamples: 16
};

function barrierLineInput(width: number, cellSize = 10): TerrainNoiseOracleInput {
  return {
    ...INPUT,
    width,
    height: 1,
    cellSize: [cellSize, 1],
    elevation: new Float32Array(width),
    sourcePositions: Float32Array.of(0, 0, 1),
    barrierHeight: new Float32Array(width)
  };
}

function screenedLevelAtOneKilohertz(distance: number, excess: number): number {
  return 89 - 20 * Math.log10(distance) - Math.min(20, 10 * Math.log10(3 + (20000 / 340) * excess));
}

it('screens a thin barrier on sloped terrain and keeps both endpoint altitudes tied to the DEM', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...INPUT,
    width: 5,
    height: 1,
    elevation: Float32Array.of(50, 51, 52, 53, 54),
    sourcePositions: Float32Array.of(0, 0, 1),
    barrierHeight: new Float32Array(5)
  };
  const fixture = createFixture(device, input);
  try {
    const direct = Math.hypot(20, 2);
    const freeField = await compare(fixture, input);
    expect(freeField[2]).toBeCloseTo(92 - 20 * Math.log10(direct), 3);

    const barrierHeight = Float32Array.of(99, 3, 80, 0, 0);
    const screened = await compare(fixture, {...input, barrierHeight});
    const excess = Math.hypot(10, 3) + Math.hypot(10, 1) - direct;
    const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
    expect(screened[2]).toBeCloseTo(89 - 20 * Math.log10(direct) - diffraction, 3);
    // Column 1 is an endpoint here, so the same tall barrier leaves its level alone.
    expect(screened[1]).toBe(freeField[1]);

    const reversed = await compare(fixture, {
      ...input,
      sourcePositions: Float32Array.of(2, 0, 1),
      barrierHeight
    });
    expect(reversed[0]).toBeCloseTo(screened[2], 3);

    for (const changes of [
      {barrierHeight, barrierValidity: Uint32Array.of(1, 0, 1, 1, 1)},
      {barrierHeight: Float32Array.of(99, -1, 80, 0, 0)}
    ]) {
      const unresolved = await compare(fixture, {...input, ...changes});
      expect(unresolved[1]).toBe(freeField[1]);
      expect(unresolved[2]).toBeNaN();
    }
    expect(await compare(fixture, input)).toEqual(freeField);
  } finally {
    fixture.destroy();
  }
});

it('limits edge ties to the final maximum clearance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...barrierLineInput(7),
    barrierHeight: Float32Array.of(0, 2, 2 + 2 ** -18, 2 + 2 ** -17, 0, 0, 0)
  };
  const fixture = createFixture(device, input);
  try {
    const levels = await compare(fixture, input);
    // The maximum is at column 3. Column 2 is within its tolerance and has greater
    // path excess. Column 1 has the largest excess but is outside the final tolerance.
    const clearance = 1 + 2 ** -18;
    const excess = Math.hypot(20, clearance) + Math.hypot(40, clearance) - 60;
    expect(levels[6]).toBeCloseTo(screenedLevelAtOneKilohertz(60, excess), 3);
  } finally {
    fixture.destroy();
  }
});

it('uses the clearance bound at grazing and adds barrier height to interior DEM relief', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const clear = barrierLineInput(3);
  const fixture = createFixture(device, clear);
  try {
    const grazing = await compare(fixture, {
      ...clear,
      barrierHeight: Float32Array.of(0, 1 + 2 ** -23, 0)
    });
    expect(grazing[2]).toBeCloseTo(92 - 20 * Math.log10(20), 3);
    const clearance = 2 ** -12;
    const aboveBound = await compare(fixture, {
      ...clear,
      barrierHeight: Float32Array.of(0, 1 + clearance, 0)
    });
    expect(aboveBound[2]).toBeCloseTo(
      screenedLevelAtOneKilohertz(20, 2 * Math.hypot(10, clearance) - 20),
      3
    );

    const ridge = {...clear, elevation: Float32Array.of(0, 2, 0)};
    const withBarrier = await compare(fixture, {...ridge, barrierHeight: Float32Array.of(0, 1, 0)});
    expect(withBarrier[2]).toBeCloseTo(screenedLevelAtOneKilohertz(20, 2 * Math.sqrt(104) - 20), 3);
    const ridgeOnly = await compare(fixture, ridge);
    expect(ridgeOnly[2]).toBeCloseTo(screenedLevelAtOneKilohertz(20, 2 * Math.sqrt(101) - 20), 3);
    const legacyInput = {...ridge, barrierHeight: undefined};
    const legacy = createFixture(device, legacyInput);
    try {
      expect(ridgeOnly).toEqual(await compare(legacy, legacyInput));
    } finally {
      legacy.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('recognizes raw no-data before decoding a valid positive height', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The middle cell has a nonzero validity mask and raw value 42 on both graphs.
  const input = {...barrierLineInput(3), barrierHeight: Float32Array.of(0, 22, 0)};
  const withNoData = createFixture(device, input);
  try {
    const missing = await withNoData.run(input);
    expect(missing.validity).toEqual([1, 1, 0]);
    expect(missing.levels[2]).toBeNaN();
    expect(missing.complete).toEqual([0]);
    const withoutNoData = createFixture(device, {...input, declareBarrierNoData: false});
    try {
      const resolved = await compare(withoutNoData, input);
      expect(resolved[2]).toBeCloseTo(69 - 20 * Math.log10(20), 3);
    } finally {
      withoutNoData.destroy();
    }
  } finally {
    withNoData.destroy();
  }
});

it('rewrites the range flag when a long path loses and regains its barrier sample', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {...barrierLineInput(3, 600), barrierHeight: Float32Array.of(0, 3, 0)};
  const fixture = createFixture(device, input);
  try {
    for (const middleValidity of [1, 0, 1]) {
      const result = await fixture.run({
        ...input,
        barrierValidity: Uint32Array.of(1, middleValidity, 1)
      });
      expect(result.outOfRange).toEqual([0, 0, middleValidity]);
      expect(result.validity).toEqual([1, 1, middleValidity]);
      expect(result.complete).toEqual([middleValidity]);
      expect(result.approximation).toEqual([1]);
      if (middleValidity) expect(Number.isFinite(result.levels[2])).toBe(true);
      else expect(result.levels[2]).toBeNaN();
    }
  } finally {
    fixture.destroy();
  }
});

it('accepts the barrier height limit and marks an above-limit corner unresolved', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = barrierLineInput(17);
  const fixture = createFixture(device, input);
  try {
    const barrierHeight = new Float32Array(17);
    barrierHeight[8] = 2 ** 116;
    const atLimit = await compare(fixture, {...input, barrierHeight});
    expect(atLimit[16]).toBeCloseTo(69 - 20 * Math.log10(160), 3);

    // The next float32 above the inclusive limit must fail even when arithmetic would fit.
    barrierHeight[8] = 2 ** 116 * (1 + 2 ** -23);
    const aboveLimit = await compare(fixture, {...input, barrierHeight});
    expect(aboveLimit[16]).toBeNaN();
    expect(Number.isFinite(aboveLimit[8])).toBe(true);

    barrierHeight[8] = 2 ** 124;
    const extreme = await compare(fixture, {...input, barrierHeight});
    expect(extreme[16]).toBeNaN();
  } finally {
    fixture.destroy();
  }
});

it('bilinearly samples the barrier with a separate ground-factor raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {
    ...INPUT,
    width: 3,
    height: 2,
    cellSize: [10, 10] as const,
    elevation: new Float32Array(6),
    groundRaster: Float32Array.of(0, 1, 0, 0, 1, 0),
    sourcePositions: Float32Array.of(0.5, 0.5, 1)
  };
  const legacy = createFixture(device, input);
  try {
    const clear = {...input, barrierHeight: new Float32Array(6)};
    const fixture = createFixture(device, clear);
    try {
      expect(await compare(fixture, clear)).toEqual(await compare(legacy, input));
      const barrierHeight = Float32Array.of(0, 8, 0, 0, 0, 0);
      const screened = await compare(fixture, {...input, barrierHeight});
      // Receiver (2, 0) has one interior sample at (1.25, 0.25). Its barrier height
      // is 8 × 0.75 × 0.75 = 4.5 m, with 3.5 m clearance over the horizontal ray.
      const direct = Math.hypot(15, 5);
      const excess = 2 * Math.hypot(direct / 2, 3.5) - direct;
      const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
      expect(screened[2]).toBeCloseTo(89 - 20 * Math.log10(direct) - diffraction, 3);
      const elevated = await compare(fixture, {
        ...input,
        barrierHeight,
        elevation: new Float32Array(6).fill(2 ** 26)
      });
      expect(elevated[2]).toBe(screened[2]);

      const masked = await compare(fixture, {
        ...input,
        barrierHeight,
        barrierValidity: Uint32Array.of(1, 1, 1, 1, 1, 0)
      });
      expect(masked[2]).toBeNaN(); // The corner at (2, 1) has weight 1/16 at the midpoint.
      const invalidGround = await compare(fixture, {
        ...input,
        barrierHeight,
        groundValidity: Uint32Array.of(1, 0, 1, 1, 1, 1)
      });
      expect(invalidGround[2]).toBeNaN(); // The nearest ground-factor cell is (1, 0).
    } finally {
      fixture.destroy();
    }
  } finally {
    legacy.destroy();
  }
});

it('matches flat-ground spreading, atmospheric losses and the energetic A-weighted total on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = {
    ...INPUT,
    sourcePositions: Float32Array.of(0, 1, 1, 0, 1, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}, {1000: 100})
  };
  const fixture = createFixture(device, initial);
  try {
    const flat = await compare(fixture, initial);
    expect(flat[10] - flat[11]).toBeCloseTo(6.0206, 2);
    expect(flat[10]).toBeCloseTo(75.0103, 2);

    const grid = makeGPURasterMetadata({width: 9, height: 3, cellSize: [20, 15]});
    const varied = {
      ...initial,
      cellSize: [20, 15] as const,
      receiverHeight: 2,
      groundFactor: 0.65,
      atmosphericAbsorption: Float32Array.of(0.1, 0.3, 0.8, 2.1, 4.8, 13, 25, 33),
      sourcePositions: Float32Array.of(0.5, 0.5, 1, 7, 1, 2),
      sourceSoundPowerLevels: makeSpectra(
        {63: 105, 125: 83, 250: 89, 500: 90, 1000: 88, 2000: 91, 4000: 84, 8000: 79},
        {500: 119, 4000: 108}
      )
    };
    await compare(fixture, varied, grid);
    const quiet = await compare(fixture, {
      ...initial,
      sourceSoundPowerLevels: makeSpectra({1000: -650}, {1000: -650})
    });
    expect(quiet[10]).toBeCloseTo(-674.9897, 2);
    await compare(fixture, {...varied, sourceSoundPowerLevels: makeSpectra({}, {})}, grid);
    await compare(fixture, {...varied, sourcePositions: Float32Array.of(-1, 1, 1, 7, 1, 2)}, grid);
    await compare(fixture, initial);
  } finally {
    fixture.destroy();
  }
});

it('selects the highest obstruction, caps diffraction and propagates missing profile cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const groundRaster = Float32Array.from({length: 27}, (_, index) => (index % 9 >= 4 ? 1 : 0));
  const initial = {...INPUT, groundRaster, groundFactor: 0.95};
  const fixture = createFixture(device, initial);
  const coarseFixture = createFixture(device, {...initial, maximumProfileSamples: 0});
  try {
    const flat = await compare(fixture, initial);
    const ridges = Float32Array.from({length: 27}, (_, index) =>
      index % 9 === 2 ? 1.25 : index % 9 === 4 ? 35 : 0
    );
    const lowRidges = Float32Array.from(ridges, height => Math.min(height, 3));
    const partiallyScreened = await compare(fixture, {...initial, elevation: lowRidges});
    const pathExcess = 2 * Math.hypot(40, 2) - 80;
    const diffraction = 10 * Math.log10(3 + ((20 * 1000) / 340) * pathExcess);
    expect(partiallyScreened[17]).toBeCloseTo(89 - 20 * Math.log10(80) - diffraction, 2);

    const screened = await compare(fixture, {...initial, elevation: ridges});
    // Receiver column 8, row 1 has an 80 m path over a high second ridge. The 20 dB cap applies.
    expect(screened[17]).toBeCloseTo(69 - 20 * Math.log10(80), 2);
    expect(flat[17] - screened[17]).toBeGreaterThan(18);

    const endpointOnly = {...initial, maximumProfileSamples: 0};
    const coarseFlat = await compare(coarseFixture, endpointOnly);
    const coarseRidge = await compare(coarseFixture, {...endpointOnly, elevation: ridges});
    expect(coarseRidge[17]).toBeCloseTo(coarseFlat[17], 2);

    // Endpoint averaging gives G = 1/2. The full profile gives G = (4 + 1/2) / 8.
    // At 1 kHz with 1 m endpoint heights, q = 1 - 60/80 and ground loss is
    // -3 - 3*q + G * (2 * endpointCoefficient + 3*q).
    const endpointCoefficient = 1.5 + 5 * Math.exp(-0.9) * (1 - Math.exp(-80 / 50));
    const groundSensitivity = 2 * endpointCoefficient + 0.75;
    const hardGroundLevel = 100 - 11 - 20 * Math.log10(80) + 3.75;
    expect(coarseRidge[17]).toBeCloseTo(hardGroundLevel - 0.5 * groundSensitivity, 2);
    expect(flat[17]).toBeCloseTo(hardGroundLevel - (4.5 / 8) * groundSensitivity, 2);

    const mask = new Uint32Array(27).fill(1);
    mask[13] = 0; // Ridge center on the ray to receiver 17, with valid endpoints.
    const missingElevation = await compare(fixture, {
      ...initial,
      elevation: ridges,
      elevationValidity: mask
    });
    expect(missingElevation[17]).toBeNaN();
    expect(Number.isFinite(missingElevation[10])).toBe(true);
    const missingGround = await compare(fixture, {...initial, groundValidity: mask});
    expect(missingGround[17]).toBeNaN();
    await compare(fixture, initial);
  } finally {
    coarseFixture.destroy();
    fixture.destroy();
  }
});

it('samples a distributed midpoint when a positive profile budget binds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input = {...INPUT, maximumProfileSamples: 1};
  const fixture = createFixture(device, input);
  try {
    const elevationWithRidge = (column: number) =>
      Float32Array.from({length: 27}, (_, index) => (index % 9 === column ? 35 : 0));
    const midpoint = await compare(fixture, {...input, elevation: elevationWithRidge(4)});
    const offMidpoint = await compare(fixture, {...input, elevation: elevationWithRidge(2)});
    // Only the midpoint obstruction is sampled on the 80 m ray to row 1, column 8.
    expect(midpoint[17]).toBeCloseTo(69 - 20 * Math.log10(80), 2);
    expect(offMidpoint[17]).toBeCloseTo(92.75 - 20 * Math.log10(80), 2);
  } finally {
    fixture.destroy();
  }
});

it('keeps an exactly grazing ray clear and diffracts a genuinely obstructed neighbor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const elevation = new Float32Array(42);
  elevation[1] = 2;
  elevation[41] = 41;
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 42,
    height: 1,
    cellSize: [1, 1],
    elevation,
    sourcePositions: Float32Array.of(0, 0, 1),
    maximumProfileSamples: 40
  };
  const fixture = createFixture(device, input);
  try {
    const direct = Math.hypot(41, 41);
    const grazing = await compare(fixture, input);
    expect(grazing[41]).toBeCloseTo(92 - 20 * Math.log10(direct), 2);

    const raised = elevation.slice();
    raised[1] += 1 / 64;
    const obstructed = await compare(fixture, {...input, elevation: raised});
    const excess = Math.hypot(1, 1 + 1 / 64) + Math.hypot(40, 40 - 1 / 64) - direct;
    const diffraction = 10 * Math.log10(3 + (20000 / 340) * excess);
    expect(obstructed[41]).toBeCloseTo(89 - 20 * Math.log10(direct) - diffraction, 2);
  } finally {
    fixture.destroy();
  }
});

it('keeps a bilinear grazing ray clear across common elevation shifts', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const unit = 2 ** -13;
  const upperGround = 1024 + unit;
  const lowerGround = 1024 + 2 * unit;
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 3,
    height: 2,
    cellSize: [1, 1],
    elevation: Float32Array.of(
      upperGround,
      upperGround + 1,
      upperGround,
      lowerGround,
      lowerGround + 1,
      lowerGround
    ),
    sourcePositions: Float32Array.of(0, 0, 1)
  };
  const fixture = createFixture(device, input);
  try {
    const clearLevel = 92 - 20 * Math.log10(Math.hypot(2, 1, unit));
    const shifted = Float32Array.from(input.elevation, value => value - 1024);
    for (const elevation of [input.elevation, shifted]) {
      const grazing = await compare(fixture, {...input, elevation});
      expect(grazing[5]).toBeCloseTo(clearLevel, 2);
      const raised = elevation.slice();
      raised[1] += 1 / 64;
      raised[4] += 1 / 64;
      const screened = await compare(fixture, {...input, elevation: raised});
      expect(screened[5]).toBeLessThan(clearLevel - 7);
    }
  } finally {
    fixture.destroy();
  }
});

it('samples the correct ground mask just below, at, and just above a cell midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 2,
    height: 1,
    cellSize: [1, 1],
    elevation: new Float32Array(2),
    groundRaster: Float32Array.of(0, 1),
    sourcePositions: Float32Array.of(0, 0, 1)
  };
  const fixture = createFixture(device, input);
  try {
    for (const [position, validSourceCell] of [
      [0.5 - 2 ** -25, 0],
      [0.5, 1],
      [0.5 + 2 ** -24, 1]
    ]) {
      const sourcePositions = Float32Array.of(position, 0, 1);
      for (const validCell of [0, 1]) {
        const groundValidity = Uint32Array.of(Number(validCell === 0), Number(validCell === 1));
        const levels = await compare(fixture, {...input, sourcePositions, groundValidity});
        expect(levels.map(Number.isFinite)).toEqual([
          validSourceCell === 0 && validCell === 0,
          validSourceCell === 1 && validCell === 1
        ]);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('flags receivers with an audible path beyond 1,000 metres and resets flags on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 2,
    height: 1,
    cellSize: [1001, 1],
    elevation: new Float32Array(2),
    sourcePositions: Float32Array.of(0, 0, 1, 1, 0, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}, {1000: 100})
  };
  const fixture = createFixture(device, input);
  try {
    for (const [spacing, expected] of [
      [1001, [1, 1]],
      [999, [0, 0]],
      [1000, [0, 0]]
    ] as const) {
      const grid = makeGPURasterMetadata({...input, cellSize: [spacing, 1]});
      const result = await fixture.run(input, grid);
      expect(result.outOfRange).toEqual(expected);
      expect(result.validity).toEqual([1, 1]);
      expect(result.complete).toEqual([1]);
      expect(result.approximation).toEqual([1]);
    }
    const exactHorizontal = makeGPURasterMetadata({...input, cellSize: [1000, 1]});
    expect((await fixture.run({...input, receiverHeight: 11}, exactHorizontal)).outOfRange).toEqual(
      [1, 1]
    );
    const firstSourceOnly = await fixture.run({
      ...input,
      sourceSoundPowerLevels: makeSpectra({1000: 100}, {})
    });
    expect(firstSourceOnly.outOfRange).toEqual([0, 1]);
    expect(firstSourceOnly.validity).toEqual([1, 1]);
    const unresolved = await fixture.run({...input, elevationValidity: Uint32Array.of(1, 0)});
    expect(unresolved.outOfRange).toEqual([0, 0]);
    expect(unresolved.validity).toEqual([0, 0]);
    const silence = await fixture.run({...input, sourceSoundPowerLevels: makeSpectra({}, {})});
    expect(silence.levels).toEqual([-Infinity, -Infinity]);
    expect(silence.outOfRange).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the larger diffracted path excess for equal clearances in both directions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const elevation = new Float32Array(11);
  elevation[1] = 3;
  elevation[5] = 3;
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 11,
    height: 1,
    elevation,
    sourcePositions: Float32Array.of(0, 0, 1)
  };
  const fixture = createFixture(device, input);
  try {
    const forward = await compare(fixture, input);
    const reverse = await compare(fixture, {...input, sourcePositions: Float32Array.of(10, 0, 1)});
    // The ridge 10 m from an endpoint has greater excess than the centered ridge.
    const excess = Math.hypot(10, 2) + Math.hypot(90, 2) - 100;
    const expected = 49 - 10 * Math.log10(3 + (20000 / 340) * excess);
    expect(forward[10]).toBeCloseTo(expected, 2);
    expect(reverse[0]).toBeCloseTo(expected, 2);
    expect(forward[10]).toBeCloseTo(reverse[0], 4);

    // Mirroring puts the greater-excess edge after the centered edge in raster order.
    const mirrored = await compare(fixture, {...input, elevation: elevation.slice().reverse()});
    expect(mirrored[10]).toBeCloseTo(expected, 2);
  } finally {
    fixture.destroy();
  }
});

it('uses reference divergence at coincidence and actual divergences at 0.5 m and 1 m', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 3,
    height: 1,
    cellSize: [0.5, 1],
    elevation: new Float32Array(3),
    sourcePositions: Float32Array.of(0, 0, 1)
  };
  const fixture = createFixture(device, input);
  try {
    const levels = await compare(fixture, input);
    expect(levels[0]).toBeCloseTo(92, 3);
    expect(levels[1]).toBeCloseTo(98.0206, 3);
    expect(levels[2]).toBeCloseTo(92, 3);
  } finally {
    fixture.destroy();
  }
});

const WGS84_RADIUS = 6378137;
const WGS84_ECCENTRICITY_SQUARED = 0.0066943799901413165;

function getWgs84Radii(latitude: number): readonly [number, number] {
  const curvature = 1 - WGS84_ECCENTRICITY_SQUARED * Math.sin(latitude) ** 2;
  return [
    WGS84_RADIUS / Math.sqrt(curvature),
    (WGS84_RADIUS * (1 - WGS84_ECCENTRICITY_SQUARED)) / curvature ** 1.5
  ];
}

it('uses the geographic ray midpoint row and preserves the mode across affine replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cellSize = [6, 10] as const;
  const makeGrid = (northEdge: number) =>
    makeGPURasterMetadata({width: 3, height: 3, cellSize, origin: [0, northEdge]});
  const makeCellSizeAtMidpoint = (northEdge: number) => (row: number) => {
    const latitude = ((northEdge - (row + 0.5) * cellSize[1]) * Math.PI) / 180;
    const [primeVertical, meridional] = getWgs84Radii(latitude);
    return [
      ((cellSize[0] * Math.PI) / 180) * primeVertical * Math.cos(latitude),
      ((cellSize[1] * Math.PI) / 180) * meridional
    ] as const;
  };
  const grid = makeGrid(75);
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 3,
    height: 3,
    cellSize,
    elevation: new Float32Array(9),
    sourcePositions: Float32Array.of(0, 0, 1),
    cellSizeAtMidpoint: makeCellSizeAtMidpoint(75)
  };
  const fixture = createFixture(device, input, grid, 'geographic');
  try {
    const geographic = await compare(fixture, input);
    // The last cell's ray goes from 70° to 50°. Its scale is evaluated at 60°.
    const midpointDistance = 2 * Math.hypot(...makeCellSizeAtMidpoint(75)(1));
    const sourceRowDistance = 2 * Math.hypot(...makeCellSizeAtMidpoint(75)(0));
    const levelAt = (distance: number) => 95 - 20 * Math.log10(distance) - 180 / distance;
    expect(geographic[8]).toBeCloseTo(levelAt(midpointDistance), 3);
    expect(Math.abs(geographic[8] - levelAt(sourceRowDistance))).toBeGreaterThan(0.1);

    // A uniform packet for a rotated affine cannot silently replay on a geographic graph.
    const rotated = {...grid, affine: [0, -6, 0, 10, 0, 60] as const};
    const mismatched = await fixture.run(input, rotated, 'uniform');
    expect(mismatched.validity).toEqual(new Array(9).fill(0));
    expect(mismatched.complete).toEqual([0]);
    expect(mismatched.levels.every(Number.isNaN)).toBe(true);

    const replay = await compare(
      fixture,
      {...input, cellSizeAtMidpoint: makeCellSizeAtMidpoint(65)},
      makeGrid(65)
    );
    expect(Math.abs(geographic[8] - replay[8])).toBeGreaterThan(0.1);
  } finally {
    fixture.destroy();
  }
});

it('converts Web Mercator column and row spacing to WGS84 ground metres', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const latitude = Math.PI / 3;
  const projectedY = WGS84_RADIUS * Math.asinh(Math.tan(latitude));
  const cellSize = [80, 40] as const;
  const northEdge = projectedY + 1.5 * cellSize[1];
  const grid = {
    ...makeGPURasterMetadata({width: 2, height: 3, cellSize, origin: [0, northEdge]}),
    coordinateReferenceSystem: {authority: 'EPSG:3857'}
  };
  const cellSizeAtMidpoint = (row: number) => {
    const midpointY = northEdge - (row + 0.5) * cellSize[1];
    const midpointLatitude = Math.atan(Math.sinh(midpointY / WGS84_RADIUS));
    const [primeVertical, meridional] = getWgs84Radii(midpointLatitude);
    const scale = Math.cos(midpointLatitude) / WGS84_RADIUS;
    return [cellSize[0] * primeVertical * scale, cellSize[1] * meridional * scale] as const;
  };
  const input: TerrainNoiseOracleInput = {
    ...INPUT,
    width: 2,
    height: 3,
    cellSize,
    elevation: new Float32Array(6),
    sourcePositions: Float32Array.of(0, 0, 1),
    cellSizeAtMidpoint
  };
  const fixture = createFixture(device, input, grid, 'web-mercator');
  try {
    const levels = await compare(fixture, input);
    const [primeVertical, meridional] = getWgs84Radii(latitude);
    const distance = Math.hypot(40 * primeVertical, 40 * meridional) / WGS84_RADIUS;
    expect(levels[5]).toBeCloseTo(92 - 20 * Math.log10(distance), 3);
  } finally {
    fixture.destroy();
  }
});
