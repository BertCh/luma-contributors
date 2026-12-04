// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  computeWaveBreakingOnCPU,
  computeWaveRefractionOnCPU,
  getGPUWaveBreakingParameterValues,
  getGPUWaveRefractionParameterValues,
  GPU_WAVE_BREAKING_PARAMETER_LENGTH,
  GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
  GPUWaveBreaking,
  GPUWaveRefraction,
  type GPUWaveRefractionSettings
} from '../../../src/raster-analysis/wave-refraction/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makePlanarBeach, makeShoal, makeWaveGrid} from './wave-refraction-fixtures';

type FixtureOptions = {
  grid: GPURasterMetadata;
  elevation: Float32Array;
  elevationValidity?: Uint32Array;
  settings: GPUWaveRefractionSettings;
  raysPerCell?: number;
  maximumSteps?: number;
  /** Boundary height of the single component; adds a GPUWaveBreaking stage. */
  breakingHeight?: number;
};

function makeFixture(device: Device, options: FixtureOptions) {
  const {grid, settings} = options;
  const cellCount = grid.width * grid.height;
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  };
  const result = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return buffer;
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'refraction-parameters',
    format: 'float32',
    length: GPU_WAVE_REFRACTION_PARAMETER_LENGTH,
    values: getGPUWaveRefractionParameterValues(settings, grid)
  });
  owned.push(parameters.buffer);
  const breakingParameters = new GPUParameterBuffer(device, {
    id: 'breaking-parameters',
    format: 'float32',
    length: GPU_WAVE_BREAKING_PARAMETER_LENGTH,
    values: getGPUWaveBreakingParameterValues({
      heights: [options.breakingHeight ?? 1],
      waterLevel: settings.waterLevel,
      minimumDepth: settings.minimumDepth
    })
  });
  owned.push(breakingParameters.buffer);
  const readbacks = {
    energyRatio: result(cellCount),
    direction: result(cellCount * 2),
    rayDensity: result(cellCount),
    boundaryShare: result(cellCount),
    arrivalTime: result(cellCount),
    validity: result(cellCount),
    iterationLimitReached: result(1),
    converged: result(1),
    significantHeight: result(cellCount),
    breakingFraction: result(cellCount),
    unbrokenHeight: result(cellCount),
    meanDirection: result(cellCount * 2),
    breakingValidity: result(cellCount)
  };
  try {
    const elevation: GPURasterBand<'float32'> = {
      id: 'elevation',
      format: 'float32',
      validity: options.elevationValidity
        ? importGraphBuffer(
            graph,
            'elevation-validity',
            input(options.elevationValidity),
            'uint32',
            cellCount
          )
        : undefined,
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(
          graph,
          'elevation',
          input(options.elevation),
          'float32',
          cellCount
        )
      }
    };
    const energyRatio = importGraphBuffer(
      graph,
      'energy-ratio',
      readbacks.energyRatio,
      'float32',
      cellCount
    );
    const direction = importGraphBuffer(
      graph,
      'direction',
      readbacks.direction,
      'float32x2',
      cellCount
    );
    const refraction = new GPUWaveRefraction({
      grid,
      elevation,
      parameters: parameters.importToGraph(graph),
      raysPerCell: options.raysPerCell,
      directionBinCount: settings.directionBinCount,
      maximumSteps: options.maximumSteps,
      output: {
        energyRatio,
        direction,
        rayDensity: importGraphBuffer(
          graph,
          'ray-density',
          readbacks.rayDensity,
          'float32',
          cellCount
        ),
        boundaryShare: importGraphBuffer(
          graph,
          'boundary-share',
          readbacks.boundaryShare,
          'float32',
          cellCount
        ),
        arrivalTime: importGraphBuffer(
          graph,
          'arrival-time',
          readbacks.arrivalTime,
          'float32',
          cellCount
        ),
        validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', cellCount),
        status: {
          converged: importGraphBuffer(graph, 'converged', readbacks.converged, 'uint32', 1),
          iterationLimitReached: importGraphBuffer(
            graph,
            'limit',
            readbacks.iterationLimitReached,
            'uint32',
            1
          )
        }
      }
    });
    refraction.addToGraph(graph);
    new GPUWaveBreaking({
      grid,
      elevation,
      components: [{energyRatio, direction}],
      parameters: breakingParameters.importToGraph(graph),
      output: {
        significantHeight: importGraphBuffer(
          graph,
          'significant-height',
          readbacks.significantHeight,
          'float32',
          cellCount
        ),
        breakingFraction: importGraphBuffer(
          graph,
          'breaking-fraction',
          readbacks.breakingFraction,
          'float32',
          cellCount
        ),
        unbrokenHeight: importGraphBuffer(
          graph,
          'unbroken-height',
          readbacks.unbrokenHeight,
          'float32',
          cellCount
        ),
        direction: importGraphBuffer(
          graph,
          'mean-direction',
          readbacks.meanDirection,
          'float32x2',
          cellCount
        ),
        validity: importGraphBuffer(
          graph,
          'breaking-validity',
          readbacks.breakingValidity,
          'uint32',
          cellCount
        )
      }
    }).addToGraph(graph);
    const compiled = graph.compile();
    return {
      parameters,
      rayCount: refraction.rayCount,
      async run() {
        submitGraph(device, compiled);
        const [
          energy,
          directions,
          rayDensity,
          boundaryShare,
          arrivalTime,
          validity,
          [iterationLimitReached],
          [converged],
          significantHeight,
          breakingFraction,
          unbrokenHeight,
          meanDirection,
          breakingValidity
        ] = await Promise.all([
          readFloat32(readbacks.energyRatio),
          readFloat32(readbacks.direction),
          readFloat32(readbacks.rayDensity),
          readFloat32(readbacks.boundaryShare),
          readFloat32(readbacks.arrivalTime),
          readUint32(readbacks.validity),
          readUint32(readbacks.iterationLimitReached),
          readUint32(readbacks.converged),
          readFloat32(readbacks.significantHeight),
          readFloat32(readbacks.breakingFraction),
          readFloat32(readbacks.unbrokenHeight),
          readFloat32(readbacks.meanDirection),
          readUint32(readbacks.breakingValidity)
        ]);
        return {
          energyRatio: energy,
          direction: directions,
          rayDensity,
          boundaryShare,
          arrivalTime,
          validity,
          iterationLimitReached,
          converged,
          significantHeight,
          breakingFraction,
          unbrokenHeight,
          meanDirection,
          breakingValidity
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of owned) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of owned) buffer.destroy();
    throw error;
  }
}

/** Largest difference, relative to `floor` or the expected magnitude, failing on any NaN mismatch. */
function getMaximumDeviation(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  floor: number
): number {
  expect(actual.length).toBe(expected.length);
  let maximum = 0;
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(Number.isNaN(actual[index])).toBe(true);
      continue;
    }
    expect(Number.isFinite(actual[index])).toBe(true);
    const deviation =
      Math.abs(actual[index] - expected[index]) / Math.max(Math.abs(expected[index]), floor);
    maximum = Math.max(maximum, deviation);
  }
  return maximum;
}

it('GPUWaveRefraction matches the CPU reference on a planar beach with oblique incidence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeWaveGrid(96, 112, 25);
  const elevation = makePlanarBeach(96, 112, 25, 0.03);
  const settings: GPUWaveRefractionSettings = {period: 12, directionFromDegrees: 240};
  const fixture = makeFixture(device, {grid, elevation, settings, breakingHeight: 1.5});
  try {
    const actual = await fixture.run();
    const expected = computeWaveRefractionOnCPU({grid, elevation, settings});
    expect(actual.validity).toEqual(Array.from(expected.validity));
    expect(actual.iterationLimitReached).toBe(0);
    expect(actual.converged).toBe(1);
    // Float32 integration and fixed-point deposits against float64: a few parts in a thousand of
    // the unit incoming density.
    expect(getMaximumDeviation(actual.energyRatio, expected.energyRatio, 1)).toBeLessThan(5e-3);
    expect(getMaximumDeviation(actual.rayDensity, expected.rayDensity, 1)).toBeLessThan(5e-3);
    expect(getMaximumDeviation(actual.direction, expected.direction, 1)).toBeLessThan(2e-3);
    expect(getMaximumDeviation(actual.boundaryShare, expected.boundaryShare, 1)).toBeLessThan(5e-3);
    expect(getMaximumDeviation(actual.arrivalTime, expected.arrivalTime, 1)).toBeLessThan(2e-3);

    const breaking = computeWaveBreakingOnCPU({
      elevation,
      components: [{energyRatio: expected.energyRatio, direction: expected.direction}],
      settings: {heights: [1.5]}
    });
    expect(actual.breakingValidity).toEqual(Array.from(breaking.validity));
    expect(getMaximumDeviation(actual.unbrokenHeight, breaking.unbrokenHeight, 1)).toBeLessThan(
      5e-3
    );
    expect(
      getMaximumDeviation(actual.significantHeight, breaking.significantHeight, 1)
    ).toBeLessThan(5e-3);
    expect(getMaximumDeviation(actual.breakingFraction, breaking.breakingFraction, 1)).toBeLessThan(
      2e-2
    );
    expect(getMaximumDeviation(actual.meanDirection, breaking.direction, 1)).toBeLessThan(2e-3);
    // The surf zone exists: some wet cells are saturated and offshore cells are not breaking.
    expect(actual.breakingFraction.some(fraction => fraction === 1)).toBe(true);
    expect(actual.breakingFraction[56 * 96 + 4]).toBeLessThan(1e-3);
  } finally {
    fixture.destroy();
  }
});

it('GPUWaveRefraction focuses a spread sea behind a shoal and replays new settings', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeWaveGrid(128, 96, 40);
  const elevation = makeShoal(128, 96, 40, 30, 6);
  const validity = new Uint32Array(128 * 96).fill(1);
  // A no-data block the rays must stop at.
  for (let row = 10; row < 16; row++) {
    for (let column = 100; column < 110; column++) validity[row * 128 + column] = 0;
  }
  const settings: GPUWaveRefractionSettings = {
    period: 14,
    directionFromDegrees: 270,
    spreadingExponent: 30,
    directionBinCount: 5
  };
  const fixture = makeFixture(device, {grid, elevation, elevationValidity: validity, settings});
  try {
    const actual = await fixture.run();
    const expected = computeWaveRefractionOnCPU({
      grid,
      elevation,
      elevationValidity: validity,
      settings
    });
    expect(actual.validity).toEqual(Array.from(expected.validity));
    expect(actual.validity[12 * 128 + 104]).toBe(0);
    expect(getMaximumDeviation(actual.energyRatio, expected.energyRatio, 1)).toBeLessThan(1e-2);
    expect(getMaximumDeviation(actual.rayDensity, expected.rayDensity, 1)).toBeLessThan(1e-2);
    // Rays converge behind the shoal: somewhere on its axis, down-wave of the crest at column 42,
    // the density exceeds the incoming one, and up-wave of the shoal it is still the incoming one.
    let axisMaximum = 0;
    for (let column = 43; column < 128; column++) {
      axisMaximum = Math.max(axisMaximum, actual.rayDensity[48 * 128 + column]);
    }
    expect(axisMaximum).toBeGreaterThan(1.3);
    expect(Math.abs(actual.rayDensity[48 * 128 + 4] - 1)).toBeLessThan(0.05);

    // Replay with another period and direction through the same compiled graph.
    const replaySettings: GPUWaveRefractionSettings = {
      ...settings,
      period: 9,
      directionFromDegrees: 290
    };
    fixture.parameters.write(getGPUWaveRefractionParameterValues(replaySettings, grid));
    const replay = await fixture.run();
    const replayExpected = computeWaveRefractionOnCPU({
      grid,
      elevation,
      elevationValidity: validity,
      settings: replaySettings
    });
    expect(getMaximumDeviation(replay.energyRatio, replayExpected.energyRatio, 1)).toBeLessThan(
      1e-2
    );
    // Behind the shoal two sheets of the front cross. The first arrival there depends on which
    // rays reach a cell, so a float32 ray can pick the other sheet in a few cells: require
    // agreement in all but 1% of cells, and the same reached set.
    let reached = 0;
    let disagreeing = 0;
    for (let cell = 0; cell < replayExpected.arrivalTime.length; cell++) {
      const expectedTime = replayExpected.arrivalTime[cell];
      expect(Number.isNaN(replay.arrivalTime[cell])).toBe(Number.isNaN(expectedTime));
      if (Number.isNaN(expectedTime)) continue;
      reached++;
      const deviation = Math.abs(replay.arrivalTime[cell] - expectedTime);
      if (deviation > 5e-3 * Math.max(expectedTime, 1)) disagreeing++;
    }
    expect(reached).toBeGreaterThan(0.9 * 128 * 96);
    expect(disagreeing / reached).toBeLessThan(0.01);
  } finally {
    fixture.destroy();
  }
});

it('GPUWaveRefraction reports rays that exhaust the step capacity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeWaveGrid(64, 64, 25);
  const elevation = makePlanarBeach(64, 64, 25, 0.03);
  const fixture = makeFixture(device, {
    grid,
    elevation,
    settings: {period: 10, directionFromDegrees: 270},
    maximumSteps: 16
  });
  try {
    const actual = await fixture.run();
    expect(actual.iterationLimitReached).toBe(1);
    expect(actual.converged).toBe(0);
    // What the rays reached is published: sixteen half-cell steps cover eight columns.
    const row = 32 * 64;
    expect(actual.energyRatio[row + 3]).toBeGreaterThan(0.5);
    expect(actual.rayDensity[row + 3]).toBeCloseTo(1, 1);
    expect(actual.energyRatio[row + 12]).toBe(0);
    expect(actual.energyRatio[row + 40]).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('GPUWaveRefraction keeps deposits far smaller than one fixed-point unit used to be', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The smallest step this grid allows, eight rays per cell and sixteen coincident bins in 30 cm
  // of water: each deposit is a few millionths of the incoming density.
  const grid = makeWaveGrid(2048, 4, 25);
  const elevation = new Float32Array(2048 * 4).fill(-0.3);
  const settings: GPUWaveRefractionSettings = {
    period: 16,
    directionFromDegrees: 0,
    directionBinCount: 16,
    stepSize: 1 / 64
  };
  const fixture = makeFixture(device, {grid, elevation, settings, raysPerCell: 8});
  try {
    const actual = await fixture.run();
    expect(actual.converged).toBe(1);
    // A uniform bed neither focuses nor shoals: every cell holds the incoming energy.
    for (const cell of [5, 1000, 2047 + 2048, 2 * 2048 + 700, 3 * 2048 + 1500]) {
      expect(actual.energyRatio[cell], `cell ${cell}`).toBeCloseTo(1, 2);
      expect(actual.rayDensity[cell], `cell ${cell}`).toBeCloseTo(1, 2);
    }
  } finally {
    fixture.destroy();
  }
});

it('GPUWaveRefraction sums a cell that rays visit again and again without wrapping', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Shoals of 30 cm in 30 m of water turn rays back on themselves inside a 4 x 4 grid.
  const grid = makeWaveGrid(4, 4, 25);
  const elevation = new Float32Array(16).fill(-30);
  for (const cell of [0, 5, 6, 9, 10]) elevation[cell] = -0.3;
  const settings: GPUWaveRefractionSettings = {period: 12, directionFromDegrees: 270, stepSize: 1};
  const fixture = makeFixture(device, {
    grid,
    elevation,
    settings,
    raysPerCell: 1,
    maximumSteps: 64
  });
  try {
    const actual = await fixture.run();
    const expected = computeWaveRefractionOnCPU({
      grid,
      elevation,
      settings,
      raysPerCell: 1,
      maximumSteps: 64
    });
    // More than sixteen cells of path end up in one cell, which a 32-bit sum scaled for one
    // crossing of the front could not hold.
    expect(Math.max(...expected.rayDensity)).toBeGreaterThan(16);
    let total = 0;
    let expectedTotal = 0;
    for (let cell = 0; cell < 16; cell++) {
      expect(actual.rayDensity[cell], `cell ${cell}`).toBeGreaterThanOrEqual(0);
      expect(actual.energyRatio[cell], `cell ${cell}`).toBeGreaterThanOrEqual(0);
      total += actual.rayDensity[cell];
      expectedTotal += expected.rayDensity[cell];
    }
    // Rays this unstable part ways in float32, so the totals agree loosely.
    expect(Math.abs(total - expectedTotal) / expectedTotal).toBeLessThan(0.1);
  } finally {
    fixture.destroy();
  }
});

it('GPUWaveBreaking combines trains given by the caller and leaves dry cells without direction', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = makeWaveGrid(2, 2, 25);
  // Depths 20 m, 2 m, a dry cell and a cell whose second train holds no data.
  const elevation = new Float32Array([-20, -2, 0.5, -20]);
  const components = [
    {
      energyRatio: new Float32Array([1, 1, 1, 1]),
      direction: new Float32Array([1, 0, 1, 0, 1, 0, 1, 0])
    },
    {
      energyRatio: new Float32Array([4, 0.5, 2, Number.NaN]),
      direction: new Float32Array([0, 1, 0, 1, 0, 1, Number.NaN, Number.NaN])
    }
  ];
  const settings = {heights: [1.5, 1]};
  const graph = new GPUCommandGraph(device);
  const owned: Buffer[] = [];
  const input = (values: Float32Array) => {
    const buffer = createInputBuffer(device, values);
    owned.push(buffer);
    return buffer;
  };
  const result = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    owned.push(buffer);
    return buffer;
  };
  const parameters = new GPUParameterBuffer(device, {
    id: 'breaking-parameters',
    format: 'float32',
    length: GPU_WAVE_BREAKING_PARAMETER_LENGTH,
    values: getGPUWaveBreakingParameterValues(settings)
  });
  owned.push(parameters.buffer);
  const readbacks = {
    significantHeight: result(4),
    breakingFraction: result(4),
    unbrokenHeight: result(4),
    direction: result(8),
    validity: result(4)
  };
  const breaking = new GPUWaveBreaking({
    grid,
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: importGraphBuffer(graph, 'elevation', input(elevation), 'float32', 4)
      }
    },
    components: components.map((component, index) => ({
      energyRatio: importGraphBuffer(
        graph,
        `ratio-${index}`,
        input(component.energyRatio),
        'float32',
        4
      ),
      direction: importGraphBuffer(
        graph,
        `direction-${index}`,
        input(component.direction),
        'float32x2',
        4
      )
    })),
    parameters: parameters.importToGraph(graph),
    output: {
      significantHeight: importGraphBuffer(
        graph,
        'significant-height',
        readbacks.significantHeight,
        'float32',
        4
      ),
      breakingFraction: importGraphBuffer(
        graph,
        'breaking-fraction',
        readbacks.breakingFraction,
        'float32',
        4
      ),
      unbrokenHeight: importGraphBuffer(
        graph,
        'unbroken-height',
        readbacks.unbrokenHeight,
        'float32',
        4
      ),
      direction: importGraphBuffer(graph, 'direction', readbacks.direction, 'float32x2', 4),
      validity: importGraphBuffer(graph, 'validity', readbacks.validity, 'uint32', 4)
    }
  });
  // Two accumulations, the breaking rule and the direction.
  expect(breaking.estimatedCommandNodeCount).toBe(4);
  breaking.addToGraph(graph);
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled);
    const [significantHeight, unbrokenHeight, direction, validity] = await Promise.all([
      readFloat32(readbacks.significantHeight),
      readFloat32(readbacks.unbrokenHeight),
      readFloat32(readbacks.direction),
      readUint32(readbacks.validity)
    ]);
    const expected = computeWaveBreakingOnCPU({elevation, components, settings});
    expect(validity).toEqual([1, 1, 0, 1]);
    expect(validity).toEqual(Array.from(expected.validity));
    expect(getMaximumDeviation(unbrokenHeight, expected.unbrokenHeight, 1)).toBeLessThan(1e-6);
    expect(getMaximumDeviation(significantHeight, expected.significantHeight, 1)).toBeLessThan(
      1e-6
    );
    expect(getMaximumDeviation(direction, expected.direction, 1)).toBeLessThan(1e-6);
    // Two trains at right angles: energies 2.25 and 4 of 6.25.
    expect(direction[0]).toBeCloseTo(0.36, 5);
    expect(direction[1]).toBeCloseTo(0.64, 5);
    // The dry cell has energy in both trains and still no direction.
    expect(direction.slice(4, 6)).toEqual([0, 0]);
    // A train without data adds nothing, and its NaN direction does not spread.
    expect(direction.slice(6, 8)).toEqual([1, 0]);
  } finally {
    compiled.destroy();
    for (const buffer of owned) buffer.destroy();
  }
});
