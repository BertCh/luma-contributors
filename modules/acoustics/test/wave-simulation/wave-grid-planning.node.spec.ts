// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createRoomSliceWaveGrid,
  createWaveGridForRegion,
  estimateWaveSimulationCost
} from '@luma-contributors/acoustics/wave-simulation';
import {expect, test} from 'vitest';

test('sizes a 30 by 15 metre room slice for 2 kHz in air', () => {
  const room = {width: 30, depth: 15};
  const grid = createRoomSliceWaveGrid(room, 2_000);
  const cellCount = grid.cellCountX * grid.cellCountY;

  expect(grid.dimensions).toBe(2);
  expect(grid.waveSpeed).toBe(343);
  // A 2 kHz wavelength in air is 0.1715 m. Allow 1e-12 m for the spacing calculation.
  expect(Math.abs(grid.cellSize - 0.01715)).toBeLessThan(1e-12);
  expect([grid.cellCountX, grid.cellCountY]).toEqual([1_750, 875]);
  // The planning estimate of 1.6 million cells allows a 5% relative error.
  expect(Math.abs(cellCount / 1_600_000 - 1)).toBeLessThan(0.05);
  // The unsafeguarded CFL limit is 35.355339 µs. The default applies a 5% reduction.
  // Allow 0.001 µs for the rounded analytic reference and solver stability margin.
  expect(Math.abs(grid.timeStep * 1e6 - 33.587572)).toBeLessThan(0.001);
  const nearLimit = createRoomSliceWaveGrid(room, 2_000, {courantSafetyFactor: 1});
  // The CFL-limit estimate of 35 µs allows a 2% relative error.
  expect(Math.abs(nearLimit.timeStep / 35e-6 - 1)).toBeLessThan(0.02);

  expect(estimateWaveSimulationCost(grid, 1)).toEqual({
    cellCount: 1_531_250,
    stepCount: 29_773,
    cellUpdates: 45_589_906_250,
    // Five current floats, one prior float and one output float per 2D interior cell.
    bytesPerSubmissionStep: 42_875_000
  });
  console.log({
    cellCount,
    cellSizeMetres: grid.cellSize,
    timeStepMicroseconds: grid.timeStep * 1e6
  });
});

test('rounds up the extent and includes stiffness in the 1D time step', () => {
  const grid = createWaveGridForRegion({
    width: 1.01,
    waveSpeed: 8,
    maximumFrequency: 8,
    pointsPerWavelength: 8,
    courantSafetyFactor: 0.5,
    stiffness: 1
  });
  expect({
    dimensions: grid.dimensions,
    cellCountX: grid.cellCountX,
    cellCountY: grid.cellCountY
  }).toEqual({dimensions: 1, cellCountX: 9, cellCountY: 1});
  expect(grid.cellSize).toBe(0.125);
  // The largest 1D discrete Laplacian magnitude is 4 / h² = 256 / m².
  // The stable step multiplied by 0.5 is 1 / √(8² × 256 + 256²).
  // Allow 1e-9 s for the solver's margin below marginal stability.
  expect(Math.abs(grid.timeStep - 1 / Math.sqrt(81_920))).toBeLessThan(1e-9);
  expect(
    createRoomSliceWaveGrid({width: 1.01, depth: 0.25}, 8, {
      waveSpeed: 8,
      pointsPerWavelength: 8
    })
  ).toMatchObject({dimensions: 2, cellCountX: 9, cellCountY: 2, cellSize: 0.125, waveSpeed: 8});
});

test('estimates complete time steps and the 1D field traffic without a GPU', () => {
  const grid = {
    dimensions: 1,
    cellCountX: 8,
    cellCountY: 1,
    cellSize: 0.5,
    waveSpeed: 2,
    timeStep: 0.125
  } as const;
  expect(estimateWaveSimulationCost(grid, 0.3)).toEqual({
    cellCount: 8,
    stepCount: 3,
    cellUpdates: 24,
    // Three current floats, one prior float and one output float per 1D interior cell.
    bytesPerSubmissionStep: 160
  });
  expect(estimateWaveSimulationCost(grid, 0.25).stepCount).toBe(2);
  expect(estimateWaveSimulationCost(grid, 0)).toMatchObject({stepCount: 0, cellUpdates: 0});
});

test('rejects invalid physical inputs, grid extents and cost ranges', () => {
  const region = {width: 1, height: 2, waveSpeed: 343, maximumFrequency: 500};
  for (const [name, value] of [
    ['width', 0],
    ['height', NaN],
    ['waveSpeed', Infinity],
    ['maximumFrequency', -1],
    ['pointsPerWavelength', 0],
    ['courantSafetyFactor', 1.01],
    ['stiffness', -1]
  ] as const) {
    expect(() => createWaveGridForRegion({...region, [name]: value})).toThrow(
      new RegExp(name === 'courantSafetyFactor' ? 'safetyFactor|courantSafetyFactor' : name)
    );
  }
  expect(() => createWaveGridForRegion({...region, width: 1e3, height: 1e3})).toThrow(
    /cellCountX \* grid.cellCountY/
  );
  expect(() => createRoomSliceWaveGrid({width: 30, depth: 0}, 2_000)).toThrow(/height/);

  const grid = createWaveGridForRegion(region);
  expect(() => estimateWaveSimulationCost({...grid, cellCountY: 1.5}, 1)).toThrow(/cellCountY/);
  expect(() => estimateWaveSimulationCost({...grid, timeStep: NaN}, 1)).toThrow(/timeStep/);
  expect(() => estimateWaveSimulationCost(grid, -1)).toThrow(/simulatedSeconds/);
  expect(() => estimateWaveSimulationCost(grid, Infinity)).toThrow(/simulatedSeconds/);
  expect(() => estimateWaveSimulationCost(grid, Number.MAX_SAFE_INTEGER)).toThrow(/safe integer/);
});
