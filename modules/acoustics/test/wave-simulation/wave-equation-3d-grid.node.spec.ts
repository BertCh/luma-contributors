// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {ROOM_PRESETS} from '../../src/room-acoustics/room-presets';
import {
  createHallWaveGrid3D,
  createNearFieldWaveGrid3D,
  estimateWaveSimulationCost3D,
  getAdmittanceFromAbsorption,
  getDiscreteRoomModeFrequency3D,
  getMaximumWaveTimeStep3D,
  getNormalIncidenceReflection,
  getRoomModeFrequency3D,
  getStableTimeStep3D,
  validateWaveGrid3D,
  WAVE_ABSORBING_FACE_ADMITTANCES
} from '../../src/wave-simulation/wave-equation-3d-grid';

test('fits the concert hall to the cell budget with the first wall at world zero', () => {
  const room = ROOM_PRESETS.concertHall.room;
  const {grid, cellCount, modelledDimensions, maximumValidFrequency} = createHallWaveGrid3D(room);
  expect(cellCount).toBe(grid.cellCountX * grid.cellCountY * grid.cellCountZ);
  expect(cellCount).toBeLessThanOrEqual(1_000_000);
  expect(cellCount).toBeGreaterThan(950_000);
  expect(grid.origin).toEqual(Array(3).fill(grid.cellSize / 2));
  for (const [axis, length] of [room.width, room.depth, room.height].entries()) {
    expect(Math.abs(modelledDimensions[axis] - length)).toBeLessThanOrEqual(grid.cellSize / 2);
  }
  expect(maximumValidFrequency).toBeGreaterThan(150);
  expect(maximumValidFrequency).toBeLessThan(250);
  expect(maximumValidFrequency).toBe(343 / (8 * grid.cellSize));
  expect(() => createHallWaveGrid3D(room, {maximumCellCount: 7})).toThrow(/maximumCellCount/);
});

test('adds the near-field sponge outside the requested, centred box', () => {
  const centre = [2, -1, 3] as const;
  const {grid, absorbingLayerCells, faceAdmittances, cellCount, maximumValidFrequency} =
    createNearFieldWaveGrid3D({centre});
  expect(grid.cellSize).toBe(0.015);
  expect(absorbingLayerCells).toBe(8);
  expect(faceAdmittances).toEqual(WAVE_ABSORBING_FACE_ADMITTANCES);
  expect(faceAdmittances).toEqual([1, 1, 1, 1, 1, 1]);
  expect([grid.cellCountX, grid.cellCountY, grid.cellCountZ]).toEqual([150, 150, 150]);
  expect(cellCount).toBe(150 ** 3);
  for (const [axis, coordinate] of centre.entries()) {
    expect(grid.origin[axis] + ((150 - 1) * grid.cellSize) / 2).toBeCloseTo(coordinate, 12);
  }
  expect(maximumValidFrequency).toBeCloseTo(343 / (8 * 0.015), 10);
  expect(
    createNearFieldWaveGrid3D({centre, size: [1, 2, 3], cellSize: 0.5, absorbingLayerCells: 0})
      .cellCount
  ).toBe(2 * 4 * 6);
});

test('computes signed normal-incidence reflection from normalized admittance', () => {
  for (const absorption of [0, 0.2, 0.5, 0.9, 1]) {
    const admittance = getAdmittanceFromAbsorption(absorption);
    expect(getNormalIncidenceReflection(admittance)).toBeCloseTo(Math.sqrt(1 - absorption), 14);
  }
  expect(getAdmittanceFromAbsorption(1)).toBe(1);
  expect(getNormalIncidenceReflection(2)).toBeCloseTo(-1 / 3, 14);
  expect(() => getNormalIncidenceReflection(-1)).toThrow(/admittance/);
  expect(() => getAdmittanceFromAbsorption(1.01)).toThrow(/absorption/);
});

test('uses cell-face room lengths, with the seven-point dispersion relation', () => {
  const grid = {
    cellCountX: 10,
    cellCountY: 8,
    cellCountZ: 6,
    origin: [3, 4, 5] as const,
    cellSize: 1,
    waveSpeed: 2,
    timeStep: 0.25
  };
  expect(getRoomModeFrequency3D([10, 8, 6], [1, 1, 0], 2)).toBeCloseTo(
    Math.sqrt(1 / 100 + 1 / 64),
    14
  );
  const expected =
    Math.asin(0.5 * Math.hypot(Math.sin(Math.PI / 20), Math.sin(Math.PI / 16))) /
    (Math.PI * grid.timeStep);
  expect(getDiscreteRoomModeFrequency3D(grid, [1, 1, 0])).toBeCloseTo(expected, 14);
  expect(getDiscreteRoomModeFrequency3D(grid, [0, 0, 0])).toBe(0);
  expect(() => getDiscreteRoomModeFrequency3D(grid, [10, 0, 0])).toThrow(/modeNumbers/);
  expect(getMaximumWaveTimeStep3D(1, 2)).toBeCloseTo((1 - 1e-9) / (2 * Math.sqrt(3)), 14);
  const timeStep = getStableTimeStep3D(1, 2);
  expect(timeStep).toBe(getMaximumWaveTimeStep3D(1, 2) * 0.95);
  expect(() => validateWaveGrid3D('test', {...grid, timeStep: 0.3})).toThrow(/test.*timeStep/);
  expect(() => validateWaveGrid3D('test', {...grid, cellCountX: 2 ** 22})).toThrow(/cellCount/);
  expect(() => validateWaveGrid3D('test', {...grid, origin: [0, NaN, 0]})).toThrow(/origin/);
  expect(estimateWaveSimulationCost3D(grid, 1.125)).toEqual({
    cellCount: 480,
    stepCount: 5,
    cellUpdates: 2400,
    bytesPerSubmissionStep: 480 * 44,
    fieldMemoryBytes: 480 * 8,
    maximumValidFrequency: 0.25
  });
});
