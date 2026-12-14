// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  applySolidToCellMaterials,
  createCellMaterials3D,
  createTriangleSurfaceSamples,
  voxelizeTriangleMesh
} from '../../src/wave-simulation/mesh-voxelizer-3d';
import {
  createSurfaceVelocitySource,
  SurfaceVelocityInjector3D
} from '../../src/wave-simulation/surface-velocity-injection-3d';
import {
  WAVE_CELL_SOLID,
  type WaveField3DSourceTarget,
  type WaveGrid3DDescriptor
} from '../../src/wave-simulation/wave-equation-3d-types';
import {createBoxMesh, createIcosphereMesh} from './mesh-3d-test-helpers';

const BOX_GRID: WaveGrid3DDescriptor = {
  cellCountX: 9,
  cellCountY: 9,
  cellCountZ: 9,
  cellSize: 0.125,
  origin: [0, 0, 0],
  waveSpeed: 256,
  timeStep: 1 / 4096
};

function createTimeTestInjector(computeVelocities: (time: number, target: Float32Array) => void) {
  return new SurfaceVelocityInjector3D({
    grid: BOX_GRID,
    density: 1.25,
    source: createSurfaceVelocitySource(
      {
        positions: new Float32Array([0.5, 0, 0, 0, 0, 0, 0.5, 0, 0]),
        normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]),
        areas: new Float32Array([0.03125, 0.015625, 0.125]),
        sampleCount: 3
      },
      computeVelocities
    )
  });
}

class AccumulatingSourceTarget implements WaveField3DSourceTarget {
  readonly values = new Float64Array(
    BOX_GRID.cellCountX * BOX_GRID.cellCountY * BOX_GRID.cellCountZ
  );

  addCellSources(
    indices: Uint32Array,
    sources: Float32Array | Float64Array,
    count = indices.length
  ): void {
    for (let slot = 0; slot < count; slot++) {
      this.values[indices[slot]] += sources[slot];
    }
  }
}

test('conserves the signed flux of every mapped sphere patch and reproduces pulsating-sphere volume velocity', () => {
  const radius = 0.3;
  const grid: WaveGrid3DDescriptor = {
    ...BOX_GRID,
    cellSize: 0.02,
    cellCountX: 37,
    cellCountY: 37,
    cellCountZ: 37,
    origin: [-0.36, -0.36, -0.36],
    timeStep: 0.00004
  };
  const mesh = createIcosphereMesh(radius, 3);
  const solid = voxelizeTriangleMesh(mesh, grid);
  const cellMaterials = createCellMaterials3D(grid);
  applySolidToCellMaterials(cellMaterials, solid.solid);
  const samples = createTriangleSurfaceSamples(mesh);
  const drive = 0.125;
  const source = createSurfaceVelocitySource(samples, (time, target) => {
    for (let sampleIndex = 0; sampleIndex < target.length; sampleIndex++) {
      target[sampleIndex] = time === 0 ? drive : samples.positions[3 * sampleIndex] - drive;
    }
  });
  const injector = new SurfaceVelocityInjector3D({grid, source, cellMaterials});
  expect(injector.unmappedSampleCount).toBe(0);
  expect(injector.unmappedArea).toBe(0);
  expect(injector.mappedArea).toBe(samples.areas.reduce((total, area) => total + area, 0));
  expect(injector.cellIndices.length).toBeLessThan(samples.sampleCount);
  expect(injector.cellIndices.every(cell => cellMaterials[cell] !== WAVE_CELL_SOLID)).toBe(true);

  const cellFluxes = new Float64Array(injector.cellIndices.length);
  injector.computeVolumeVelocities(1, cellFluxes);
  const sampleVelocities = new Float32Array(samples.sampleCount);
  source.computeNormalVelocities(1, sampleVelocities);
  const expected = new Float64Array(cellFluxes.length);
  let expectedTotal = 0;
  for (let sampleIndex = 0; sampleIndex < samples.sampleCount; sampleIndex++) {
    const flux = sampleVelocities[sampleIndex] * samples.areas[sampleIndex];
    expected[injector.sampleCellSlots[sampleIndex]] += flux;
    expectedTotal += flux;
  }
  expect(cellFluxes).toEqual(expected);
  expect(cellFluxes.reduce((total, flux) => total + flux, 0)).toBeCloseTo(expectedTotal, 14);

  injector.computeVolumeVelocities(0, cellFluxes);
  const pulsatingFlux = cellFluxes.reduce((total, flux) => total + flux, 0);
  const sphereFlux = 4 * Math.PI * radius ** 2 * drive;
  expect(Math.abs(pulsatingFlux / sphereFlux - 1)).toBeLessThan(0.006);
  expect(pulsatingFlux).toBeCloseTo(injector.mappedArea * drive, 14);
});

test('maps box face samples to adjacent air, snaps out of a solid cell, and accounts for dropped area', () => {
  const grid = BOX_GRID;
  const mesh = createBoxMesh([0.1875, 0.1875, 0.1875], [0.6875, 0.6875, 0.6875]);
  const solid = voxelizeTriangleMesh(mesh, grid);
  const cellMaterials = createCellMaterials3D(grid);
  applySolidToCellMaterials(cellMaterials, solid.solid);
  const positions = new Float32Array([
    0.6875,
    0.375,
    0.375, // Candidate at x = 0.75 lies in the adjacent air cell.
    0.5625,
    0.375,
    0.375, // Candidate at x = 0.625 is solid, snap to x = 0.75.
    0.375,
    0.1875,
    0.375,
    2,
    0.375,
    0.375
  ]);
  const normals = new Float32Array([1, 0, 0, 1, 0, 0, 0, -1, 0, 1, 0, 0]);
  const source = createSurfaceVelocitySource(
    {
      positions,
      normals,
      areas: new Float32Array([0.125, 0.25, 0.5, 1]),
      sampleCount: 4
    },
    (_time, target) => target.fill(1)
  );
  const maximumSnapDistance = grid.cellSize;
  const injector = new SurfaceVelocityInjector3D({
    grid,
    source,
    cellMaterials,
    maximumSnapDistance
  });
  expect(injector.cellIndices).toEqual(new Uint32Array([255, 276]));
  expect(injector.sampleCellSlots).toEqual(new Uint32Array([1, 1, 0, 0xffffffff]));
  expect(injector.unmappedSampleCount).toBe(1);
  expect(injector.unmappedArea).toBe(1);
  expect(injector.mappedArea).toBe(0.875);
  for (let sampleIndex = 0; sampleIndex < 3; sampleIndex++) {
    const cellIndex = injector.cellIndices[injector.sampleCellSlots[sampleIndex]];
    expect(cellMaterials[cellIndex]).not.toBe(WAVE_CELL_SOLID);
    expect(solid.surface.cellIndices.includes(cellIndex)).toBe(true);
    const x = cellIndex % grid.cellCountX;
    const y = Math.floor(cellIndex / grid.cellCountX) % grid.cellCountY;
    const z = Math.floor(cellIndex / (grid.cellCountX * grid.cellCountY));
    const offset = 3 * sampleIndex;
    const distance = Math.hypot(
      x * grid.cellSize - (positions[offset] + (grid.cellSize * normals[offset]) / 2),
      y * grid.cellSize - (positions[offset + 1] + (grid.cellSize * normals[offset + 1]) / 2),
      z * grid.cellSize - (positions[offset + 2] + (grid.cellSize * normals[offset + 2]) / 2)
    );
    expect(distance).toBeLessThanOrEqual(maximumSnapDistance);
  }
  const shortSnap = new SurfaceVelocityInjector3D({
    grid,
    source,
    cellMaterials,
    maximumSnapDistance: grid.cellSize / 2
  });
  expect(shortSnap.sampleCellSlots[1]).toBe(0xffffffff);
  expect(shortSnap.unmappedArea).toBe(1.25);
});

test('snaps an out-of-grid candidate to its nearest in-range air centre', () => {
  const source = createSurfaceVelocitySource(
    {
      positions: new Float32Array([-0.0625, 0, 0]),
      normals: new Float32Array([-1, 0, 0]),
      areas: new Float32Array([0.125]),
      sampleCount: 1
    },
    (_time, target) => target.fill(1)
  );
  const injector = new SurfaceVelocityInjector3D({grid: BOX_GRID, source});
  expect(injector.cellIndices).toEqual(new Uint32Array([0]));
});

test('snaps to the nearest diagonal air cell with ties resolved in cell order', () => {
  const cellMaterials = createCellMaterials3D(BOX_GRID, WAVE_CELL_SOLID);
  // The candidate is at (3, 3, 3). Two closest air centres are sqrt(2) cells away.
  const first = 2 + 9 * (2 + 9 * 3);
  const second = 4 + 9 * (4 + 9 * 3);
  cellMaterials[first] = 1;
  cellMaterials[second] = 1;
  cellMaterials[3 + 9 * (3 + 9 * 1)] = 1;
  const source = createSurfaceVelocitySource(
    {
      positions: new Float32Array([0.375, 0.375, 0.3125]),
      normals: new Float32Array([0, 0, 1]),
      areas: new Float32Array([0.125]),
      sampleCount: 1
    },
    (_time, target) => target.fill(1)
  );
  const injector = new SurfaceVelocityInjector3D({grid: BOX_GRID, source, cellMaterials});
  expect(injector.cellIndices).toEqual(new Uint32Array([first]));
});

test('injects the exact linear-ramp source, including the negative half-step at step zero', () => {
  const sampledTimes: number[] = [];
  const acceleration = 8;
  const injector = createTimeTestInjector((time, target) => {
    sampledTimes.push(time);
    target.fill(acceleration * time);
  });
  const sources = new Float64Array(injector.cellIndices.length);
  const {timeStep, waveSpeed, cellSize} = BOX_GRID;
  const pressurePerArea =
    (1.25 * waveSpeed ** 2 * timeStep * acceleration * timeStep) / cellSize ** 3;
  const expected = new Float64Array([pressurePerArea * 0.015625, pressurePerArea * 0.15625]);
  const field = new AccumulatingSourceTarget();
  for (let stepIndex = 0; stepIndex < 6; stepIndex++) {
    injector.computeStepSources(stepIndex, sources);
    expect(sources).toEqual(expected);
    injector.injectStep(field, stepIndex);
  }
  expect(sampledTimes).toEqual([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5].map(step => step * timeStep));
  expect(field.values[injector.cellIndices[0]]).toBe(6 * expected[0]);
  expect(field.values[injector.cellIndices[1]]).toBe(6 * expected[1]);

  injector.reset();
  injector.computeStepSources(4, sources);
  expect(sources).toEqual(expected);
  expect(sampledTimes.slice(-2)).toEqual([3.5 * timeStep, 4.5 * timeStep]);
});

test('packs nonlinear sources in step-major order matching independently injected sources', () => {
  function computeVelocities(time: number, target: Float32Array): void {
    target[0] = Math.sin(200 * time);
    target[1] = Math.cos(800 * time);
    target[2] = -Math.sin(300 * time);
  }
  const injector = createTimeTestInjector(computeVelocities);
  const packer = createTimeTestInjector(computeVelocities);
  const firstStepIndex = 5;
  const stepCount = 32;
  const slotCount = injector.cellIndices.length;
  const packed = new Float32Array(stepCount * slotCount + 1).fill(17);
  packer.fillSourceValues(firstStepIndex, stepCount, packed);
  const field = new AccumulatingSourceTarget();
  const expected = new Float32Array(stepCount * slotCount + 1).fill(17);
  for (let offset = 0; offset < stepCount; offset++) {
    field.values.fill(0);
    injector.injectStep(field, firstStepIndex + offset);
    for (let slot = 0; slot < slotCount; slot++) {
      expected[offset * slotCount + slot] = field.values[injector.cellIndices[slot]];
    }
  }
  expect(packed).toEqual(expected);
  const repeated = new Float32Array(2 * slotCount);
  packer.fillSourceValues(firstStepIndex + 3, 2, repeated);
  expect(repeated).toEqual(expected.slice(3 * slotCount, 5 * slotCount));
});

test('reconstructs both half-steps when a failed velocity callback is retried', () => {
  let fail = false;
  const injector = createTimeTestInjector((time, target) => {
    target.fill(8 * time);
    if (fail && time === 1.5 * BOX_GRID.timeStep) throw new Error('velocity unavailable');
  });
  const sources = new Float64Array(injector.cellIndices.length);
  injector.computeStepSources(0, sources);
  const expected = sources.slice();
  fail = true;
  expect(() => injector.computeStepSources(1, sources)).toThrow('velocity unavailable');
  fail = false;
  injector.computeStepSources(1, sources);
  expect(sources).toEqual(expected);
});
