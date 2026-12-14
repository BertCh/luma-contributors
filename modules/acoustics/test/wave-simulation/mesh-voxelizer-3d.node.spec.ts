// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  applySolidToCellMaterials,
  assignSurfaceMaterial3D,
  createCellMaterials3D,
  createTriangleSurfaceSamples,
  type TriangleMesh3D,
  voxelizeTriangleMesh
} from '../../src/wave-simulation/mesh-voxelizer-3d';
import {
  WAVE_CELL_SOLID,
  type WaveSpatialGrid3D
} from '../../src/wave-simulation/wave-equation-3d-types';
import {createBoxMesh, createIcosphereMesh} from './mesh-3d-test-helpers';

const RADIUS = 0.3;
const SPHERE_CENTRE = [0.12, -0.08, 0.17] as const;
const BOX_GRID: WaveSpatialGrid3D = {
  cellCountX: 9,
  cellCountY: 10,
  cellCountZ: 11,
  cellSize: 0.125,
  origin: [0, 0, 0]
};

function createZRotation(angle: number, translation: readonly [number, number, number]): number[] {
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  return [cosine, sine, 0, 0, -sine, cosine, 0, 0, 0, 0, 1, 0, ...translation, 1];
}

function computeInscribedPolyhedronMeasures(mesh: TriangleMesh3D, radius: number) {
  const {positions, indices} = mesh;
  function getLength(first: number, second: number): number {
    return Math.hypot(
      positions[first] - positions[second],
      positions[first + 1] - positions[second + 1],
      positions[first + 2] - positions[second + 2]
    );
  }
  let area = 0;
  let volume = 0;
  for (let offset = 0; offset < indices.length; offset += 3) {
    const first = 3 * indices[offset];
    const second = 3 * indices[offset + 1];
    const third = 3 * indices[offset + 2];
    const sideFirst = getLength(first, second);
    const sideSecond = getLength(second, third);
    const sideThird = getLength(third, first);
    const semiperimeter = (sideFirst + sideSecond + sideThird) / 2;
    // Heron's formula and the circumradius give the base area and altitude of each pyramid.
    const faceArea = Math.sqrt(
      semiperimeter *
        (semiperimeter - sideFirst) *
        (semiperimeter - sideSecond) *
        (semiperimeter - sideThird)
    );
    const circumradius = (sideFirst * sideSecond * sideThird) / (4 * faceArea);
    area += faceArea;
    volume += (faceArea * Math.sqrt(radius ** 2 - circumradius ** 2)) / 3;
  }
  return {area, volume};
}

function getCellIndex(x: number, y: number, z: number, grid: WaveSpatialGrid3D): number {
  return x + grid.cellCountX * (y + grid.cellCountY * z);
}

test('voxelizes a rotated and translated icosphere with convergent volume and outward surface normals', () => {
  const model = createIcosphereMesh(RADIUS, 4);
  const mesh = {...model, transform: createZRotation(Math.PI / 7, SPHERE_CENTRE)};
  const continuumVolume = (4 / 3) * Math.PI * RADIUS ** 3;
  const polyhedral = computeInscribedPolyhedronMeasures(model, RADIUS);
  const grid: WaveSpatialGrid3D = {
    cellCountX: 49,
    cellCountY: 37,
    cellCountZ: 43,
    cellSize: 0.02,
    origin: [-0.39, -0.43, -0.24]
  };
  const coarse = voxelizeTriangleMesh(mesh, grid);
  const fine = voxelizeTriangleMesh(mesh, {
    ...grid,
    cellCountX: 2 * grid.cellCountX - 1,
    cellCountY: 2 * grid.cellCountY - 1,
    cellCountZ: 2 * grid.cellCountZ - 1,
    cellSize: 0.01
  });
  const coarseError = Math.abs(coarse.solidVolume / continuumVolume - 1);
  const fineError = Math.abs(fine.solidVolume / continuumVolume - 1);
  expect(coarseError).toBeLessThan(0.03);
  expect(fineError).toBeLessThan(coarseError);
  expect(Math.abs(coarse.meshVolume / polyhedral.volume - 1)).toBeLessThan(0.01);

  const {cellIndices, normals, exposedFaceCounts, exposedArea} = coarse.surface;
  const planeSize = grid.cellCountX * grid.cellCountY;
  let totalDot = 0;
  let faceCount = 0;
  let previousCell = -1;
  for (let slot = 0; slot < cellIndices.length; slot++) {
    const cellIndex = cellIndices[slot];
    const x = cellIndex % grid.cellCountX;
    const y = Math.floor(cellIndex / grid.cellCountX) % grid.cellCountY;
    const z = Math.floor(cellIndex / planeSize);
    const neighbourCount =
      coarse.solid[cellIndex - 1] +
      coarse.solid[cellIndex + 1] +
      coarse.solid[cellIndex - grid.cellCountX] +
      coarse.solid[cellIndex + grid.cellCountX] +
      coarse.solid[cellIndex - planeSize] +
      coarse.solid[cellIndex + planeSize];
    expect(cellIndex).toBeGreaterThan(previousCell);
    expect(coarse.solid[cellIndex]).toBe(0);
    expect(neighbourCount).toBeGreaterThan(0);
    expect(exposedFaceCounts[slot]).toBe(neighbourCount);
    previousCell = cellIndex;
    faceCount += neighbourCount;
    const directionX = grid.origin[0] + x * grid.cellSize - SPHERE_CENTRE[0];
    const directionY = grid.origin[1] + y * grid.cellSize - SPHERE_CENTRE[1];
    const directionZ = grid.origin[2] + z * grid.cellSize - SPHERE_CENTRE[2];
    totalDot +=
      (directionX * normals[3 * slot] +
        directionY * normals[3 * slot + 1] +
        directionZ * normals[3 * slot + 2]) /
      Math.hypot(directionX, directionY, directionZ);
  }
  expect(totalDot / cellIndices.length).toBeGreaterThan(0.9);
  expect(exposedArea).toBe(faceCount * grid.cellSize ** 2);
});

test('voxelizes an aligned box exactly and assigns its air-side face material', () => {
  const mesh = createBoxMesh([0.1875, 0.1875, 0.1875], [0.6875, 0.6875, 0.6875]);
  const {grid, solid, solidCellCount, solidVolume, meshVolume, surface} = voxelizeTriangleMesh(
    mesh,
    BOX_GRID
  );
  expect(grid).toEqual(BOX_GRID);
  expect(grid).not.toBe(BOX_GRID);
  expect(grid.origin).not.toBe(BOX_GRID.origin);
  expect(solidCellCount).toBe(4 ** 3);
  expect(solidVolume).toBe(0.5 ** 3);
  expect(meshVolume).toBe(0.5 ** 3);
  expect(surface.cellIndices).toHaveLength(6 * 4 ** 2);
  expect(surface.exposedArea).toBe(6 * 0.5 ** 2);
  expect(surface.exposedFaceCounts.every(count => count === 1)).toBe(true);
  const faces = [
    {cell: [1, 3, 3], normal: [-1, 0, 0]},
    {cell: [6, 3, 3], normal: [1, 0, 0]},
    {cell: [3, 1, 3], normal: [0, -1, 0]},
    {cell: [3, 6, 3], normal: [0, 1, 0]},
    {cell: [3, 3, 1], normal: [0, 0, -1]},
    {cell: [3, 3, 6], normal: [0, 0, 1]}
  ];
  for (const {cell, normal} of faces) {
    const slot = surface.cellIndices.indexOf(getCellIndex(cell[0], cell[1], cell[2], grid));
    expect(Array.from(surface.normals.subarray(3 * slot, 3 * slot + 3))).toEqual(normal);
  }
  const cellMaterials = createCellMaterials3D(grid);
  assignSurfaceMaterial3D(cellMaterials, surface, 7);
  applySolidToCellMaterials(cellMaterials, solid);
  expect(cellMaterials[getCellIndex(0, 0, 0, grid)]).toBe(1);
  expect(cellMaterials[getCellIndex(3, 3, 3, grid)]).toBe(WAVE_CELL_SOLID);
  expect(cellMaterials[getCellIndex(6, 3, 3, grid)]).toBe(7);
});

test('preserves volume for a box transformed by a 30 degree rotation', () => {
  const box = createBoxMesh([-0.25, -0.1875, -0.125], [0.25, 0.1875, 0.125]);
  const grid = {
    cellCountX: 47,
    cellCountY: 50,
    cellCountZ: 35,
    cellSize: 0.015625,
    origin: [-0.34375, -0.375, -0.265625] as const
  };
  const mesh = {...box, transform: createZRotation(Math.PI / 6, [0, 0.01, 0.003])};
  const expected = 0.5 * 0.375 * 0.25;
  const solid = voxelizeTriangleMesh(mesh, grid);
  expect(solid.meshVolume).toBeCloseTo(expected, 14);
  expect(Math.abs(solid.solidVolume / expected - 1)).toBeLessThan(0.03);
});

test('rays through shared edges and vertices fill exactly one half-open box with no stray columns', () => {
  const mesh = createBoxMesh([0.25, 0.25, 0.1875], [0.75, 0.75, 0.6875]);
  const target = new Uint8Array(BOX_GRID.cellCountX * BOX_GRID.cellCountY * BOX_GRID.cellCountZ);
  target[0] = 1;
  const solid = voxelizeTriangleMesh(mesh, BOX_GRID, {target});
  expect(solid.solid).toBe(target);
  expect(solid.solidCellCount).toBe(4 ** 3 + 1);
  expect(solid.meshVolume).toBe(0.5 ** 3);
  expect(solid.surface.cellIndices.slice(0, 2)).toEqual(new Uint32Array([1, BOX_GRID.cellCountX]));
  for (let z = 0; z < BOX_GRID.cellCountZ; z++) {
    for (let y = 0; y < BOX_GRID.cellCountY; y++) {
      for (let x = 0; x < BOX_GRID.cellCountX; x++) {
        const cellIndex = getCellIndex(x, y, z, BOX_GRID);
        const inBox = x > 2 && x <= 6 && y > 2 && y <= 6 && z >= 2 && z <= 5;
        expect(target[cellIndex]).toBe(Number(inBox || cellIndex === 0));
      }
    }
  }
});

test('sorts all crossings in a column and leaves the gap between separate shells empty', () => {
  const upper = createBoxMesh([0.1875, 0.1875, 0.8125], [0.4375, 0.4375, 1.0625]);
  const lower = createBoxMesh([0.1875, 0.1875, 0.1875], [0.4375, 0.4375, 0.4375]);
  const mesh = {
    positions: [...upper.positions, ...lower.positions],
    indices: [
      ...upper.indices,
      ...Array.from(lower.indices, vertexIndex => vertexIndex + upper.positions.length / 3)
    ]
  };
  const result = voxelizeTriangleMesh(mesh, BOX_GRID);
  expect(result.solidCellCount).toBe(2 * 2 ** 3);
  const column = Array.from(
    {length: BOX_GRID.cellCountZ},
    (_, z) => result.solid[getCellIndex(2, 2, z, BOX_GRID)]
  );
  expect(column).toEqual([0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0]);
});

test('samples the polyhedral area and outward normal of every icosphere face', () => {
  const model = createIcosphereMesh(RADIUS, 3);
  const mesh = {...model, transform: createZRotation(Math.PI / 7, SPHERE_CENTRE)};
  const samples = createTriangleSurfaceSamples(mesh);
  expect(samples.sampleCount).toBe(model.indices.length / 3);
  const area = samples.areas.reduce((total, value) => total + value, 0);
  expect(area).toBeCloseTo(computeInscribedPolyhedronMeasures(model, RADIUS).area, 7);
  for (let slot = 0; slot < samples.sampleCount; slot++) {
    const offset = 3 * slot;
    const dot =
      (samples.positions[offset] - SPHERE_CENTRE[0]) * samples.normals[offset] +
      (samples.positions[offset + 1] - SPHERE_CENTRE[1]) * samples.normals[offset + 1] +
      (samples.positions[offset + 2] - SPHERE_CENTRE[2]) * samples.normals[offset + 2];
    expect(dot).toBeGreaterThan(0);
    expect(
      Math.hypot(samples.normals[offset], samples.normals[offset + 1], samples.normals[offset + 2])
    ).toBeCloseTo(1, 6);
  }
});

test('counts opposing solid faces when their air-cell normal cancels', () => {
  const grid = {...BOX_GRID, cellCountX: 3, cellCountY: 1, cellCountZ: 1};
  const target = new Uint8Array([1, 0, 1]);
  const {surface} = voxelizeTriangleMesh({positions: [], indices: []}, grid, {target});
  expect(surface.cellIndices).toEqual(new Uint32Array([1]));
  expect(surface.exposedFaceCounts).toEqual(new Uint8Array([2]));
  expect(surface.normals).toEqual(new Float32Array([0, 0, 0]));
  expect(surface.exposedArea).toBe(2 * grid.cellSize ** 2);
});

test('transforms sample centroids, areas and normals under affine shear and reflection', () => {
  const samples = createTriangleSurfaceSamples({
    positions: [0, 0, 0, 1, 0, 0, 0, 1, 0],
    indices: [0, 1, 2],
    transform: [-2, 0, 2, 0, 0, 3, 0, 0, 0, 0, 1, 0, 1, 2, 3, 1]
  });
  expect(samples.positions).toEqual(new Float32Array([1 / 3, 3, 11 / 3]));
  expect(samples.normals[0]).toBeCloseTo(Math.SQRT1_2, 7);
  expect(Math.abs(samples.normals[1])).toBe(0);
  expect(samples.normals[2]).toBeCloseTo(Math.SQRT1_2, 7);
  expect(samples.areas).toEqual(new Float32Array([3 * Math.SQRT2]));
});
