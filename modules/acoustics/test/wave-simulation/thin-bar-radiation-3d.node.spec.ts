// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createBarModalModel} from '../../src/modal-analysis/bar-modes';
import {MATERIALS} from '../../src/modal-analysis/materials';
import {
  computeRadiationWeightsFromSurface,
  computeThinBodyRadiationWeights
} from '../../src/modal-analysis/radiation';
import {createCellMaterials3D} from '../../src/wave-simulation/mesh-voxelizer-3d';
import {
  createSurfaceVelocitySource,
  SurfaceVelocityInjector3D
} from '../../src/wave-simulation/surface-velocity-injection-3d';
import {WaveEquation3DSimulator} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {WAVE_ABSORBING_FACE_ADMITTANCES} from '../../src/wave-simulation/wave-equation-3d-grid';
import {WAVE_CELL_SOLID} from '../../src/wave-simulation/wave-equation-3d-types';

const WAVE_SPEED = 343;
const DENSITY = 1.2;
const LENGTH = 1.8;
const WIDTH = 0.1;
const AXIAL_SAMPLE_COUNT = 144;
const PULSE_WIDTH = 0.00045;
const PULSE_CENTRE = 5 * PULSE_WIDTH;

function measureFarField(
  evaluateShape: (fraction: number) => number,
  frequency: number,
  widthCells: number
): number {
  const cellSize = WIDTH / widthCells;
  const lengthCells = Math.round(LENGTH / cellSize);
  const padding = 3 * widthCells;
  const grid = {
    cellCountX: lengthCells + 2 * padding,
    cellCountY: 2 * padding,
    cellCountZ: 2 * padding + 1,
    cellSize,
    waveSpeed: WAVE_SPEED,
    timeStep: (0.55 * cellSize) / WAVE_SPEED,
    origin: [-padding * cellSize, (0.5 - padding) * cellSize, -padding * cellSize] as const
  };
  const minimum = [padding, padding - widthCells / 2, padding];
  const maximum = [padding + lengthCells - 1, padding + widthCells / 2 - 1, padding];
  const strides = [1, grid.cellCountX, grid.cellCountX * grid.cellCountY];
  const patchArea = cellSize ** 2;

  function getCell(coordinates: number[]): number {
    return coordinates.reduce(
      (cellIndex, coordinate, axis) => cellIndex + coordinate * strides[axis],
      0
    );
  }

  function createEnclosingSurface() {
    const patchOffset = Math.round((3 * widthCells) / 8);
    const surfaceMinimum = minimum.map(coordinate => coordinate - patchOffset);
    const surfaceMaximum = maximum.map(coordinate => coordinate + patchOffset);
    const patches: {
      inside: number;
      outside: number;
      position: number[];
      axis: number;
      sign: number;
    }[] = [];
    for (let axis = 0; axis < 3; axis++) {
      const firstTangent = (axis + 1) % 3;
      const secondTangent = (axis + 2) % 3;
      for (const sign of [-1, 1]) {
        for (
          let first = surfaceMinimum[firstTangent];
          first <= surfaceMaximum[firstTangent];
          first++
        ) {
          for (
            let second = surfaceMinimum[secondTangent];
            second <= surfaceMaximum[secondTangent];
            second++
          ) {
            const coordinates = [0, 0, 0];
            coordinates[axis] = sign < 0 ? surfaceMinimum[axis] : surfaceMaximum[axis];
            coordinates[firstTangent] = first;
            coordinates[secondTangent] = second;
            const inside = getCell(coordinates);
            const position = coordinates.map(
              (coordinate, dimension) =>
                grid.origin[dimension] +
                cellSize * (coordinate + (dimension === axis ? sign / 2 : 0))
            );
            patches.push({inside, outside: inside + sign * strides[axis], position, axis, sign});
          }
        }
      }
    }
    return patches;
  }

  const cellMaterials = createCellMaterials3D(grid);
  const sampleCount = 2 * lengthCells * widthCells;
  const positions = new Float32Array(3 * sampleCount);
  const areas = new Float32Array(sampleCount).fill(patchArea);
  const normals = new Float32Array(3 * sampleCount);
  const velocityShape = new Float64Array(sampleCount);
  for (let axialIndex = 0; axialIndex < lengthCells; axialIndex++) {
    const axialCell = minimum[0] + axialIndex;
    for (let widthIndex = 0; widthIndex < widthCells; widthIndex++) {
      const widthCell = minimum[1] + widthIndex;
      cellMaterials[getCell([axialCell, widthCell, minimum[2]])] = WAVE_CELL_SOLID;
      for (let faceIndex = 0; faceIndex < 2; faceIndex++) {
        const sign = 2 * faceIndex - 1;
        const sample = 2 * (axialIndex * widthCells + widthIndex) + faceIndex;
        positions[3 * sample] = grid.origin[0] + axialCell * cellSize;
        positions[3 * sample + 1] = grid.origin[1] + widthCell * cellSize;
        positions[3 * sample + 2] = (sign * cellSize) / 2;
        normals[3 * sample + 2] = sign;
        velocityShape[sample] = sign * evaluateShape((axialIndex + 0.5) / lengthCells);
      }
    }
  }
  const pulse = (time: number) => Math.exp(-0.5 * ((time - PULSE_CENTRE) / PULSE_WIDTH) ** 2);
  const source = createSurfaceVelocitySource(
    {sampleCount, positions, normals, areas},
    (time, target) => {
      const velocity = pulse(time);
      for (let sample = 0; sample < sampleCount; sample++)
        target[sample] = velocityShape[sample] * velocity;
    }
  );
  const simulator = new WaveEquation3DSimulator({
    grid,
    cellMaterials,
    faceAdmittances: WAVE_ABSORBING_FACE_ADMITTANCES,
    absorbingLayerCells: Math.round(1.25 * widthCells)
  });
  const injector = new SurfaceVelocityInjector3D({grid, cellMaterials, source, density: DENSITY});
  expect(injector.unmappedSampleCount).toBe(0);
  const patches = createEnclosingSurface();
  const insideReal = new Float64Array(patches.length);
  const insideImaginary = new Float64Array(patches.length);
  const outsideReal = new Float64Array(patches.length);
  const outsideImaginary = new Float64Array(patches.length);
  const angularFrequency = 2 * Math.PI * frequency;
  const wavenumber = angularFrequency / WAVE_SPEED;
  let velocityReal = 0;
  let velocityImaginary = 0;

  for (let step = 0; step < Math.ceil(0.011 / grid.timeStep); step++) {
    const time = (step + 1) * grid.timeStep;
    simulator.step(1);
    injector.injectStep(simulator, step);
    const cosine = Math.cos(angularFrequency * time);
    const sine = -Math.sin(angularFrequency * time);
    const velocity = pulse(time);
    velocityReal += velocity * cosine;
    velocityImaginary += velocity * sine;
    for (let patchIndex = 0; patchIndex < patches.length; patchIndex++) {
      const patch = patches[patchIndex];
      const inside = simulator.sampleCell(patch.inside);
      const outside = simulator.sampleCell(patch.outside);
      insideReal[patchIndex] += inside * cosine;
      insideImaginary[patchIndex] += inside * sine;
      outsideReal[patchIndex] += outside * cosine;
      outsideImaginary[patchIndex] += outside * sine;
    }
  }
  const directionCount = 128;
  let meanSquare = 0;
  for (let directionIndex = 0; directionIndex < directionCount; directionIndex++) {
    const directionZ = (2 * (directionIndex + 0.5)) / directionCount - 1;
    const angle = Math.PI * (3 - Math.sqrt(5)) * directionIndex;
    const transverse = Math.sqrt(1 - directionZ ** 2);
    const direction = [transverse * Math.cos(angle), transverse * Math.sin(angle), directionZ];
    let real = 0;
    let imaginary = 0;
    for (let patchIndex = 0; patchIndex < patches.length; patchIndex++) {
      const {position, axis, sign} = patches[patchIndex];
      const phase =
        wavenumber *
        position.reduce((sum, coordinate, index) => sum + coordinate * direction[index], 0);
      const normalFactor = wavenumber * sign * direction[axis];
      // Exterior Kirchhoff–Helmholtz integral, using only computed pressure and
      // its outward finite difference on a closed box in the fluid. The two terms
      // are p ∂nG and −G ∂np with outgoing G = exp(−ikr)/(4πr).
      const patchReal =
        (-normalFactor * (insideImaginary[patchIndex] + outsideImaginary[patchIndex])) / 2 -
        (outsideReal[patchIndex] - insideReal[patchIndex]) / cellSize;
      const patchImaginary =
        (normalFactor * (insideReal[patchIndex] + outsideReal[patchIndex])) / 2 -
        (outsideImaginary[patchIndex] - insideImaginary[patchIndex]) / cellSize;
      const cosine = Math.cos(phase);
      const sine = Math.sin(phase);
      real += patchReal * cosine - patchImaginary * sine;
      imaginary += patchReal * sine + patchImaginary * cosine;
    }
    meanSquare += real ** 2 + imaginary ** 2;
  }
  return (
    (patchArea * Math.sqrt(meanSquare / directionCount)) /
    (4 * Math.PI * Math.hypot(velocityReal, velocityImaginary))
  );
}

test('predicts the far-field power and bending-mode levels of a two-sided bar on a 3D pressure grid', () => {
  const startedAt = performance.now();
  const frequencies = Float64Array.from(
    [7, 12, 18],
    phase => (phase * WAVE_SPEED) / (2 * Math.PI * LENGTH)
  );
  const samplePositions = new Float64Array(3 * AXIAL_SAMPLE_COUNT);
  const vertexPositions = new Float32Array(samplePositions.length);
  for (let sample = 0; sample < AXIAL_SAMPLE_COUNT; sample++) {
    const position = (LENGTH * (sample + 0.5)) / AXIAL_SAMPLE_COUNT;
    vertexPositions[3 * sample] = position;
    samplePositions[3 * sample] = position;
  }
  const model = createBarModalModel({
    length: LENGTH,
    width: WIDTH,
    thickness: 0.001,
    material: MATERIALS.steel,
    vertexPositions,
    modeCount: frequencies.length
  });
  const surface = {
    frequencies,
    modeCount: model.modeCount,
    modeShapes: model.modeShapes,
    samplePositions,
    sampleAreas: new Float64Array(AXIAL_SAMPLE_COUNT).fill((WIDTH * LENGTH) / AXIAL_SAMPLE_COUNT),
    stripWidth: WIDTH
  };
  const options = {airDensity: DENSITY, speedOfSound: WAVE_SPEED};
  const oneSided = computeRadiationWeightsFromSurface(surface, options);
  const dipole = computeThinBodyRadiationWeights(surface, options);
  function measure(widthCells: number) {
    return frequencies.map((frequency, modeIndex) =>
      measureFarField(
        fraction => {
          const sample = Math.max(
            0,
            Math.min(AXIAL_SAMPLE_COUNT - 1, fraction * AXIAL_SAMPLE_COUNT - 0.5)
          );
          const left = Math.floor(sample);
          const right = Math.min(AXIAL_SAMPLE_COUNT - 1, left + 1);
          const first = model.modeShapes[left * model.modeCount + modeIndex];
          const second = model.modeShapes[right * model.modeCount + modeIndex];
          return first + (sample - left) * (second - first);
        },
        frequency,
        widthCells
      )
    );
  }
  const coarseWidthCells = 8;
  const fineWidthCells = 12;
  const coarse = measure(coarseWidthCells);
  const fine = measure(fineWidthCells);
  // The solid occupies one cell in z on both grids. At fixed width and length its
  // thickness (the leading geometric error) decreases linearly with h. Extrapolate
  // the two independent pressure solves to zero thickness and spacing.
  const measured = fine.map(
    (weight, index) =>
      weight + (coarseWidthCells * (weight - coarse[index])) / (fineWidthCells - coarseWidthCells)
  );
  const toDecibels = (first: number, second: number) => 20 * Math.log10(first / second);
  const oneSidedErrors = oneSided.map((weight, modeIndex) =>
    toDecibels(weight, measured[modeIndex])
  );
  const errors = dipole.map((weight, modeIndex) => toDecibels(weight, measured[modeIndex]));
  const ratioErrors = errors.map(error => error - errors[0]);
  console.log({
    coarse,
    fine,
    measured,
    oneSidedErrors,
    errors,
    ratioErrors,
    runtimeMilliseconds: performance.now() - startedAt
  });
  expect(oneSidedErrors.every(error => Math.abs(error) > 1.5)).toBe(true);
  // The 1.5 dB bound covers the residual thickness, finite width and absorbing-boundary
  // errors, but rejects a missing pressure jump or half its amplitude (−6 dB).
  // The grids use 10 and 15 sponge cells plus normal-incidence matched outer faces.
  expect(Math.max(...errors.map(Math.abs))).toBeLessThan(1.5);
  expect(Math.max(...ratioErrors.map(Math.abs))).toBeLessThan(1.5);
}, 60_000);
