// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {Vector3Tuple} from '../../src/modal-analysis/modal-model';
import {
  computeWaveEquation3DOnCPU,
  WaveEquation3DSimulator
} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {
  getAdmittanceFromAbsorption,
  getDiscreteRoomModeFrequency3D,
  getRoomModeFrequency3D,
  getWaveEquation3DParameterValues,
  WAVE_ABSORBING_FACE_ADMITTANCES
} from '../../src/wave-simulation/wave-equation-3d-grid';
import {
  WAVE_COURANT_LIMIT_3D,
  type WaveGrid3DDescriptor
} from '../../src/wave-simulation/wave-equation-3d-types';

function createGrid(cellCountX: number, cellCountY: number, cellCountZ: number, courant = 0.5) {
  const cellSize = 0.05;
  const waveSpeed = 343;
  return {
    cellCountX,
    cellCountY,
    cellCountZ,
    cellSize,
    waveSpeed,
    timeStep: (courant * cellSize) / waveSpeed,
    origin: [cellSize / 2, cellSize / 2, cellSize / 2] as const
  };
}

function computeSpectrumPower(samples: Float64Array, cyclesPerSample: number): number {
  let real = 0;
  let imaginary = 0;
  const angle = 2 * Math.PI * cyclesPerSample;
  for (let sampleIndex = 0; sampleIndex < samples.length; sampleIndex++) {
    real += samples[sampleIndex] * Math.cos(sampleIndex * angle);
    imaginary += samples[sampleIndex] * Math.sin(sampleIndex * angle);
  }
  return real ** 2 + imaginary ** 2;
}

function findSpectralPeak(samples: Float64Array, timeStep: number, predicted: number): number {
  const binWidth = 1 / (samples.length * timeStep);
  const spacing = binWidth / 16;
  const centreBin = Math.round(predicted / binWidth) * 16;
  let bestFrequency = 0;
  let bestPower = 0;
  for (let offset = -32; offset <= 32; offset++) {
    const frequency = (centreBin + offset) * spacing;
    const power = computeSpectrumPower(samples, frequency * timeStep);
    if (power > bestPower) {
      bestFrequency = frequency;
      bestPower = power;
    }
  }
  expect(Math.abs(bestFrequency - predicted)).toBeLessThan(2 * binWidth);
  const lowerPower = computeSpectrumPower(samples, (bestFrequency - spacing) * timeStep);
  const upperPower = computeSpectrumPower(samples, (bestFrequency + spacing) * timeStep);
  expect(bestPower).toBeGreaterThan(Math.max(lowerPower, upperPower));
  const refinement = (lowerPower - upperPower) / (2 * (lowerPower - 2 * bestPower + upperPower));
  return bestFrequency + spacing * refinement;
}

test('resolves the six lowest rigid-room modes with walls on cell faces', () => {
  const grid = createGrid(20, 16, 12);
  const {cellSize, cellCountX, cellCountY, cellCountZ, timeStep} = grid;
  const initial = new Float32Array(cellCountX * cellCountY * cellCountZ);
  for (let z = 0; z < cellCountZ; z++) {
    for (let y = 0; y < cellCountY; y++) {
      for (let x = 0; x < cellCountX; x++) {
        initial[x + cellCountX * (y + cellCountY * z)] = Math.exp(
          -((x - 5.3) ** 2 / 7 + (y - 4.8) ** 2 / 4 + (z - 2.4) ** 2 / 3)
        );
      }
    }
  }
  const simulator = new WaveEquation3DSimulator({
    grid,
    initialState: {current: initial, previous: initial}
  });
  const probe = simulator.getCellIndex(2, 2, 1);
  const samples = new Float64Array(8192);
  for (let stepIndex = 0; stepIndex < samples.length; stepIndex++) {
    samples[stepIndex] =
      simulator.sampleCell(probe) *
      (0.5 - 0.5 * Math.cos((2 * Math.PI * stepIndex) / (samples.length - 1)));
    simulator.step();
  }
  const dimensions: Vector3Tuple = [
    cellCountX * cellSize,
    cellCountY * cellSize,
    cellCountZ * cellSize
  ];
  const incorrectDimensions: Vector3Tuple = [
    (cellCountX - 1) * cellSize,
    (cellCountY - 1) * cellSize,
    (cellCountZ - 1) * cellSize
  ];
  const modes: Vector3Tuple[] = [
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [2, 0, 0]
  ];
  let maximumRelativeError = 0;
  for (const mode of modes) {
    const discrete = getDiscreteRoomModeFrequency3D(grid, mode);
    const continuum = getRoomModeFrequency3D(dimensions, mode, grid.waveSpeed);
    const wrong = getRoomModeFrequency3D(incorrectDimensions, mode, grid.waveSpeed);
    const peak = findSpectralPeak(samples, timeStep, discrete);
    maximumRelativeError = Math.max(maximumRelativeError, Math.abs(peak / discrete - 1));
    // Allow spectral-peak estimation error (~1.5e-5), while rejecting continuum
    // dispersion at the higher modes and walls positioned through the end-cell centres.
    const peakTolerance = 2e-4;
    expect(Math.abs(peak / discrete - 1)).toBeLessThan(peakTolerance);
    expect(Math.abs(peak - continuum)).toBeLessThan(
      Math.abs(continuum - discrete) + peakTolerance * continuum
    );
    expect(Math.abs(peak / wrong - 1)).toBeGreaterThan(0.03);
  }
  console.log({maximumRoomModeRelativeError: maximumRelativeError});
});

test('propagates a point source at c with the absolute 3D Green function amplitude', () => {
  const grid = createGrid(64, 64, 64);
  const {cellSize, timeStep, waveSpeed} = grid;
  const simulator = new WaveEquation3DSimulator({
    grid,
    faceAdmittances: WAVE_ABSORBING_FACE_ADMITTANCES,
    absorbingLayerCells: 8
  });
  const sourceCells = Uint32Array.of(simulator.getCellIndex(31, 31, 31));
  const sources = new Float64Array(1);
  // At the Gaussian's characteristic frequency 1/(2πσ), a wavelength spans about 31 cells.
  const sigma = 10 * timeStep;
  const pulseCentre = 6 * sigma;
  // The RHS of p_tt - c² ∇²p is F(t)δ(x) in Pa/s² and F is in Pa·m³/s².
  const forcingPeak = 1e5;
  const offsets = [
    [6, 0, 0],
    [12, 0, 0],
    [18, 0, 0],
    [4, 4, 0],
    [8, 8, 0],
    [13, 13, 0]
  ];
  const probes = offsets.map(([x, y, z]) => simulator.getCellIndex(31 + x, 31 + y, 31 + z));
  const radii = offsets.map(([x, y, z]) => cellSize * Math.hypot(x, y, z));
  const peakPressures = new Float64Array(probes.length);
  const peakTimes = new Float64Array(probes.length);
  for (let stepIndex = 0; stepIndex < 125; stepIndex++) {
    const forcingTime = stepIndex * timeStep;
    sources[0] =
      (timeStep ** 2 / cellSize ** 3) *
      forcingPeak *
      Math.exp(-0.5 * ((forcingTime - pulseCentre) / sigma) ** 2);
    simulator.step();
    simulator.addCellSources(sourceCells, sources);
    for (let probeIndex = 0; probeIndex < probes.length; probeIndex++) {
      const pressure = Math.abs(simulator.sampleCell(probes[probeIndex]));
      if (pressure > peakPressures[probeIndex]) {
        peakPressures[probeIndex] = pressure;
        peakTimes[probeIndex] = simulator.stepIndex * timeStep;
      }
    }
  }
  const reference = forcingPeak / (4 * Math.PI * waveSpeed ** 2);
  let maximumRelativeError = 0;
  let maximumTimeErrorInSteps = 0;
  for (let probeIndex = 0; probeIndex < probes.length; probeIndex++) {
    const spreading = peakPressures[probeIndex] * radii[probeIndex];
    maximumRelativeError = Math.max(maximumRelativeError, Math.abs(spreading / reference - 1));
    const timeError = Math.abs(peakTimes[probeIndex] - pulseCentre - radii[probeIndex] / waveSpeed);
    maximumTimeErrorInSteps = Math.max(maximumTimeErrorInSteps, timeError / timeStep);
    // A sampled lattice pulse has dispersion and grid-axis anisotropy relative to
    // the continuum Green function (~0.73% here). The 5% budget excludes a wrong
    // cell-volume factor or replacing spherical 1/r with cylindrical spreading.
    expect(Math.abs(spreading / reference - 1)).toBeLessThan(0.05);
    // Relative directional/spreading regression against the diagonal probe.
    expect(Math.abs(spreading / (peakPressures[5] * radii[5]) - 1)).toBeLessThan(0.05);
    expect(timeError).toBeLessThanOrEqual(2 * timeStep + sigma / 4);
  }
  console.log({maximumFreeFieldRelativeError: maximumRelativeError, maximumTimeErrorInSteps});
});

test.each([
  false,
  true
])('matches the normal-incidence pressure reflection (obstacle=%s)', obstacle => {
  const grid = createGrid(4, 4, 600);
  const area = grid.cellCountX * grid.cellCountY;
  const current = new Float32Array(area * grid.cellCountZ);
  const previous = new Float32Array(current.length);
  const material = new Uint32Array(current.length).fill(2);
  const wall = obstacle ? 550 : grid.cellCountZ;
  material.fill(0, wall * area);
  const centre = 260;
  const probe = 420;
  const pulseWidth = 12;
  for (let z = 0; z < grid.cellCountZ; z++) {
    current.fill(Math.exp(-0.5 * ((z - centre) / pulseWidth) ** 2), z * area, (z + 1) * area);
    previous.fill(
      Math.exp(-0.5 * ((z - centre + 0.5) / pulseWidth) ** 2),
      z * area,
      (z + 1) * area
    );
  }
  const incidentStep = (probe - centre) / 0.5;
  const reflectedStep = (2 * (wall - 0.5) - centre - probe) / 0.5;
  let maximumError = 0;
  for (const absorption of [0.2, 0.5, 0.9]) {
    const admittance = getAdmittanceFromAbsorption(absorption);
    const simulator = new WaveEquation3DSimulator({
      grid,
      cellMaterials: material,
      materialAdmittances: [0, 0, obstacle ? admittance : 0],
      faceAdmittances: [0, 0, 0, 0, 1, obstacle ? 0 : admittance],
      initialState: {current, previous}
    });
    const cellIndex = simulator.getCellIndex(2, 2, probe);
    let incident = 0;
    let reflected = 0;
    for (let stepIndex = 0; stepIndex <= reflectedStep + 80; stepIndex++) {
      const pressure = simulator.sampleCell(cellIndex);
      if (Math.abs(stepIndex - incidentStep) <= 80) incident = Math.max(incident, pressure);
      if (Math.abs(stepIndex - reflectedStep) <= 80) reflected = Math.max(reflected, pressure);
      simulator.step();
    }
    expect(incident).toBeGreaterThan(0.99);
    const error = Math.abs(reflected / incident - Math.sqrt(1 - absorption));
    maximumError = Math.max(maximumError, error);
    // The finite-bandwidth pulse departs from the plane-wave impedance result by ~7e-4.
    // This bound distinguishes the pressure ratio √(1 − α) from the energy ratio 1 − α.
    expect(error).toBeLessThan(0.008);
  }
  console.log({obstacle, maximumReflectionError: maximumError});
});

function computeDiscreteEnergy(
  grid: WaveGrid3DDescriptor,
  material: Uint32Array,
  current: Float32Array,
  previous: Float32Array
): number {
  const {cellCountX, cellCountY, cellCountZ} = grid;
  const planeSize = cellCountX * cellCountY;
  const courantSquared = ((grid.waveSpeed * grid.timeStep) / grid.cellSize) ** 2;
  let energy = 0;
  for (let z = 0; z < cellCountZ; z++) {
    for (let y = 0; y < cellCountY; y++) {
      for (let x = 0; x < cellCountX; x++) {
        const cellIndex = x + cellCountX * y + planeSize * z;
        if (material[cellIndex] === 0) continue;
        energy += (current[cellIndex] - previous[cellIndex]) ** 2;
        for (let axis = 0; axis < 3; axis++) {
          const within =
            axis === 0 ? x + 1 < cellCountX : axis === 1 ? y + 1 < cellCountY : z + 1 < cellCountZ;
          const neighbour = cellIndex + (axis === 0 ? 1 : axis === 1 ? cellCountX : planeSize);
          if (within && material[neighbour] !== 0) {
            energy +=
              courantSquared *
              (current[cellIndex] - current[neighbour]) *
              (previous[cellIndex] - previous[neighbour]);
          }
        }
      }
    }
  }
  return energy / 2;
}

test('conserves discrete energy just below the Courant limit and keeps solids silent', () => {
  const grid = createGrid(8, 10, 9, WAVE_COURANT_LIMIT_3D * (1 - 1e-6));
  const material = new Uint32Array(720).fill(1);
  const solidCell = 200;
  material[solidCell] = 0;
  const initial = Float32Array.from({length: material.length}, (_, cellIndex) =>
    Math.sin(0.8 * cellIndex)
  );
  const simulator = new WaveEquation3DSimulator({
    grid,
    cellMaterials: material,
    initialState: {current: initial, previous: initial}
  });
  const current = new Float32Array(material.length);
  const previous = new Float32Array(material.length);
  expect(simulator.sampleCell(solidCell)).toBe(0);
  const initialEnergy = computeDiscreteEnergy(grid, material, initial, initial);
  let maximumRelativeDrift = 0;
  for (let batch = 0; batch < 20; batch++) {
    simulator.step(100);
    simulator.getState({current, previous});
    expect(current[solidCell]).toBe(0);
    expect(previous[solidCell]).toBe(0);
    const relativeDrift = Math.abs(
      computeDiscreteEnergy(grid, material, current, previous) / initialEnergy - 1
    );
    maximumRelativeDrift = Math.max(maximumRelativeDrift, relativeDrift);
    // Allow float32 pressure readback error; incorrect solid-face energy leakage exceeds this.
    expect(relativeDrift).toBeLessThan(5e-8);
  }
  expect(
    () =>
      new WaveEquation3DSimulator({
        grid: {...grid, timeStep: (grid.cellSize / grid.waveSpeed) * 0.578}
      })
  ).toThrow(/timeStep/);
  console.log({maximumEnergyRelativeDrift: maximumRelativeDrift});
});

test('routes per-step sources and pre-step receivers through the CPU submission wrapper', () => {
  const grid = createGrid(4, 3, 2);
  const initialState = {
    current: new Float32Array(24).fill(0.25),
    previous: new Float32Array(24).fill(0.25)
  };
  const cellMaterials = new Uint32Array(24).fill(1);
  cellMaterials[1] = 0;
  cellMaterials[0] = 2;
  const materialAdmittances = [0, 0, 0.25];
  const sourceCells = Uint32Array.of(0, 1);
  const receiverCells = Uint32Array.of(0, 1, 3);
  const sourceValues = Float32Array.of(1, 99, -0.25, 99, 0.5, 99, 0, 99);
  const faceAdmittances = [0.5, 1, 0.25, 0, 0.75, 0] as const;
  const damping = 7;
  const parameters = getWaveEquation3DParameterValues({damping, faceAdmittances});
  const common = {grid, cellMaterials, materialAdmittances, absorbingLayerCells: 1};
  const simulator = new WaveEquation3DSimulator({
    ...common,
    faceAdmittances,
    damping,
    initialState
  });
  const expectedLoss = (0.5 / 2) * (0.25 + 0.5 + 0.25 + 0.75) + damping * grid.timeStep + 0.5;
  expect(simulator.getLossCoefficients()[0]).toBeCloseTo(expectedLoss, 14);
  const result = computeWaveEquation3DOnCPU(initialState, {
    ...common,
    damping: 0,
    faceAdmittances: WAVE_ABSORBING_FACE_ADMITTANCES,
    stepCount: 4,
    parameters,
    sourceCells,
    sourceValues,
    receiverCells
  });
  expect(result.receiverSamples?.slice(0, 4)).toEqual(
    Float32Array.of(0.25, 0, 0.25, 0.25 + 1 / (1 + expectedLoss))
  );
  const sourceRow = new Float32Array(2);
  // Wrapper plumbing regression against direct calls to the same CPU stepper.
  for (let stepIndex = 0; stepIndex < 4; stepIndex++) {
    for (let receiverIndex = 0; receiverIndex < receiverCells.length; receiverIndex++) {
      expect(result.receiverSamples?.[stepIndex * receiverCells.length + receiverIndex]).toBe(
        Math.fround(simulator.sampleCell(receiverCells[receiverIndex]))
      );
    }
    simulator.step();
    sourceRow.set(sourceValues.subarray(2 * stepIndex, 2 * stepIndex + 2));
    simulator.addCellSources(sourceCells, sourceRow);
  }
  const expected = {current: new Float32Array(24), previous: new Float32Array(24)};
  simulator.getState(expected);
  expect(result.current).toEqual(expected.current);
  expect(result.previous).toEqual(expected.previous);
  expect(simulator.stepIndex).toBe(4);
  simulator.reset();
  expect(simulator.stepIndex).toBe(0);
  expect(simulator.sampleCell(0)).toBe(0.25);
  expect(simulator.sampleCell(1)).toBe(0);
  expect(() => computeWaveEquation3DOnCPU(initialState, {...common, stepCount: 3})).toThrow(/even/);
  expect(() =>
    computeWaveEquation3DOnCPU(initialState, {
      ...common,
      stepCount: 4,
      sourceCells: Uint32Array.of(0, 0),
      sourceValues
    })
  ).toThrow(/unique/);
});

test('samples between translated cell centres and clamps beyond the outer cell faces', () => {
  const grid = {...createGrid(2, 2, 2), cellSize: 1, origin: [1, 2, 3] as const};
  const initial = Float32Array.of(0, 1, 2, 3, 4, 5, 6, 7);
  const material = new Uint32Array(8).fill(1);
  const simulator = new WaveEquation3DSimulator({
    grid,
    cellMaterials: material,
    initialState: {current: initial, previous: initial}
  });
  initial.fill(0);
  material.fill(0);
  expect(simulator.samplePosition([1.5, 2.5, 3.5])).toBe(3.5);
  expect(simulator.samplePosition([-200, 2.5, 30])).toBe(5);
  expect(simulator.getCellIndexAtPosition([0.5, 2.6, 3.51])).toBe(6);
  expect(simulator.getCellIndexAtPosition([2.5, 2, 3])).toBe(1);
  expect(() => simulator.getCellIndexAtPosition([2.501, 2, 3])).toThrow(/position/);
  simulator.step();
  expect(simulator.sampleCell(0)).toBeGreaterThan(0);
  simulator.reset();
  expect(simulator.sampleCell(7)).toBe(7);
});
