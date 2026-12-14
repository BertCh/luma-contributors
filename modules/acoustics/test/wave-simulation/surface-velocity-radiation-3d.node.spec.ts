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
import {WaveEquation3DSimulator} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {createNearFieldWaveGrid3D} from '../../src/wave-simulation/wave-equation-3d-grid';
import {createIcosphereMesh} from './mesh-3d-test-helpers';

const RADIUS = 0.08; // m
const DENSITY = 1.2; // kg/m³
const PULSE_WIDTH = 0.00045; // Gaussian standard deviation, s
const PULSE_CENTRE = 6 * PULSE_WIDTH; // s
const PEAK_VELOCITY = 0.01; // m/s

type ProbePosition = readonly [number, number, number];

function computeVelocity(time: number): number {
  const phase = (time - PULSE_CENTRE) / PULSE_WIDTH;
  return PEAK_VELOCITY * Math.exp(-0.5 * phase ** 2);
}

function recordSpherePressure(probes: readonly ProbePosition[], hemisphereOnly: boolean) {
  const startedAt = performance.now();
  const nearField = createNearFieldWaveGrid3D({
    centre: [0, 0, 0],
    size: 1.6,
    cellSize: 0.025,
    absorbingLayerCells: 4
  });
  const {grid, maximumValidFrequency} = nearField;
  // A Gaussian's Fourier envelope is exp(−(2πfσ)²/2); at 3/(2πσ) it is 1.11% of DC.
  expect(3 / (2 * Math.PI * PULSE_WIDTH)).toBeLessThan(maximumValidFrequency);
  const mesh = createIcosphereMesh(RADIUS, 3);
  const {solid, solidCellCount} = voxelizeTriangleMesh(mesh, grid);
  const cellMaterials = createCellMaterials3D(grid);
  applySolidToCellMaterials(cellMaterials, solid);
  expect(solidCellCount).toBeGreaterThan(0);
  const samples = createTriangleSurfaceSamples(mesh);
  const sampledArea = samples.areas.reduce((total, area) => total + area, 0);
  const activePatches = Uint8Array.from(samples.areas, (_, sampleIndex) =>
    Number(!hemisphereOnly || samples.positions[3 * sampleIndex] > 0)
  );
  const source = createSurfaceVelocitySource(samples, (time, target) => {
    const velocity = computeVelocity(time);
    for (let sampleIndex = 0; sampleIndex < target.length; sampleIndex++) {
      target[sampleIndex] = activePatches[sampleIndex] * velocity;
    }
  });
  const injector = new SurfaceVelocityInjector3D({grid, source, cellMaterials, density: DENSITY});
  expect(injector.unmappedSampleCount).toBe(0);
  const simulator = new WaveEquation3DSimulator({...nearField, cellMaterials});
  const {timeStep, waveSpeed} = grid;
  const radii = probes.map(position => Math.hypot(...position));
  // End each trace just after the expected second lobe of the direct arrival at that probe.
  const traces = radii.map(
    radius =>
      new Float64Array(
        Math.ceil((PULSE_CENTRE + radius / waveSpeed + 1.5 * PULSE_WIDTH) / timeStep)
      )
  );
  const stepCount = Math.max(...traces.map(trace => trace.length));
  for (let stepIndex = 0; stepIndex < stepCount; stepIndex++) {
    simulator.step(1);
    injector.injectStep(simulator, stepIndex);
    for (let probeIndex = 0; probeIndex < probes.length; probeIndex++) {
      const trace = traces[probeIndex];
      if (stepIndex < trace.length) trace[stepIndex] = simulator.samplePosition(probes[probeIndex]);
    }
  }
  return {grid, sampledArea, radii, traces, runtimeMilliseconds: performance.now() - startedAt};
}

function computeSphereReference(
  sampleCount: number,
  radius: number,
  sampledArea: number,
  timeStep: number,
  waveSpeed: number
): Float64Array {
  // The outgoing radial solution is p(r,t) = F(t − (r−a)/c)/r. At r=a, linear Euler
  // gives ∂p/∂r = −ρv′, hence F′ + (c/a)F = ρca v′. With F initially zero, its solution
  // is the causal convolution of v′ with (c/a)exp(−ct/a), scaled by ρa².
  // Use sampledArea/(4π) for a² so the reference preserves the polygonal mesh's input flux.
  const delay = (radius - RADIUS) / waveSpeed;
  const substeps = 8;
  const substep = timeStep / substeps;
  const decay = Math.exp((-waveSpeed * substep) / RADIUS);
  const weight = -Math.expm1((-waveSpeed * substep) / RADIUS);
  const pressureScale = (DENSITY * sampledArea) / (4 * Math.PI * radius);
  const reference = new Float64Array(sampleCount);
  let filteredDerivative = 0;
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    for (let substepIndex = 0; substepIndex < substeps; substepIndex++) {
      const time = (sampleIndex * substeps + substepIndex + 0.5) * substep - delay;
      const derivative = (-(time - PULSE_CENTRE) * computeVelocity(time)) / PULSE_WIDTH ** 2;
      // Integrate the exponential kernel exactly over each interval with v′ at the midpoint.
      filteredDerivative = decay * filteredDerivative + weight * derivative;
    }
    reference[sampleIndex] = pressureScale * filteredDerivative;
  }
  return reference;
}

function measurePulse(trace: Float64Array, timeStep: number) {
  let minimum = Infinity;
  let maximumIndex = 0;
  for (let sampleIndex = 0; sampleIndex < trace.length; sampleIndex++) {
    minimum = Math.min(minimum, trace[sampleIndex]);
    if (trace[sampleIndex] > trace[maximumIndex]) maximumIndex = sampleIndex;
  }
  const maximum = trace[maximumIndex];
  // The vertex of the parabola through the three samples nearest the positive peak gives
  // its arrival time with sub-step precision. Trace index zero is the first advanced level.
  const before = trace[maximumIndex - 1];
  const after = trace[maximumIndex + 1];
  const offset = (0.5 * (before - after)) / (before - 2 * maximum + after);
  return {peakToPeak: maximum - minimum, arrival: (maximumIndex + 1 + offset) * timeStep};
}

function computeCorrelation(trace: Float64Array, reference: Float64Array): number {
  let product = 0;
  let traceEnergy = 0;
  let referenceEnergy = 0;
  for (let sampleIndex = 0; sampleIndex < trace.length; sampleIndex++) {
    product += trace[sampleIndex] * reference[sampleIndex];
    traceEnergy += trace[sampleIndex] ** 2;
    referenceEnergy += reference[sampleIndex] ** 2;
  }
  // Zero-lag normalized cross-correlation retains sensitivity to timing and polarity.
  return product / Math.sqrt(traceEnergy * referenceEnergy);
}

test('radiates the outgoing pressure of a uniformly pulsating sphere', () => {
  const probes = [
    [0.4, 0, 0],
    [0.6, 0, 0],
    [0.4 / Math.sqrt(3), 0.4 / Math.sqrt(3), 0.4 / Math.sqrt(3)],
    [0.6 / Math.sqrt(3), 0.6 / Math.sqrt(3), 0.6 / Math.sqrt(3)]
  ] as const;
  const {grid, sampledArea, radii, traces, runtimeMilliseconds} = recordSpherePressure(
    probes,
    false
  );
  const {cellSize, timeStep, waveSpeed} = grid;
  const arrivalTolerance = 2 * timeStep + cellSize / waveSpeed;
  const results = traces.map((trace, probeIndex) => {
    const reference = computeSphereReference(
      trace.length,
      radii[probeIndex],
      sampledArea,
      timeStep,
      waveSpeed
    );
    const measured = measurePulse(trace, timeStep);
    const expected = measurePulse(reference, timeStep);
    return {
      probe: probes[probeIndex].join(', '),
      correlation: computeCorrelation(trace, reference),
      peakToPeakPascals: measured.peakToPeak,
      referencePeakToPeakPascals: expected.peakToPeak,
      amplitudeRatio: measured.peakToPeak / expected.peakToPeak,
      arrivalErrorSeconds: measured.arrival - expected.arrival
    };
  });
  console.log({sampledArea, timeStep, arrivalTolerance, runtimeMilliseconds, results});
  for (const {probe, correlation, amplitudeRatio, arrivalErrorSeconds} of results) {
    expect(correlation, probe).toBeGreaterThan(0.98);
    // The voxelized, finite grid differs from the continuum pulsating sphere by up to
    // 5.8% here. The 10% amplitude bound excludes a doubled area or h² source scaling.
    expect(Math.abs(amplitudeRatio - 1), probe).toBeLessThanOrEqual(0.1);
    expect(Math.abs(arrivalErrorSeconds), probe).toBeLessThanOrEqual(arrivalTolerance);
  }
}, 30_000);

test('radiates stronger pressure towards the vibrating hemisphere', () => {
  const {grid, traces, runtimeMilliseconds} = recordSpherePressure(
    [
      [0.6, 0, 0],
      [-0.6, 0, 0]
    ],
    true
  );
  const forward = measurePulse(traces[0], grid.timeStep).peakToPeak;
  const backward = measurePulse(traces[1], grid.timeStep).peakToPeak;
  console.log({forwardPascals: forward, backwardPascals: backward, runtimeMilliseconds});
  expect(backward).toBeGreaterThan(0);
  expect(forward).toBeGreaterThan(backward);
}, 30_000);
