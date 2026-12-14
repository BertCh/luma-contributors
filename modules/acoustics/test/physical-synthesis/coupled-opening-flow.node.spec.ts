// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {selectBoundaryTriangles} from '../../src/modal-analysis/instrument-geometry/boundary-selection';
import {createStructuredGridTetrahedralMesh} from '../../src/modal-analysis/instrument-geometry/structured-grid-mesh';
import {createCylinderTetrahedralMesh} from '../../src/modal-analysis/mesh/tetrahedral-cylinder';
import {computeTetrahedralMeshSamples} from '../../src/modal-analysis/mesh/tetrahedral-mesh-sampling';
import {createAcousticModalModel} from '../../src/modal-analysis/structural-acoustic/acoustic-modal-model';
import {createCoupledModalSystem} from '../../src/modal-analysis/structural-acoustic/coupled-modal-system';
import {
  type AcousticModalModel,
  AIR_AT_20_CELSIUS,
  type StructuralModalPart
} from '../../src/modal-analysis/structural-acoustic/structural-acoustic-types';
import {CoupledModalVoice} from '../../src/physical-synthesis/coupled-modal-voice';
import {
  adaptCoupledSurfaceVelocitySource,
  captureCoupledSurfaceVelocities,
  createCoupledSurfaceVelocitySampler
} from '../../src/physical-synthesis/coupled-surface-velocity';

const {density, soundSpeed} = AIR_AT_20_CELSIUS;
const SAMPLE_RATE = 48000;
const ANGULAR_SCALE = 2 * Math.PI;
const RADIATING_SELECTION = {radiatingOnly: true, radiatingSurfaces: []};
const STRIKE = {kind: 'strike', time: 0, position: 0, force: 50, duration: 0.001} as const;

function createPistonFixture(
  fluid: AcousticModalModel,
  pistonX: number,
  pistonY: number,
  pistonArea: number
) {
  const pistonShape = 1 / Math.sqrt(0.15);
  const part: StructuralModalPart = {
    label: 'Rigid piston on a stiff spring',
    modal: {
      modeCount: 1,
      frequencies: Float64Array.of(12000),
      dampingRatios: Float64Array.of(0),
      vertexCount: 1,
      vertexPositions: Float32Array.of(pistonX, pistonY, 0),
      modeShapes: Float32Array.of(pistonShape),
      radiationWeights: Float64Array.of(0)
    },
    surface: {
      modeCount: 1,
      sampleCount: 1,
      positions: Float64Array.of(pistonX, pistonY, 0),
      normals: Float64Array.of(0, 0, 1),
      areas: Float64Array.of(pistonArea),
      normalDisplacements: Float64Array.of(pistonShape)
    },
    statistics: {degreeCount: 1, assemblySeconds: 0, eigenSolveSeconds: 0}
  };
  const parts = [part];
  const system = createCoupledModalSystem({
    parts,
    fluids: [fluid],
    interfaces: [{partIndex: 0, fluidIndex: 0, surfaceSampleIndices: Uint32Array.of(0)}],
    maximumModeCount: 1
  });
  // The wetted piston sits on the inside of the enclosure, so only the mouth radiates.
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE});
  const sampler = createCoupledSurfaceVelocitySampler(system, parts, RADIATING_SELECTION);
  const excludedOptions = {...RADIATING_SELECTION, includeOpenings: false};
  const excluded = createCoupledSurfaceVelocitySampler(system, parts, excludedOptions);
  const amplitudes = new Float64Array(2);
  const pressure = new Float32Array(1);
  const velocities = new Float32Array(sampler.sampleCount);
  const excludedVelocities = new Float32Array(excluded.sampleCount);
  const strikeFrames = Math.ceil(STRIKE.duration * SAMPLE_RATE);
  voice.excite(STRIKE);
  voice.renderBlock(new Float32Array(strikeFrames), 0, strikeFrames);

  function readState(row: number): number {
    return (
      amplitudes[0] * system.modeStateVectors[row] +
      amplitudes[1] * system.modeStateVectors[system.stateSize + row]
    );
  }

  function advance() {
    pressure[0] = 0;
    voice.renderBlock(pressure, 0, 1);
    voice.getCoupledModeStates(amplitudes);
    sampler.writeNormalVelocities(voice, velocities, 0);
    excluded.writeNormalVelocities(voice, excludedVelocities, 0);
    return {
      pressure: pressure[0],
      flow: sampler.areas.reduce((sum, area, sample) => sum + area * velocities[sample], 0),
      excludedFlow: excluded.areas.reduce(
        (sum, area, sample) => sum + area * excludedVelocities[sample],
        0
      ),
      functionalFlow:
        amplitudes[0] * system.radiation.volumeVelocities[0] +
        amplitudes[1] * system.radiation.volumeVelocities[1],
      acousticVelocity: readState(1),
      acousticCoordinate: readState(3) / (ANGULAR_SCALE * fluid.frequencies[0])
    };
  }

  return {advance, excluded, parts, sampler, system, voice};
}

test('samples signed outward volume flow at the first open-closed cylindrical tube resonance', () => {
  const length = 0.5;
  const radius = 0.0125;
  const angularDivisions = 16;
  const mesh = createCylinderTetrahedralMesh({
    radius,
    height: length,
    radialDivisions: 1,
    angularDivisions,
    heightDivisions: 10
  });
  const exit = selectBoundaryTriangles(mesh, (_, normal) => normal[2] > 0.99);
  const fluid = createAcousticModalModel({
    mesh,
    modeCount: 1,
    boundaryConditions: [{kind: 'open-end', boundaryTriangles: exit, radius}]
  });
  const area = (angularDivisions / 2) * radius ** 2 * Math.sin(ANGULAR_SCALE / angularDivisions);
  const {advance, parts, sampler, system, voice} = createPistonFixture(fluid, 0, 0, area);
  // Levine & Schwinger (1948), doi:10.1103/PhysRev.73.383, gives the unflanged 0.6133 a.
  // The 1D standing wave at the finite-inertance load has cot(kL) = kΔ. Solving
  // that equation avoids the singular 1/cos(kL_eff) gain at a lossless resonance.
  const endCorrection = 0.6133 * radius;
  let lower = 0;
  let upper = Math.PI / (2 * length);
  for (let iteration = 0; iteration < 50; iteration++) {
    const midpoint = (lower + upper) / 2;
    if (1 / Math.tan(midpoint * length) > midpoint * endCorrection) {
      lower = midpoint;
    } else {
      upper = midpoint;
    }
  }
  const wavenumber = (lower + upper) / 2;
  const referenceFrequency = (soundSpeed * wavenumber) / ANGULAR_SCALE;
  const axialNorm = length / 2 + Math.sin(2 * wavenumber * length) / (4 * wavenumber);
  // Different reference method: differentiate the normalized 1D cosine field at the
  // mouth and integrate over the inscribed polygon. The FEM eigenvector fixes only
  // the arbitrary sign of the standing-wave coordinate at the rigid end.
  const signedPotentialScale =
    (Math.sign(fluid.potentialShapes[0]) * soundSpeed) / Math.sqrt(density * area * axialNorm);
  const flowPerCoordinate =
    -area * signedPotentialScale * wavenumber * Math.sin(wavenumber * length);
  let peakFlow = 0;
  let signedPeakFlow = 0;
  let peakAudioFrame = 0;
  let peakReference = 0;
  let maximumFlowError = 0;
  let maximumFunctionalError = 0;
  for (let frame = 0; frame < Math.ceil((2 * SAMPLE_RATE) / referenceFrequency); frame++) {
    const {flow, functionalFlow, acousticCoordinate} = advance();
    const expectedFlow = flowPerCoordinate * acousticCoordinate;
    if (Math.abs(flow) > peakFlow) {
      peakFlow = Math.abs(flow);
      signedPeakFlow = flow;
      peakAudioFrame = Math.ceil(STRIKE.duration * SAMPLE_RATE) + frame + 1;
    }
    peakReference = Math.max(peakReference, Math.abs(expectedFlow));
    maximumFlowError = Math.max(maximumFlowError, Math.abs(flow - expectedFlow));
    maximumFunctionalError = Math.max(maximumFunctionalError, Math.abs(flow - functionalFlow));
  }
  console.log('Tube opening flow', {
    peakFlow,
    peakReference,
    referenceFrequency,
    relativeFrequencyError: system.frequencies[0] / referenceFrequency - 1,
    relativeFlowError: maximumFlowError / peakReference,
    relativeFunctionalError: maximumFunctionalError / peakReference
  });
  // About 10× the measured T10 errors. Signed flow excludes reversed flow, area omission
  // and using φ̇ for φ. The frequency bound excludes a zero end correction.
  expect(maximumFlowError / peakReference).toBeLessThan(1.5e-5);
  expect(Math.abs(system.frequencies[0] / referenceFrequency - 1)).toBeLessThan(2.5e-6);
  // Plumbing regression: face flows sum to the compact listener's aperture functional.
  expect(maximumFunctionalError / peakReference).toBeLessThan(3e-7);
  expect(sampler.sampleCount).toBe(angularDivisions);
  expect(sampler.areas.reduce((sum, faceArea) => sum + faceArea, 0) / area).toBeCloseTo(1, 7);
  for (let sample = 0; sample < sampler.sampleCount; sample++) {
    expect(sampler.positions[3 * sample + 2]).toBe(length);
    expect(sampler.normals[3 * sample + 2]).toBe(1);
  }
  // End-to-end regression for the transferable capture and the FDTD source adapter.
  const capture = captureCoupledSurfaceVelocities(
    new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE}),
    [STRIKE],
    {
      ...RADIATING_SELECTION,
      duration: (peakAudioFrame + 1) / SAMPLE_RATE,
      frameRate: SAMPLE_RATE
    }
  );
  const adapted = adaptCoupledSurfaceVelocitySource(capture);
  const capturedVelocities = new Float32Array(adapted.sampleCount);
  adapted.computeNormalVelocities(peakAudioFrame / SAMPLE_RATE, capturedVelocities);
  const capturedFlow = adapted.areas.reduce(
    (sum, faceArea, sample) => sum + faceArea * capturedVelocities[sample],
    0
  );
  expect(capturedFlow).toBe(signedPeakFlow);

  // Structural rows keep their original indices and only they have displacement.
  const all = createCoupledSurfaceVelocitySampler(system, parts);
  expect(all.sampleCount).toBe(1 + angularDivisions);
  expect(all.positions.subarray(3)).toEqual(sampler.positions);
  const displacements = new Float32Array(all.sampleCount).fill(1);
  all.writeSurfaceDisplacements(voice, displacements, 0);
  expect(displacements[0]).not.toBe(0);
  expect(displacements.subarray(1)).toEqual(new Float32Array(angularDivisions));
});

test('radiates the lumped Helmholtz monopole from a rectangular slot and silences it on opt-out', () => {
  const side = 0.1;
  const volume = side ** 3;
  const area = 0.009 * 0.008;
  const effectiveNeckLength = 0.07;
  const horizontal = Float64Array.of(0, 0.034, 0.046, 0.049, 0.055, 0.066, side);
  const transverse = Float64Array.of(0, 0.035, 0.046, 0.054, 0.065, side);
  const vertical = Float64Array.of(0, 0.025, 0.05, 0.07, 0.085, side);
  const {mesh} = createStructuredGridTetrahedralMesh({
    divisions: [6, 5, 5],
    axisCoordinates: [horizontal, transverse, vertical]
  });
  const exit = selectBoundaryTriangles(
    mesh,
    ([x, y], normal) => normal[2] > 0.99 && x > 0.046 && x < 0.055 && y > 0.046 && y < 0.054
  );
  const fluid = createAcousticModalModel({
    mesh,
    modeCount: 1,
    elementOrder: 'linear',
    boundaryConditions: [
      {
        kind: 'open-end',
        flange: 'flanged',
        boundaryTriangles: exit,
        radius: Math.sqrt(area / Math.PI),
        endCorrection: effectiveNeckLength
      }
    ]
  });
  const {advance, excluded, sampler, system, voice} = createPistonFixture(
    fluid,
    0.05,
    0.05,
    side ** 2
  );
  // Lumped compliance  V/(ρc²) and neck inertance ρℓ/A give ω_H² = c² A/(Vℓ).
  // Read the velocity-potential rate at the rigid end in the uniform, unit-mass
  // cavity approximation. Continuity gives U = V/c² · ∂²φ/∂t², and a free-space
  // monopole at 1 m gives p = ρ/(4π) · dU/dt (with propagation delay omitted).
  const referenceRate = soundSpeed * Math.sqrt(area / (volume * effectiveNeckLength));
  const potentialScale =
    (Math.sign(fluid.potentialShapes[0]) * soundSpeed) / Math.sqrt(density * volume);
  const pressurePerAcousticVelocity =
    (-density / (4 * Math.PI)) * (volume / soundSpeed ** 2) * referenceRate ** 2 * potentialScale;
  let peakFlow = 0;
  let peakExcludedFlow = 0;
  let peakListenerPressure = 0;
  let peakReferencePressure = 0;
  let maximumPressureError = 0;
  for (
    let frame = 0;
    frame < Math.ceil((2 * ANGULAR_SCALE * SAMPLE_RATE) / referenceRate);
    frame++
  ) {
    const {flow, excludedFlow, pressure, acousticVelocity} = advance();
    const expectedPressure = pressurePerAcousticVelocity * acousticVelocity;
    peakFlow = Math.max(peakFlow, Math.abs(flow));
    peakExcludedFlow = Math.max(peakExcludedFlow, Math.abs(excludedFlow));
    peakListenerPressure = Math.max(peakListenerPressure, Math.abs(pressure));
    peakReferencePressure = Math.max(peakReferencePressure, Math.abs(expectedPressure));
    maximumPressureError = Math.max(maximumPressureError, Math.abs(pressure - expectedPressure));
  }
  const pressurePerFlow = (density * ANGULAR_SCALE * system.frequencies[0]) / (4 * Math.PI);
  const peakSamplePressure = pressurePerFlow * peakFlow;
  const peakExcludedPressure = pressurePerFlow * peakExcludedFlow;
  console.log('Slot monopole pressure at 1 m', {
    peakSamplePressure,
    peakListenerPressure,
    peakReferencePressure,
    peakExcludedPressure,
    relativeLumpedPressureError: maximumPressureError / peakReferencePressure,
    relativeSamplePressureError: peakSamplePressure / peakListenerPressure - 1
  });
  // 5% allows the measured ~2% finite-cavity departure from uniform compliance.
  // It excludes a baffled 2π denominator, a missing ω or a missing triangular patch.
  expect(Math.abs(peakSamplePressure / peakReferencePressure - 1)).toBeLessThan(0.05);
  expect(maximumPressureError / peakReferencePressure).toBeLessThan(0.05);
  // Plumbing regression: sample-derived pressure agrees with the opening-only listener.
  // The peaks occur a quarter period apart, with distinct damping and sample instants.
  expect(Math.abs(peakSamplePressure / peakListenerPressure - 1)).toBeLessThan(0.0013);
  expect(peakExcludedPressure).toBe(0);
  expect(excluded.sampleCount).toBe(0);
  expect(sampler.sampleCount).toBe(4);
  expect(sampler.areas.reduce((sum, faceArea) => sum + faceArea, 0) / area).toBeCloseTo(1, 7);
  expect(sampler.areas[0]).not.toBe(sampler.areas[2]);

  // Local readout regression. Independently interpolate a T4 trace by locating the
  // face centroid in the volume mesh. An affine trace averages to its centroid value.
  const {acousticCoordinate} = advance();
  const {nodeIndices, weights} = computeTetrahedralMeshSamples(fluid.mesh, sampler.positions);
  const velocities = new Float32Array(sampler.sampleCount);
  sampler.writeNormalVelocities(voice, velocities, 0);
  let maximumFaceError = 0;
  for (let sample = 0; sample < sampler.sampleCount; sample++) {
    let potential = 0;
    const first = sample * fluid.mesh.elementNodeCount;
    for (let node = first; node < first + fluid.mesh.elementNodeCount; node++) {
      potential += weights[node] * fluid.potentialShapes[nodeIndices[node]];
    }
    const expectedVelocity = (-potential * acousticCoordinate) / effectiveNeckLength;
    maximumFaceError = Math.max(
      maximumFaceError,
      Math.abs(velocities[sample] / expectedVelocity - 1)
    );
  }
  // Allows Float32 centroids and velocities, and excludes a uniform velocity over the slot.
  expect(maximumFaceError).toBeLessThan(1e-6);
});
