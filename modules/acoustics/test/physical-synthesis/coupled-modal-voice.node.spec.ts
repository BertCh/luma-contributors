// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {cpuUsage} from 'node:process';
import {expect, test} from 'vitest';
import {createCylinderTetrahedralMesh} from '../../src/modal-analysis/mesh/tetrahedral-cylinder';
import {createAcousticModalModel} from '../../src/modal-analysis/structural-acoustic/acoustic-modal-model';
import {
  type CoupledModalSystem,
  createCoupledModalSystem
} from '../../src/modal-analysis/structural-acoustic/coupled-modal-system';
import {createMembraneStructuralPart} from '../../src/modal-analysis/structural-acoustic/membrane-finite-element';
import {AIR_AT_20_CELSIUS} from '../../src/modal-analysis/structural-acoustic/structural-acoustic-types';
import {CoupledModalVoice} from '../../src/physical-synthesis/coupled-modal-voice';
import {
  captureCoupledSurfaceVelocities,
  createCoupledSurfaceVelocitySampler
} from '../../src/physical-synthesis/coupled-surface-velocity';
import type {ExcitationEvent} from '../../src/physical-synthesis/excitation';
import {computeHertzianContact, MALLETS} from '../../src/physical-synthesis/hertzian-contact';
import {INTERACTION_FIELD} from '../../src/physical-synthesis/interaction-state';
import {renderOffline} from '../../src/physical-synthesis/offline-renderer';
import {
  computeRealFourierTransform,
  createRealFourierTransformPlan
} from '../../src/signal-processing/fourier-transform';

const SAMPLE_RATE = 48000;
const ANGULAR_SCALE = 2 * Math.PI;
const RADIUS = 0.2;
const DEPTH = 0.3;
const LISTENER = {position: [1.3, 0.7, 1.5] as const};
const STRIKE = {
  kind: 'strike',
  time: 0,
  position: [0, 0, DEPTH],
  vertexIndex: 0,
  force: 14,
  duration: 0.0011
} satisfies ExcitationEvent;

function createFixture(lossFactor: number, acousticModeCount = 10) {
  const start = performance.now();
  const radialDivisions = 3;
  const angularDivisions = 18;
  const mesh = createCylinderTetrahedralMesh({
    radius: RADIUS,
    height: DEPTH,
    radialDivisions,
    angularDivisions,
    heightDivisions: 3
  });
  // Use the cavity's own conforming cap triangulation for the clamped membrane.
  const nodeCount = 1 + radialDivisions * angularDivisions;
  const topStart = mesh.nodeCount - nodeCount;
  const nodePositions = new Float64Array(2 * nodeCount);
  for (let node = 0; node < nodeCount; node++) {
    nodePositions[2 * node] = mesh.nodePositions[3 * (topStart + node)];
    nodePositions[2 * node + 1] = mesh.nodePositions[3 * (topStart + node) + 1];
  }
  const cap: number[] = [];
  for (let offset = 0; offset < mesh.boundaryTriangles.length; offset += 3) {
    const first = mesh.boundaryTriangles[offset] - topStart;
    const middle = mesh.boundaryTriangles[offset + 1] - topStart;
    const last = mesh.boundaryTriangles[offset + 2] - topStart;
    if (Math.min(first, middle, last) >= 0) {
      cap.push(first, middle, last);
    }
  }
  const part = createMembraneStructuralPart({
    mesh: {
      nodePositions,
      nodeCount,
      elements: Uint32Array.from(cap),
      elementCount: cap.length / 3,
      elementNodeCount: 3,
      boundaryNodes: Uint32Array.from(
        {length: angularDivisions},
        (_, angle) => nodeCount - angularDivisions + angle
      )
    },
    tension: 2000,
    surfaceDensity: 0.25,
    elevation: DEPTH,
    modeCount: 6,
    label: 'Clamped membrane',
    lossFactor
  });
  const fluid = createAcousticModalModel({
    mesh,
    elementOrder: 'linear',
    modeCount: acousticModeCount
  });
  const parts = [part];
  const system = createCoupledModalSystem({
    parts,
    fluids: [fluid],
    interfaces: [
      {
        partIndex: 0,
        fluidIndex: 0,
        surfaceSampleIndices: Uint32Array.from(
          {length: part.upperSampleCount},
          (_, index) => part.upperSampleCount + index
        )
      }
    ]
  });
  const radiatingSurfaces = [
    {
      partIndex: 0,
      surfaceSampleIndices: Uint32Array.from({length: part.upperSampleCount}, (_, index) => index)
    }
  ];
  console.log('Membrane and cavity', {
    degrees: [part.statistics.degreeCount, fluid.statistics.degreeCount],
    stateSize: system.stateSize,
    coupledModes: system.modeCount,
    eigenSolveSeconds: [part.statistics.eigenSolveSeconds, fluid.statistics.eigenSolveSeconds],
    totalSeconds: (performance.now() - start) / 1000
  });
  return {part, parts, system, radiatingSurfaces};
}

function computeDot(first: Float64Array, second: ArrayLike<number>): number {
  let sum = 0;
  for (let index = 0; index < first.length; index++) {
    sum += first[index] * second[index];
  }
  return sum;
}

function multiplyMatrix(matrix: Float64Array, state: Float64Array, target: Float64Array): void {
  const size = state.length;
  for (let row = 0; row < size; row++) {
    let sum = 0;
    for (let column = 0; column < size; column++) {
      sum += matrix[row * size + column] * state[column];
    }
    target[row] = sum;
  }
}

function createReference(
  fixture: ReturnType<typeof createFixture>,
  peak: number,
  duration: number
) {
  const {part, system} = fixture;
  const {structuralModeCount, fluidModeCount, stateSize} = system;
  const velocityCount = structuralModeCount + fluidModeCount;
  const skew = new Float64Array(stateSize ** 2);
  const damping = new Float64Array(stateSize);
  let positionRow = velocityCount;
  for (let row = 0; row < velocityCount; row++) {
    const angularFrequency =
      ANGULAR_SCALE *
      (row < structuralModeCount
        ? system.structuralFrequencies[row]
        : system.fluidFrequencies[row - structuralModeCount]);
    damping[row] =
      2 *
      angularFrequency *
      (row < structuralModeCount
        ? system.structuralDampingRatios[row]
        : system.fluidDampingRatios[row - structuralModeCount]);
    if (row < structuralModeCount || angularFrequency > 1e-8) {
      skew[row * stateSize + positionRow] = -angularFrequency;
      skew[positionRow * stateSize + row] = angularFrequency;
      positionRow++;
    }
  }
  for (let structure = 0; structure < structuralModeCount; structure++) {
    for (let fluid = 0; fluid < fluidModeCount; fluid++) {
      const row = structuralModeCount + fluid;
      const value = system.couplingMatrix[structure * fluidModeCount + fluid];
      skew[structure * stateSize + row] = value;
      skew[row * stateSize + structure] = -value;
    }
  }
  const forceShape = new Float64Array(stateSize);
  forceShape.set(part.modal.modeShapes.subarray(0, structuralModeCount));
  const probe = new Float64Array(stateSize);
  const probeSample = Math.floor(part.upperSampleCount / 3);
  const {normalDisplacements, areas, positions} = part.surface;
  probe.set(
    normalDisplacements.subarray(
      probeSample * structuralModeCount,
      (probeSample + 1) * structuralModeCount
    )
  );
  const volume = new Float64Array(stateSize);
  const moment = new Float64Array(stateSize);
  const quadrupole = new Float64Array(stateSize);
  const direction = LISTENER.position.map((value, axis) => value - system.radiation.centroid[axis]);
  const distance = Math.hypot(...direction);
  for (let sample = 0; sample < part.upperSampleCount; sample++) {
    const lever =
      direction.reduce(
        (sum, component, axis) =>
          sum + component * (positions[3 * sample + axis] - system.radiation.centroid[axis]),
        0
      ) / distance;
    for (let mode = 0; mode < structuralModeCount; mode++) {
      const flow = areas[sample] * normalDisplacements[sample * structuralModeCount + mode];
      volume[mode] += flow;
      moment[mode] += flow * lever;
      quadrupole[mode] += flow * lever * lever;
    }
  }

  const state = new Float64Array(stateSize);
  const interim = new Float64Array(stateSize);
  const slopes = Array.from({length: 4}, () => new Float64Array(stateSize));
  const substeps = 16;
  const step = 1 / (substeps * SAMPLE_RATE);
  let tick = 0;
  let work = 0;
  function calculateSlope(input: Float64Array, slope: Float64Array, time: number) {
    multiplyMatrix(skew, input, slope);
    const force = time < duration ? peak * Math.sin((Math.PI * time) / duration) : 0;
    for (let row = 0; row < stateSize; row++) {
      slope[row] += force * forceShape[row] - damping[row] * input[row];
    }
    return force * computeDot(forceShape, input);
  }
  return {
    probeSample,
    stepAudioSample() {
      for (let substep = 0; substep < substeps; substep++) {
        const time = tick++ * step;
        const firstWork = calculateSlope(state, slopes[0], time);
        for (let row = 0; row < stateSize; row++) {
          interim[row] = state[row] + 0.5 * step * slopes[0][row];
        }
        const secondWork = calculateSlope(interim, slopes[1], time + step / 2);
        for (let row = 0; row < stateSize; row++) {
          interim[row] = state[row] + 0.5 * step * slopes[1][row];
        }
        const thirdWork = calculateSlope(interim, slopes[2], time + step / 2);
        for (let row = 0; row < stateSize; row++) {
          interim[row] = state[row] + step * slopes[2][row];
        }
        const fourthWork = calculateSlope(interim, slopes[3], time + step);
        for (let row = 0; row < stateSize; row++) {
          state[row] +=
            (step * (slopes[0][row] + 2 * slopes[1][row] + 2 * slopes[2][row] + slopes[3][row])) /
            6;
        }
        work += (step * (firstWork + 2 * secondWork + 2 * thirdWork + fourthWork)) / 6;
      }
    },
    getProbeVelocity: () => computeDot(probe, state),
    getProbeDisplacement: () => {
      let displacement = 0;
      for (let mode = 0; mode < structuralModeCount; mode++) {
        displacement +=
          (probe[mode] * state[velocityCount + mode]) /
          (ANGULAR_SCALE * system.structuralFrequencies[mode]);
      }
      return displacement;
    },
    getPressure() {
      // The compact free-motion readout uses the conservative derivatives U̇=V Ay
      // D̈=M A²y and r̂r̂:Q⃛ = Q A³y, with the direct contact term and propagation delay omitted.
      multiplyMatrix(skew, state, slopes[0]);
      multiplyMatrix(skew, slopes[0], slopes[1]);
      multiplyMatrix(skew, slopes[1], slopes[2]);
      return (
        (AIR_AT_20_CELSIUS.density / (4 * Math.PI * distance)) *
        (computeDot(volume, slopes[0]) +
          computeDot(moment, slopes[1]) / AIR_AT_20_CELSIUS.soundSpeed +
          computeDot(quadrupole, slopes[2]) / (2 * AIR_AT_20_CELSIUS.soundSpeed ** 2))
      );
    },
    getEnergy: () => computeDot(state, state) / 2,
    getWork: () => work
  };
}

test('balances injected work and conserves undamped energy over two seconds', () => {
  const fixture = createFixture(0);
  const voice = new CoupledModalVoice(fixture.system, fixture.parts, {sampleRate: SAMPLE_RATE});
  const reference = createReference(fixture, STRIKE.force, STRIKE.duration);
  const audio = new Float32Array(128);
  const pulseFrames = Math.ceil(STRIKE.duration * SAMPLE_RATE);
  voice.excite(STRIKE);
  voice.renderBlock(audio, 0, pulseFrames);
  for (let frame = 0; frame < pulseFrames; frame++) {
    reference.stepAudioSample();
  }
  const energy = voice.computeTotalEnergy();
  const work = reference.getWork();
  const workError = Math.abs(energy / work - 1);
  expect(work).toBeGreaterThan(0);
  expect(Math.abs(reference.getEnergy() / work - 1)).toBeLessThan(1e-7);
  expect(workError).toBeLessThan(0.05);
  let drift = 0;
  for (let frame = 0; frame < 2 * SAMPLE_RATE; frame += audio.length) {
    voice.renderBlock(audio, 0, audio.length);
    drift = Math.max(drift, Math.abs(voice.computeTotalEnergy() / energy - 1));
  }
  expect(drift).toBeLessThan(1e-9);
  console.log('Undamped energy', {energy, work, workError, drift});
});

test('decays monotonically and matches full damped state-space RK4 over 50 ms', () => {
  const fixture = createFixture(0.004);
  const {system, parts} = fixture;
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE, listener: LISTENER});
  const sampler = createCoupledSurfaceVelocitySampler(system, parts);
  const reference = createReference(fixture, STRIKE.force, STRIKE.duration);
  const audio = new Float32Array(Math.round(0.05 * SAMPLE_RATE));
  const surface = new Float32Array(sampler.sampleCount);
  let pressureError = 0;
  let pressureNorm = 0;
  let velocityError = 0;
  let velocityNorm = 0;
  let displacementError = 0;
  let displacementNorm = 0;
  const pulseFrames = Math.ceil(STRIKE.duration * SAMPLE_RATE);
  let energy = 0;
  let maximumRelativeIncrease = 0;
  voice.excite(STRIKE);
  for (let frame = 0; frame < audio.length; frame++) {
    voice.renderBlock(audio, frame, 1);
    if (frame + 1 >= pulseFrames) {
      const nextEnergy = voice.computeTotalEnergy();
      if (energy > 0) {
        maximumRelativeIncrease = Math.max(maximumRelativeIncrease, nextEnergy / energy - 1);
      }
      energy = nextEnergy;
    }
    sampler.writeNormalVelocities(voice, surface, 0);
    reference.stepAudioSample();
    const velocity = reference.getProbeVelocity();
    velocityError += (velocity - surface[reference.probeSample]) ** 2;
    velocityNorm += velocity ** 2;
    sampler.writeSurfaceDisplacements(voice, surface, 0);
    const displacement = reference.getProbeDisplacement();
    displacementError += (displacement - surface[reference.probeSample]) ** 2;
    displacementNorm += displacement ** 2;
    const pressure = reference.getPressure();
    pressureError += (pressure - audio[frame]) ** 2;
    pressureNorm += pressure ** 2;
  }
  const block = new Float32Array(128);
  for (let frame = 0; frame < SAMPLE_RATE; frame += block.length) {
    voice.renderBlock(block, 0, block.length);
    const nextEnergy = voice.computeTotalEnergy();
    maximumRelativeIncrease = Math.max(maximumRelativeIncrease, nextEnergy / energy - 1);
    energy = nextEnergy;
  }
  const errors = {
    pressure: Math.sqrt(pressureError / pressureNorm),
    velocity: Math.sqrt(velocityError / velocityNorm),
    displacement: Math.sqrt(displacementError / displacementNorm)
  };
  console.log('Damped RK4 relative L2 errors', errors, {maximumRelativeIncrease});
  for (const error of Object.values(errors)) {
    expect(error).toBeLessThan(0.02);
  }
  expect(maximumRelativeIncrease).toBeLessThanOrEqual(1e-12);
});

function computeSpectrum(voice: CoupledModalVoice, strike: ExcitationEvent): Float64Array {
  voice.reset();
  const frameCount = 65536;
  const signal = renderOffline(voice, [strike], frameCount / SAMPLE_RATE, SAMPLE_RATE);
  const windowed = signal.map(
    (value, frame) => value * 0.5 * (1 - Math.cos((ANGULAR_SCALE * frame) / frameCount))
  );
  const plan = createRealFourierTransformPlan(frameCount);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, windowed, real, imaginary);
  return Float64Array.from(real, (value, bin) => Math.hypot(value, imaginary[bin]));
}

function findPeak(spectrum: Float64Array, lowerHz: number, upperHz: number) {
  const binWidth = SAMPLE_RATE / (2 * (spectrum.length - 1));
  let peak = Math.max(1, Math.ceil(lowerHz / binWidth));
  for (let bin = peak + 1; bin <= Math.floor(upperHz / binWidth); bin++) {
    if (spectrum[bin] > spectrum[peak]) {
      peak = bin;
    }
  }
  const left = Math.log(spectrum[peak - 1]);
  const center = Math.log(spectrum[peak]);
  const right = Math.log(spectrum[peak + 1]);
  return {
    frequency: binWidth * (peak + (0.5 * (left - right)) / (left - 2 * center + right)),
    magnitude: spectrum[peak]
  };
}

function findDominantStructuralMode(system: CoupledModalSystem, structuralModes: number[]) {
  let best = -1;
  for (let mode = 0; mode < system.modeCount; mode++) {
    if (
      structuralModes.includes(system.dominantUncoupledModes[mode]) &&
      (best < 0 || system.structuralEnergyFractions[mode] > system.structuralEnergyFractions[best])
    ) {
      best = mode;
    }
  }
  expect(best).toBeGreaterThanOrEqual(0);
  return best;
}

test('renders the coupled radial pitch and reveals the diametral pair with an off-centre strike', () => {
  const {system, parts} = createFixture(0.002);
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE, listener: LISTENER});
  const radial = system.frequencies[findDominantStructuralMode(system, [0])];
  const diametral = system.frequencies[findDominantStructuralMode(system, [1, 2])];
  const center = computeSpectrum(voice, STRIKE);
  const offCenter = computeSpectrum(voice, {
    ...STRIKE,
    position: [(RADIUS * 2) / 3, 0, DEPTH],
    vertexIndex: undefined
  });
  const radialPeak = findPeak(center, 20, 4000);
  const offPeak = findPeak(offCenter, diametral * 0.98, diametral * 1.02);
  const centerDiametral = findPeak(center, diametral * 0.98, diametral * 1.02);
  const radialError = Math.abs(1200 * Math.log2(radialPeak.frequency / radial));
  const diametralError = Math.abs(1200 * Math.log2(offPeak.frequency / diametral));
  console.log('Listener pitch', {
    radial,
    radialPeak,
    radialError,
    diametral,
    offPeak,
    diametralError
  });
  expect(radialError).toBeLessThan(5);
  expect(diametralError).toBeLessThan(5);
  expect(offPeak.magnitude / centerDiametral.magnitude).toBeGreaterThan(10);
});

test('projects quadrature volume flow, interaction displacements and regularly timed transferable frames', () => {
  const {system, parts, part, radiatingSurfaces} = createFixture(0);
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE});
  const selection = {radiatingOnly: true, radiatingSurfaces};
  const sampler = createCoupledSurfaceVelocitySampler(system, parts, selection);
  expect(sampler.sampleCount).toBe(part.upperSampleCount);
  const layout = voice.enableInteractionState();
  voice.excite(STRIKE);
  voice.renderBlock(new Float32Array(64), 0, 64);
  const amplitudes = new Float64Array(2 * system.modeCount);
  voice.getCoupledModeStates(amplitudes);
  const modal = new Float32Array(system.modeCount);
  voice.getModalAmplitudes(modal);
  expect(modal).toEqual(Float32Array.from(amplitudes.filter((_, index) => index % 2 === 0)));
  const velocity = new Float32Array(sampler.sampleCount + 2).fill(1);
  sampler.writeNormalVelocities(voice, velocity, 1);
  expect(velocity[0]).toBe(1);
  expect(velocity[velocity.length - 1]).toBe(1);
  // Plumbing regression for the shared structural quadrature and listener functional.
  const flow = sampler.areas.reduce((sum, area, sample) => sum + area * velocity[sample + 1], 0);
  const monopole = computeDot(system.radiation.volumeVelocities, amplitudes);
  const volumeError = Math.abs(flow / monopole - 1);
  expect(volumeError).toBeLessThan(1e-6);

  const interaction = new Float32Array(layout.frameLength);
  voice.writeInteractionState(interaction, 0);
  const coordinates = new Float32Array(system.structuralModeCount);
  voice.getStructuralModalCoordinates(coordinates);
  expect(interaction.slice(layout.displacementOffset, layout.velocityOffset)).toEqual(coordinates);
  expect(interaction[INTERACTION_FIELD.CONTACT]).toBe(0);
  expect(interaction[INTERACTION_FIELD.CONTACT_FRACTION]).toBeCloseTo(
    (STRIKE.duration * SAMPLE_RATE) / 64,
    7
  );
  expect(interaction[INTERACTION_FIELD.PEAK_NORMAL_FORCE]).toBe(STRIKE.force);

  voice.reset();
  const duration = 0.0251;
  const frameRate = 713;
  const delayed = {...STRIKE, time: 0.003};
  const captured = captureCoupledSurfaceVelocities(voice, [delayed], {
    duration,
    frameRate,
    ...selection
  });
  expect(captured.frameCount).toBe(Math.ceil(duration * frameRate));
  expect(captured.startTime).toBe(0);
  expect(captured.frameRate).toBe(frameRate);
  expect(
    captured.normalVelocities.slice(0, sampler.sampleCount * 3).every(value => value === 0)
  ).toBe(true);
  const row = 4;
  const exactAudioFrame = (row * SAMPLE_RATE) / frameRate;
  const wholeSamples = Math.floor(exactAudioFrame);
  const blend = exactAudioFrame - wholeSamples;
  const next = new Float32Array(sampler.sampleCount);
  voice.reset();
  renderOffline(voice, [delayed], wholeSamples / SAMPLE_RATE, SAMPLE_RATE);
  sampler.writeNormalVelocities(voice, velocity, 1);
  voice.renderBlock(new Float32Array(1), 0, 1);
  sampler.writeNormalVelocities(voice, next, 0);
  for (let sample = 0; sample < sampler.sampleCount; sample++) {
    expect(captured.normalVelocities[row * sampler.sampleCount + sample]).toBeCloseTo(
      velocity[sample + 1] * (1 - blend) + next[sample] * blend,
      7
    );
  }
  expect(structuredClone(captured)).toEqual(captured);
  const defaultCapture = captureCoupledSurfaceVelocities(voice, [], {duration: 0});
  expect(defaultCapture.frameRate).toBe(SAMPLE_RATE / 128);
  expect(defaultCapture.frameCount).toBe(0);
  console.log('Surface flow', {flow, monopole, volumeError, frameCount: captured.frameCount});
});

test('uses Hertz reduced point mass for velocity strikes and rejects modes at the cutoff', () => {
  const fixture = createFixture(0);
  const {part, parts, system} = fixture;
  const velocity = 0.6;
  const mallet = MALLETS['felt-timpani'];
  const inversePointMass = part.modal.modeShapes
    .subarray(0, part.modal.modeCount)
    .reduce((sum, value) => sum + value ** 2, 0);
  const contact = computeHertzianContact({
    mallet: {...mallet, mass: 1 / (1 / mallet.mass + inversePointMass)},
    surfaceYoungsModulus: Infinity,
    surfacePoissonRatio: 0,
    impactVelocity: velocity
  });
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE, mallet});
  const samples = new Float32Array(Math.ceil(contact.contactDuration * SAMPLE_RATE));
  voice.excite({...STRIKE, force: undefined, duration: undefined, velocity});
  voice.renderBlock(samples, 0, samples.length);
  const reference = createReference(fixture, contact.peakForce, contact.contactDuration);
  for (let frame = 0; frame < samples.length; frame++) {
    reference.stepAudioSample();
  }
  const hertzError = Math.abs(voice.computeTotalEnergy() / reference.getWork() - 1);
  expect(hertzError).toBeLessThan(0.05);

  const cutoffVoice = new CoupledModalVoice(system, parts, {
    sampleRate: system.frequencies[0] / 0.45
  });
  const silent = new Float32Array(128).fill(1);
  cutoffVoice.excite(STRIKE);
  cutoffVoice.renderBlock(silent, 0, silent.length);
  expect(silent.every(value => value === 1)).toBe(true);
  expect(cutoffVoice.computeTotalEnergy()).toBe(0);
  console.log('Hertz pulse', {
    duration: contact.contactDuration,
    peakForce: contact.peakForce,
    hertzError
  });
});

test('renders 60 coupled modes at 48 kHz much faster than real time', () => {
  const {system, parts} = createFixture(0, 55);
  expect(system.modeCount).toBe(60);
  const voice = new CoupledModalVoice(system, parts, {sampleRate: SAMPLE_RATE});
  const block = new Float32Array(128);
  voice.excite(STRIKE);
  for (let tick = 0; tick < 40; tick++) {
    voice.renderBlock(block, 0, block.length);
  }
  const start = cpuUsage();
  const blockCount = 3000;
  for (let tick = 0; tick < blockCount; tick++) {
    voice.renderBlock(block, 0, block.length);
  }
  const elapsed = cpuUsage(start);
  const cpuSeconds = (elapsed.user + elapsed.system) / 1e6;
  const audioSeconds = (blockCount * block.length) / SAMPLE_RATE;
  const speed = audioSeconds / cpuSeconds;
  console.log('48 kHz, 60-mode throughput', {
    audioSeconds,
    cpuSeconds,
    audioSecondsPerCpuSecond: speed
  });
  expect(speed).toBeGreaterThan(5);
  expect(voice.computeTotalEnergy()).toBeGreaterThan(0);
});

test('routes local and spatial strikes to distinct parts and superposes overlapping pulses', () => {
  const {part} = createFixture(0);
  const translate = (value: number, index: number) => (index % 3 === 0 ? value + 1 : value);
  const second = {
    ...part,
    modal: {...part.modal, vertexPositions: part.modal.vertexPositions.map(translate)},
    surface: {...part.surface, positions: part.surface.positions.map(translate)}
  };
  const parts = [part, second];
  const system = createCoupledModalSystem({parts, fluids: [], interfaces: []});
  const options = {sampleRate: SAMPLE_RATE, listener: LISTENER, partIndex: 1};
  const voice = new CoupledModalVoice(system, parts, options);
  // A measured peak and duration define the whole pulse even without an approach velocity.
  const first = {...STRIKE, partIndex: 0, velocity: 0, duration: 0.25 / SAMPLE_RATE};
  const spatial = {...STRIKE, position: [1, 0, DEPTH] as const, vertexIndex: undefined};
  const duration = 0.01;
  const firstAudio = renderOffline(voice, [first], duration, SAMPLE_RATE);
  const coordinates = new Float64Array(system.structuralModeCount);
  voice.getStructuralModalCoordinates(coordinates);
  const firstCount = part.modal.modeCount;
  expect(coordinates.subarray(0, firstCount).some(value => value !== 0)).toBe(true);
  expect(coordinates.subarray(firstCount).every(value => Math.abs(value) < 1e-12)).toBe(true);

  voice.reset();
  const spatialAudio = renderOffline(voice, [spatial], duration, SAMPLE_RATE);
  voice.reset();
  const indexedAudio = renderOffline(voice, [STRIKE], duration, SAMPLE_RATE);
  expect(indexedAudio).toEqual(spatialAudio);
  voice.getStructuralModalCoordinates(coordinates);
  expect(coordinates.subarray(firstCount).some(value => value !== 0)).toBe(true);
  expect(coordinates.subarray(0, firstCount).every(value => Math.abs(value) < 1e-12)).toBe(true);

  const doubled = new CoupledModalVoice(system, parts, {...options, outputGain: 2});
  const combined = renderOffline(doubled, [first, spatial], duration, SAMPLE_RATE);
  let difference = 0;
  let norm = 0;
  for (let frame = 0; frame < combined.length; frame++) {
    const expected = 2 * (firstAudio[frame] + spatialAudio[frame]);
    difference += (combined[frame] - expected) ** 2;
    norm += expected ** 2;
  }
  const superpositionError = Math.sqrt(difference / norm);
  expect(superpositionError).toBeLessThan(1e-6);
  const sampler = createCoupledSurfaceVelocitySampler(system, parts, {partIndices: [1]});
  expect(sampler.positions).toEqual(Float32Array.from(second.surface.positions));
  console.log('Multipart strike and gain superposition relative L2 error', superpositionError);
});
