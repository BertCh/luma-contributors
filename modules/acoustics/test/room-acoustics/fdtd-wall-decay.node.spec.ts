// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeImageSources,
  getShoeboxFaceAdmittances,
  type RoomGeometry
} from '@luma-contributors/acoustics/room-acoustics';
import {expect, test} from 'vitest';
import {WaveEquation3DSimulator} from '../../src/wave-simulation/wave-equation-3d-cpu';
import {getStableTimeStep3D} from '../../src/wave-simulation/wave-equation-3d-grid';

const SPEED_OF_SOUND = 343;

function fitDecay(samples: readonly number[], interval: number): number {
  const peak = Math.max(...samples);
  let count = 0;
  let timeSum = 0;
  let levelSum = 0;
  let timeSquared = 0;
  let timeLevel = 0;
  for (const [index, power] of samples.entries()) {
    const level = 10 * Math.log10(power / peak);
    if (level > -5 || level < -25) continue;
    const time = index * interval;
    count++;
    timeSum += time;
    levelSum += level;
    timeSquared += time * time;
    timeLevel += time * level;
  }
  return (-60 * (count * timeSquared - timeSum ** 2)) / (count * timeLevel - timeSum * levelSum);
}

test.each([0.1, 0.3])('measures the finite-box low-frequency T20 at absorption %f', absorption => {
  // 0.1 m cells resolve the initial modes (80–215 Hz) with at least 15 cells per
  // wavelength. Average pressure energy over 27 receivers and 20 ms blocks.
  const cellSize = 0.1;
  const cellCountX = 51;
  const cellCountY = 43;
  const cellCountZ = 37;
  const width = cellCountX * cellSize;
  const depth = cellCountY * cellSize;
  const height = cellCountZ * cellSize;
  const material = {
    name: 'Uniform',
    absorption: [absorption, absorption, absorption, absorption, absorption, absorption] as const
  };
  const room: RoomGeometry = {
    kind: 'shoebox',
    width,
    depth,
    height,
    surfaces: {
      left: material,
      right: material,
      front: material,
      back: material,
      floor: material,
      ceiling: material
    }
  };
  const timeStep = getStableTimeStep3D(cellSize, SPEED_OF_SOUND, 0.95);
  const grid = {
    cellSize,
    cellCountX,
    cellCountY,
    cellCountZ,
    waveSpeed: SPEED_OF_SOUND,
    timeStep,
    origin: [0.05, 0.05, 0.05] as const
  };
  const initial = new Float32Array(cellCountX * cellCountY * cellCountZ);
  const modes: (readonly [number, number, number])[] = [];
  const receivers = [0.19, 0.45, 0.77].flatMap(x =>
    [0.17, 0.46, 0.8].flatMap(y =>
      [0.2, 0.41, 0.73].map(z => [x * width, y * depth, z * height] as const)
    )
  );
  let state = 529;
  for (let modeX = 0; modeX <= 7; modeX++) {
    for (let modeY = 0; modeY <= 6; modeY++) {
      for (let modeZ = 0; modeZ <= 5; modeZ++) {
        const frequency =
          (SPEED_OF_SOUND / 2) * Math.hypot(modeX / width, modeY / depth, modeZ / height);
        if (frequency < 80 || frequency > 215) continue;
        modes.push([modeX, modeY, modeZ]);
        state = Math.imul(16807, state) >>> 0;
        const sign = state < 2 ** 31 ? -1 : 1;
        for (let z = 0; z < cellCountZ; z++) {
          for (let y = 0; y < cellCountY; y++) {
            const amplitude =
              sign *
              Math.cos((Math.PI * modeZ * (z + 0.5)) / cellCountZ) *
              Math.cos((Math.PI * modeY * (y + 0.5)) / cellCountY);
            for (let x = 0; x < cellCountX; x++) {
              initial[x + cellCountX * (y + cellCountY * z)] +=
                amplitude * Math.cos((Math.PI * modeX * (x + 0.5)) / cellCountX);
            }
          }
        }
      }
    }
  }
  // For pressure initially at rest the undamped constant pressure mode is fixed
  // by the wall-area-weighted initial pressure. Remove its projection so the
  // receiver energies contain only decaying modes.
  let wallPressure = 0;
  let wallCount = 0;
  for (let z = 0; z < cellCountZ; z++) {
    for (let y = 0; y < cellCountY; y++) {
      for (let x = 0; x < cellCountX; x++) {
        const faces =
          Number(x === 0 || x === cellCountX - 1) +
          Number(y === 0 || y === cellCountY - 1) +
          Number(z === 0 || z === cellCountZ - 1);
        wallPressure += faces * initial[x + cellCountX * (y + cellCountY * z)];
        wallCount += faces;
      }
    }
  }
  for (let index = 0; index < initial.length; index++) initial[index] -= wallPressure / wallCount;
  const duration = absorption < 0.2 ? 0.8 : 0.42;
  const stepsPerBlock = 5 * Math.round(0.02 / (5 * timeStep));
  const measure = (normalIncidence: boolean) => {
    const wave = new WaveEquation3DSimulator({
      grid,
      faceAdmittances: getShoeboxFaceAdmittances(
        room,
        0,
        normalIncidence ? 'normal-incidence' : undefined
      ),
      initialState: {current: initial, previous: initial}
    });
    const groupPowers: number[][] = [[], [], []];
    const powers: number[] = [];
    for (let step = 0; step < Math.ceil(duration / timeStep / stepsPerBlock); step++) {
      const energies = [0, 0, 0];
      for (let offset = 0; offset < stepsPerBlock; offset += 5) {
        wave.step(5);
        for (let index = 0; index < receivers.length; index++) {
          energies[index % 3] += wave.samplePosition(receivers[index]) ** 2;
        }
      }
      powers.push(energies.reduce((sum, energy) => sum + energy, 0));
      for (const [group, energy] of energies.entries()) groupPowers[group].push(energy);
    }
    return {
      decay: fitDecay(powers, stepsPerBlock * timeStep),
      groups: groupPowers.map(power => fitDecay(power, stepsPerBlock * timeStep)),
      count: powers.length
    };
  };
  const volume = width * depth * height;
  const surfaceArea = 2 * (width * depth + width * height + depth * height);
  const scale = (24 * Math.LN10 * volume) / (SPEED_OF_SOUND * surfaceArea);
  const sabine = scale / absorption;
  const eyring = scale / -Math.log1p(-absorption);
  const defaultMapping = measure(false);
  const normalIncidence = measure(true);
  const images = computeImageSources({
    room,
    sourcePosition: [1.1, 1.2, 1.3],
    listenerPosition: [3.1, 2.3, 1.7],
    sampleRate: 8000,
    duration,
    maximumReflectionOrder: Math.ceil(((duration * SPEED_OF_SOUND) / height) * Math.sqrt(3)) + 3
  });
  const powers = Array<number>(Math.ceil(duration / 0.02)).fill(0);
  for (const image of images) {
    if (image.order > 0)
      powers[Math.floor(image.delay / 0.02)] += (image.bandGains[0] / image.distance) ** 2;
  }
  const imageSources = fitDecay(powers, 0.02);
  // First-order perturbation of the independently separable rigid-room cosine modes.
  // Time-averaged pressure energy at a face pair divided by volume energy is 4/L
  // for a standing mode and 2/L for a mode constant on that axis. The impedance
  // flux gives decay rate cβ times the sum of these three ratios.
  const [admittance] = getShoeboxFaceAdmittances(room);
  const dimensions = [width, depth, height];
  const modalDecays = modes.map(mode => {
    const rate =
      SPEED_OF_SOUND *
      admittance *
      mode.reduce((sum, order, axis) => sum + (order === 0 ? 2 : 4) / dimensions[axis], 0);
    const weight = receivers.reduce(
      (sum, receiver) =>
        sum +
        mode.reduce(
          (product, order, axis) =>
            product * Math.cos((Math.PI * order * receiver[axis]) / dimensions[axis]) ** 2,
          1
        ),
      0
    );
    return {rate, weight};
  });
  const interval = stepsPerBlock * timeStep;
  const modalPowers = Array.from({length: defaultMapping.count}, (_, sample) =>
    modalDecays.reduce(
      (sum, {rate, weight}) => sum + weight * Math.exp(-rate * (sample + 0.5) * interval),
      0
    )
  );
  const modal = fitDecay(modalPowers, interval);
  console.info('Finite-room T20 extrapolated to T60 (s)', {
    absorption,
    defaultMapping,
    normalIncidence,
    sabine,
    eyring,
    imageSources,
    modal
  });
  // The receiver groups vary by up to 11%, while the pooled fit differs from the
  // modal prediction by up to 1.3%. An 8% ensemble budget covers modal interference
  // and rejects both normal-incidence cases and both diffuse formulas at α = 0.1.
  expect(Math.abs(defaultMapping.decay / modal - 1)).toBeLessThan(0.08);
  expect(defaultMapping.decay / normalIncidence.decay).toBeGreaterThan(1.4);
}, 30000);
