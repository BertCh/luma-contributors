// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  CPUVerticalSliceModel,
  getSlicePressure
} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  type VerticalSliceProps
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';

import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';

export function makeFlume(width = 4, height = 2, cellSize = 0.1, depth = 1): VerticalSliceProps {
  const columns = Math.round(width / cellSize);
  return {
    cellSize,
    columns,
    rows: Math.round(height / cellSize),
    floorElevation: 0,
    waterLevel: depth,
    bedElevation: new Float64Array(columns + 1),
    surfaceElevation: new Float64Array(columns + 1),
    meanVelocity: new Float64Array(columns + 1),
    waveNumber: 0,
    soundSpeed: 32,
    speedBudget: 6
  };
}

// SGN solitary travelling wave. At H/d = 0.45 this is an approximate incident
// condition for Euler, not an exact two-dimensional Euler solitary wave.
export function makeSolitaryFlume(
  width: number,
  cellSize: number,
  amplitude: number,
  centre: number,
  toe: number,
  slope: number,
  height = 2,
  depth = 1
) {
  const props = makeFlume(width, height, cellSize, depth);
  // Pin the archived qualification and its one-change controls to their original contact.
  props.bedContact = 'nodal';
  props.volumeHistory = 'reset';
  const inverseWidth = Math.sqrt((3 * amplitude) / (4 * depth ** 2 * (depth + amplitude)));
  const speed = Math.sqrt(WAVE_GRAVITY * (depth + amplitude));
  for (let node = 0; node <= props.columns; node++) {
    const x = node * cellSize;
    const elevation = amplitude / Math.cosh(inverseWidth * (x - centre)) ** 2;
    props.surfaceElevation[node] = elevation;
    props.meanVelocity[node] = (speed * elevation) / (depth + elevation);
    props.bedElevation[node] = Math.max(0, (x - toe) * slope);
  }
  return {props, speed, inverseWidth};
}

export function measureBudget(model: CPUVerticalSliceModel) {
  const {count, data} = model.particles;
  let mass = 0;
  let momentumX = 0;
  let momentumZ = 0;
  for (let row = 0; row < count; row++) {
    const start = row * PARTICLE.stride;
    const particleMass = data[start + PARTICLE.mass];
    mass += particleMass;
    momentumX += particleMass * data[start + PARTICLE.velocityX];
    momentumZ += particleMass * data[start + PARTICLE.velocityZ];
  }
  return {mass, momentumX, momentumZ};
}

export function measureSurface(
  model: CPUVerticalSliceModel,
  columns: number,
  particlesPerAxis = 2
) {
  const surfaceX = new Float64Array(particlesPerAxis * columns).fill(NaN);
  const surfaceZ = new Float64Array(particlesPerAxis * columns).fill(NaN);
  const {count, data} = model.particles;
  for (let row = 0; row < count; row++) {
    const start = row * PARTICLE.stride;
    const column = data[start + PARTICLE.surfaceColumn];
    if (column >= 0) {
      surfaceX[column] = data[start + PARTICLE.x];
      surfaceZ[column] = data[start + PARTICLE.z];
    }
  }
  return {surfaceX, surfaceZ};
}

// Initially uniform material in the interior is given an affine dilation. Then
// reverse the velocity/affine field, retaining the actual J, at the turning
// point. A marker should unload through the opened space before bearing pressure.
export function measureRecompression(volumeHistory?: 'retain' | 'reset') {
  const props = makeFlume(4, 2, 0.1, 0.8);
  props.volumeHistory = volumeHistory;
  const model = new CPUVerticalSliceModel(props);
  const {data, count} = model.particles;
  let selected = 0,
    nearest = Infinity;
  for (let i = 0; i < count; i++) {
    const p = i * PARTICLE.stride;
    const distance = Math.hypot(data[p + PARTICLE.x] - 2, data[p + PARTICLE.z] - 0.65);
    if (distance < nearest) {
      selected = p;
      nearest = distance;
    }
  }
  const spacing = props.cellSize / 2;
  function setFlow(rate: number) {
    for (let i = 0; i < count; i++) {
      const p = i * PARTICLE.stride;
      data[p + PARTICLE.velocityX] = rate * (data[p + PARTICLE.x] - 2);
      data[p + PARTICLE.gradientXX] = rate;
    }
  }
  const trace = [];
  const adjacentColumn = selected + Math.round(props.waterLevel / spacing) * PARTICLE.stride;
  const adjacentLayer = selected + PARTICLE.stride;
  const separation = () => data[adjacentColumn + PARTICLE.x] - data[selected + PARTICLE.x];
  // Independent two-edge area of a material triangle, normalized to its
  // initial value and precompressed hydrostatic J.
  const twiceArea = () =>
    separation() * (data[adjacentLayer + PARTICLE.z] - data[selected + PARTICLE.z]) -
    (data[adjacentLayer + PARTICLE.x] - data[selected + PARTICLE.x]) *
      (data[adjacentColumn + PARTICLE.z] - data[selected + PARTICLE.z]);
  const initialArea = twiceArea();
  const initialRatio = data[selected + PARTICLE.volumeRatio];
  setFlow(0.8);
  for (let step = 0; step <= 32; step++) {
    if (step === 16) setFlow(-0.8);
    const ratio = data[selected + PARTICLE.volumeRatio];
    trace.push({
      step,
      separation: separation() / spacing,
      ratio,
      geometricRatio: (initialRatio * twiceArea()) / initialArea,
      pressure: getSlicePressure(ratio, props.soundSpeed)
    });
    if (step < 32) model.advance(1);
  }
  return {volumeHistory, trace};
}

export function measureBeachRest(
  cellSize: number,
  contact: 'interpolated' | 'nodal',
  history: 'retain' | 'reset'
) {
  const props = makeFlume(31, 2, cellSize, 1);
  props.bedElevation = props.bedElevation.map((_, i) => Math.max(0, (cellSize * i - 12) / 15));
  props.bedContact = contact;
  props.volumeHistory = history;
  const model = new CPUVerticalSliceModel(props);
  const {data, count} = model.particles;
  const initial = data.slice(0, count * PARTICLE.stride);
  model.advance(Math.round(3.75 / model.timeStep));
  const displacement = [];
  let peakSpeed = 0;
  for (let i = 0; i < count; i++) {
    const p = i * PARTICLE.stride;
    if (initial[p + PARTICLE.x] < 13 || initial[p + PARTICLE.x] > 25) continue;
    displacement.push(
      Math.hypot(
        data[p + PARTICLE.x] - initial[p + PARTICLE.x],
        data[p + PARTICLE.z] - initial[p + PARTICLE.z]
      )
    );
    peakSpeed = Math.max(
      peakSpeed,
      Math.hypot(data[p + PARTICLE.velocityX], data[p + PARTICLE.velocityZ])
    );
  }
  displacement.sort((first, second) => first - second);
  return {
    cellSize,
    contact,
    history,
    median: displacement[Math.floor(displacement.length / 2)],
    peakSpeed,
    time: model.time,
    count: displacement.length
  };
}
