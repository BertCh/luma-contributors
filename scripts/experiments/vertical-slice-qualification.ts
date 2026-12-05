// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUVerticalSliceModel} from '../../modules/analysis/src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {PARTICLE} from '../../modules/analysis/src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {WAVE_GRAVITY} from '../../modules/analysis/src/raster-analysis/wave-refraction/wave-dispersion';
import {makeFlume} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/slice-fixtures';

import {gauge} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/inlet-fixture';
export {
  measureBeachRest,
  measureRecompression
} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/slice-fixtures';
export {measureBoundary} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/inlet-fixture';

// Same still-water shoreline and slope as the nonbreaking long flume. Short
// domain for local residuals: one-step cohorts are outside side-wall stencils.
export function measureWedge(
  cellSize: number,
  particlesPerAxis: 2 | 4,
  volumeHistory: 'retain' | 'reset',
  control: string
) {
  const slope = control === 'flat' ? 0 : 1 / 19.85;
  const shore = 7;
  const props = makeFlume(9, 1, cellSize, 0.5);
  props.particlesPerAxis = particlesPerAxis;
  props.volumeHistory = volumeHistory;
  for (let i = 0; i < props.bedElevation.length; i++)
    props.bedElevation[i] = slope === 0 ? 0.5 - cellSize / 4 : 0.5 + (i * cellSize - shore) * slope;
  if (control === 'half-step')
    props.timeStep = (0.2 * cellSize) / (props.soundSpeed + props.speedBudget);
  if (control === 'shifted') {
    props.floorElevation = -cellSize / 2;
    props.rows++;
  }
  const model = new CPUVerticalSliceModel(props);
  const {data, count} = model.particles;
  const groups = new Int8Array(count).fill(-1);
  const initial = data.slice(0, count * PARTICLE.stride);
  for (let i = 0; i < count; i++) {
    const start = i * PARTICLE.stride;
    const x = data[start + PARTICLE.x];
    if (x > 2 * cellSize && x < 9 - 2 * cellSize) {
      const cells = slope === 0 ? 0.25 : ((shore - x) * slope) / cellSize;
      groups[i] = cells < 0.5 ? 0 : cells < 1 ? 1 : cells < 2 ? 2 : 3;
    }
    if (control === 'no-pressure') data[start + PARTICLE.volumeRatio] = 1;
  }
  const frames = [];
  const times = control === 'no-pressure' ? [model.timeStep] : [model.timeStep, 0.5, 2, 4, 8];
  for (const time of times) {
    model.advance(Math.round((time - model.time) / model.timeStep));
    const bands = Array.from({length: 4}, () => ({
      count: 0,
      meanTangent: 0,
      rmsTangent: 0,
      meanMotion: 0
    }));
    let front = -Infinity;
    let maxRatio = 0;
    for (let i = 0; i < count; i++) {
      const start = i * PARTICLE.stride;
      front = Math.max(front, data[start + PARTICLE.x]);
      maxRatio = Math.max(maxRatio, data[start + PARTICLE.volumeRatio]);
      if (groups[i] < 0) continue;
      const b = bands[groups[i]];
      const tangent =
        (data[start + PARTICLE.velocityX] + slope * data[start + PARTICLE.velocityZ]) /
        Math.hypot(1, slope);
      b.count++;
      b.meanTangent += tangent;
      b.rmsTangent += tangent * tangent;
      b.meanMotion += data[start + PARTICLE.x] - initial[start + PARTICLE.x];
    }
    for (const b of bands)
      if (b.count) {
        b.meanTangent /= b.count;
        b.rmsTangent = Math.sqrt(b.rmsTangent / b.count);
        b.meanMotion /= b.count;
      }
    frames.push({
      time: model.time,
      bands,
      front,
      maxRatio,
      frontBedElevation: (front - shore) * slope
    });
  }
  return {
    cellSize,
    particlesPerAxis,
    volumeHistory,
    control,
    slope,
    normalization: (WAVE_GRAVITY * slope) / Math.hypot(1, slope),
    frames
  };
}

// Native field units: three finite-amplitude cycles, ramped over the first.
// Linear dispersion specifies the source period; nonlinear wave accuracy is unqualified.
export function measurePeriodic(mode: 'velocity' | 'characteristic' = 'velocity') {
  const depth = 2,
    height = 1,
    wavelength = 100,
    cellSize = 0.1;
  const props = makeFlume(50, 5, cellSize, depth);
  const waveNumber = (2 * Math.PI) / wavelength;
  const frequency = Math.sqrt(WAVE_GRAVITY * waveNumber * Math.tanh(waveNumber * depth));
  const period = (2 * Math.PI) / frequency;
  props.waveNumber = waveNumber;
  props.speedBudget = 10;
  props.soundSpeed = 44;
  props.bedElevation = props.bedElevation.map((_, i) => Math.max(0, (i * cellSize - 10) / 15));
  props.openOutlet = true;
  const surface = Float64Array.from(
    {length: 601},
    (_, i) =>
      (height / 2) *
      Math.sin((2 * Math.PI * i) / 200) *
      Math.sin((Math.PI / 2) * Math.min(1, i / 200)) ** 2
  );
  props.inlet = {
    mode,
    sampleSeconds: period / 200,
    surfaceElevation: surface,
    meanVelocity: surface.map(v => ((frequency / waveNumber) * v) / depth)
  };
  const model = new CPUVerticalSliceModel(props);
  const count = model.particles.count;
  const cycles = [];
  let failure: string | undefined;
  for (let cycle = 0; cycle < 3 && !failure; cycle++) {
    let minimum = Infinity,
      maximum = -Infinity;
    for (let frame = 1; frame <= 100; frame++) {
      try {
        model.advance(Math.round(((cycle + frame / 100) * period - model.time) / model.timeStep));
      } catch (error) {
        failure = String(error);
        break;
      }
      const level = gauge(model, cellSize, 5, depth);
      minimum = Math.min(minimum, level);
      maximum = Math.max(maximum, level);
    }
    cycles.push({
      cycle: cycle + 1,
      minimum,
      maximum,
      gaugeHeight: maximum - minimum,
      endTime: model.time
    });
  }
  return {
    depth,
    height,
    wavelength,
    mode,
    cellSize,
    period,
    cycles,
    count,
    step: model.timeStep,
    seaSeconds: model.time,
    failure
  };
}

export function measureOutfall() {
  const results = [];
  for (const openOutlet of [false, true]) {
    const props = makeFlume(6, 1, 0.1, 0.5);
    props.openOutlet = openOutlet;
    const model = new CPUVerticalSliceModel(props);
    const initialMass = model.particles.data.reduce(
      (sum, value, index) => sum + (index % PARTICLE.stride === PARTICLE.mass ? value : 0),
      0
    );
    model.advance(Math.round(1 / model.timeStep));
    results.push({
      openOutlet,
      time: model.time,
      removedFraction: model.budget.removedMass / initialMass,
      gaugeElevation: gauge(model, props.cellSize, 5.5, 0.5)
    });
  }
  return results;
}

// Empirical 20 Hz error envelope of the unforced contact line. Record both
// the leading material point and any actual particle coincidence with the bed.
export function measureShoreEnvelope(cellSize: number) {
  const shore = 7,
    slope = 1 / 19.85;
  const props = makeFlume(9, 1, cellSize, 0.5);
  props.bedElevation = props.bedElevation.map(
    (_, column) => 0.5 + (column * cellSize - shore) * slope
  );
  const model = new CPUVerticalSliceModel(props);
  let minimum = Infinity,
    maximum = -Infinity,
    peakPinnedFraction = 0;
  const checkpoints = [];
  const {data, count} = model.particles;
  for (let frame = 0; frame <= 800; frame++) {
    model.advance(Math.round((frame / 20 - model.time) / model.timeStep));
    let front = 0,
      nearShore = 0,
      pinned = 0;
    for (let particle = 0; particle < count; particle++) {
      const start = particle * PARTICLE.stride;
      const x = data[start + PARTICLE.x];
      front = Math.max(front, x);
      if (x < shore - (2 * cellSize) / slope) continue;
      nearShore++;
      if (data[start + PARTICLE.z] - 0.5 - (x - shore) * slope < 1e-9 * cellSize) pinned++;
    }
    const elevation = (front - shore) * slope;
    minimum = Math.min(minimum, elevation);
    maximum = Math.max(maximum, elevation);
    peakPinnedFraction = Math.max(peakPinnedFraction, pinned / Math.max(1, nearShore));
    if (frame % 80 === 0)
      checkpoints.push({time: model.time, elevation, minimum, maximum, peakPinnedFraction});
  }
  return {cellSize, count, minimum, maximum, peakPinnedFraction, checkpoints};
}
