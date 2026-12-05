// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUVerticalSliceModel} from '../../modules/analysis/src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {
  PARTICLE,
  WATER_DENSITY,
  type VerticalSliceProps
} from '../../modules/analysis/src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {
  measureExterior,
  splineWeight
} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/exterior-fixture';
export {measureExterior};
import {makeSolitaryFlume} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/slice-fixtures';

// Before breaking, the integral of particle volume in a column gives the depth.
// Use a normalized quadratic spline in x. This does not identify an uppermost
// particle with a mathematical free surface.
function volumeDepth(model: CPUVerticalSliceModel, props: VerticalSliceProps) {
  const depth = new Float64Array(props.columns + 3);
  const {count, data} = model.particles;
  for (let particle = 0; particle < count; particle++) {
    const offset = particle * PARTICLE.stride;
    const coordinate = data[offset + PARTICLE.x] / props.cellSize;
    const left = Math.floor(coordinate - 0.5);
    const fraction = coordinate - left;
    const height =
      (data[offset + PARTICLE.mass] * Math.min(1, data[offset + PARTICLE.volumeRatio])) /
      (WATER_DENSITY * props.cellSize);
    depth[left + 1] += height * 0.5 * (1.5 - fraction) ** 2;
    depth[left + 2] += height * (0.75 - (fraction - 1) ** 2);
    depth[left + 3] += height * 0.5 * (fraction - 0.5) ** 2;
  }
  return depth.subarray(1, props.columns + 2);
}

function fitPulse(
  elevation: Float64Array,
  cellSize: number,
  expectedX: number,
  inverseWidth: number
) {
  const left = Math.max(2, Math.ceil((expectedX - 4) / cellSize));
  const right = Math.min(elevation.length - 3, Math.floor((expectedX + 4) / cellSize));
  let height = -Infinity;
  let signalPower = 0;
  for (let node = left; node <= right; node++) {
    height = Math.max(height, elevation[node]);
    signalPower += elevation[node] ** 2;
  }
  let best = {centre: NaN, amplitude: NaN, relativeL2: Infinity};
  const increment = cellSize / 16;
  for (let shift = -1; shift <= 1; shift += increment) {
    const centre = expectedX + shift;
    let product = 0;
    let shapePower = 0;
    for (let node = left; node <= right; node++) {
      const shape = 1 / Math.cosh(inverseWidth * (node * cellSize - centre)) ** 2;
      product += elevation[node] * shape;
      shapePower += shape * shape;
    }
    const amplitude = product / shapePower;
    const relativeL2 = Math.sqrt(Math.max(0, signalPower - product * amplitude) / signalPower);
    if (relativeL2 < best.relativeL2) best = {centre, amplitude, relativeL2};
  }
  return {height, ...best};
}

// Connected upward crossing of half occupancy at each pre-breaking gauge.
// The comparison against the column volume estimator reveals packing changes.
function gaugeSurface(model: CPUVerticalSliceModel, props: VerticalSliceProps) {
  const cellSize = props.cellSize;
  const spacing = cellSize / 4;
  const firstZ = props.waterLevel - 2 * cellSize;
  const rows = Math.ceil((1.8 - firstZ) / spacing) + 1;
  const columns = props.columns + 3;
  const occupancy = new Float64Array(rows * columns);
  const {count, data} = model.particles;
  for (let particle = 0; particle < count; particle++) {
    const start = particle * PARTICLE.stride;
    const level = (data[start + PARTICLE.z] - firstZ) / spacing;
    if (level < -6 || level >= rows + 6) continue;
    const centre = data[start + PARTICLE.x] / cellSize;
    const left = Math.floor(centre - 0.5);
    const fraction = centre - left;
    const volume =
      (data[start + PARTICLE.mass] * Math.min(1, data[start + PARTICLE.volumeRatio])) /
      (WATER_DENSITY * cellSize ** 2);
    for (
      let row = Math.max(0, Math.ceil(level - 6));
      row <= Math.min(rows - 1, Math.floor(level + 6));
      row++
    ) {
      const weight = volume * splineWeight((row - level) / 4);
      const index = row * columns + left + 1;
      occupancy[index] += weight * splineWeight(fraction);
      occupancy[index + 1] += weight * splineWeight(1 - fraction);
      occupancy[index + 2] += weight * splineWeight(2 - fraction);
    }
  }
  const elevation = new Float64Array(props.columns + 1);
  for (let column = 0; column < elevation.length; column++) {
    let row = 0;
    while (row + 1 < rows && occupancy[(row + 1) * columns + column + 1] >= 0.5) row++;
    const lower = occupancy[row * columns + column + 1];
    const upper = occupancy[(row + 1) * columns + column + 1];
    elevation[column] =
      lower >= 0.5 && upper < 0.5
        ? firstZ + (row + (lower - 0.5) / (lower - upper)) * spacing - props.waterLevel
        : NaN;
  }
  return elevation;
}

export function measureIncident(
  cellSize: number,
  beach: boolean,
  exterior = false,
  bedContact: 'nodal' | 'interpolated' = 'nodal'
) {
  const {props, speed, inverseWidth} = makeSolitaryFlume(
    31,
    cellSize,
    0.45,
    6,
    12,
    beach ? 1 / 15 : 0
  );
  props.bedContact = bedContact;
  const model = new CPUVerticalSliceModel(props);
  const samples = [];
  let elapsed = 0;
  let toePeak = 0;
  let toeTime = 0;
  const arrival = 6 / speed;
  for (let frame = 0; frame <= 150; frame++) {
    const target = Math.round((frame * arrival) / (100 * model.timeStep));
    model.advance(target - elapsed);
    elapsed = target;
    const elevation = exterior ? gaugeSurface(model, props) : volumeDepth(model, props);
    if (!exterior)
      for (let node = 0; node < elevation.length; node++)
        elevation[node] += props.bedElevation[node] - 1;
    const toe = elevation[Math.round(12 / cellSize)];
    if (toe > toePeak) {
      toePeak = toe;
      toeTime = model.time;
    }
    if (frame % 50 === 0)
      samples.push({
        time: model.time,
        ...fitPulse(elevation, cellSize, 6 + model.time * speed, inverseWidth)
      });
  }
  return {
    cellSize,
    beach,
    estimator: exterior ? 'half occupancy' : 'column volume',
    speed,
    toePeak,
    toeTime,
    arrival,
    fittedSpeed: (samples[2].centre - samples[0].centre) / samples[2].time,
    samples
  };
}

// The canonical small-amplitude Synolakis case. A volume threshold 0.01 dx
// defines the connected wet edge; also retain the unfiltered leading particle.
// Save the full initial/peak/recession excursion including the unforced beach.
export function measureRunup(
  bedContact: 'nodal' | 'interpolated',
  forced: boolean,
  volumeHistory: 'retain' | 'reset' = 'reset'
) {
  const slope = 1 / 19.85;
  const amplitude = 0.0185;
  const toe = 60;
  const {props} = makeSolitaryFlume(86, 0.1, forced ? amplitude : 0, 30, toe, slope);
  props.bedContact = bedContact;
  props.volumeHistory = volumeHistory;
  const model = new CPUVerticalSliceModel(props);
  const prediction = 2.831 * Math.sqrt(1 / slope) * amplitude ** 1.25;
  const trace = [];
  let peak = -Infinity;
  let peakTime = 0;
  let peakParticle = -Infinity;
  let elapsed = 0;
  // Long-wave travel from initial crest to shore ~22 s; include drawdown.
  for (let frame = 0; frame <= 160; frame++) {
    const target = Math.round((frame * 0.25) / model.timeStep);
    model.advance(target - elapsed);
    elapsed = target;
    const depth = volumeDepth(model, props);
    const threshold = 0.01 * props.cellSize;
    let node = Math.round(toe / props.cellSize);
    while (node < props.columns && depth[node] >= threshold) node++;
    const x =
      props.cellSize * (node - 1 + (depth[node - 1] - threshold) / (depth[node - 1] - depth[node]));
    const runup = (x - toe) * slope - 1;
    let front = 0;
    const {data, count} = model.particles;
    for (let row = 0; row < count; row++)
      front = Math.max(front, data[row * PARTICLE.stride + PARTICLE.x]);
    peakParticle = Math.max(peakParticle, (front - toe) * slope - 1);
    if (runup > peak) {
      peak = runup;
      peakTime = model.time;
    }
    if (frame % 4 === 0) trace.push(runup);
  }
  return {bedContact, forced, prediction, peak, peakTime, peakParticle, trace, sampleSeconds: 1};
}

// Compare every particle field throughout the first resolved cavity. Using
// s=4 makes the unit conversions exactly representable in binary float64.
export function measureFroude(corrected = false, retained = false) {
  const {props} = makeSolitaryFlume(31, corrected ? 0.05 : 0.1, 0.45, 6, 12, 1 / 15);
  if (corrected) props.bedContact = 'interpolated';
  if (retained) {
    props.volumeHistory = 'retain';
    props.speedBudget = 10;
  }
  const checkpoints = corrected ? 49 : 55;
  const stepsPerCheckpoint = retained ? 210 : corrected ? 190 : 95;
  const lengthScale = 4;
  const timeScale = Math.sqrt(lengthScale);
  const scaledProps = {
    ...props,
    cellSize: props.cellSize * lengthScale,
    waterLevel: props.waterLevel * lengthScale,
    floorElevation: props.floorElevation * lengthScale,
    bedElevation: props.bedElevation.map(v => v * lengthScale),
    surfaceElevation: props.surfaceElevation.map(v => v * lengthScale),
    meanVelocity: props.meanVelocity.map(v => v * timeScale),
    waveNumber: props.waveNumber / lengthScale,
    soundSpeed: props.soundSpeed * timeScale,
    speedBudget: props.speedBudget * timeScale
  };
  const base = new CPUVerticalSliceModel(props);
  const scaled = new CPUVerticalSliceModel(scaledProps);
  if (base.particles.count !== scaled.particles.count) throw new Error('Scaled seed count differs');
  const units = [
    lengthScale,
    lengthScale,
    timeScale,
    timeScale,
    1 / timeScale,
    1 / timeScale,
    1 / timeScale,
    1 / timeScale,
    1,
    lengthScale ** 2,
    1
  ];
  const maxError = units.map(() => 0);
  for (let frame = 0; frame < checkpoints; frame++) {
    base.advance(stepsPerCheckpoint);
    scaled.advance(stepsPerCheckpoint);
    for (let particle = 0; particle < base.particles.count; particle++) {
      for (let field = 0; field < PARTICLE.stride; field++) {
        const index = particle * PARTICLE.stride + field;
        maxError[field] = Math.max(
          maxError[field],
          Math.abs(scaled.particles.data[index] / units[field] - base.particles.data[index])
        );
      }
    }
  }
  return {
    lengthScale,
    timeScale,
    steps: checkpoints * stepsPerCheckpoint,
    checkpoints,
    count: base.particles.count,
    baseTime: base.time,
    scaledTime: scaled.time,
    maxError
  };
}

// Hydrostatic control in the same plunging flume. Count water actually pressed
// onto the oblique bed, away from the toe and the wet/dry tip. Report its
// current volume per horizontal area and the two independent depth estimates.
export function measureBedRest(
  cellSize: number,
  bedContact: 'nodal' | 'interpolated',
  beach: boolean
) {
  const {props} = makeSolitaryFlume(31, cellSize, 0, 6, 12, beach ? 1 / 15 : 0);
  props.bedContact = bedContact;
  const model = new CPUVerticalSliceModel(props);
  const samples = [];
  for (let frame = 0; frame <= 4; frame++) {
    model.advance(Math.round((frame - model.time) / model.timeStep));
    const depth = volumeDepth(model, props);
    const face = gaugeSurface(model, props);
    let pinnedDepth = 0;
    let geometricMean = 0;
    let discrepancySquared = 0;
    let numberOfGauges = 0;
    const {count, data} = model.particles;
    for (let row = 0; row < count; row++) {
      const start = row * PARTICLE.stride;
      const x = data[start + PARTICLE.x];
      if (x < 14 || x >= 22) continue;
      const bed = beach ? (x - 12) / 15 : 0;
      if (data[start + PARTICLE.z] - bed < 0.01 * cellSize)
        pinnedDepth +=
          (data[start + PARTICLE.mass] * Math.min(1, data[start + PARTICLE.volumeRatio])) /
          (8 * WATER_DENSITY);
    }
    for (let node = Math.ceil(14 / cellSize); node < 22 / cellSize; node++) {
      if (!Number.isFinite(face[node])) continue;
      numberOfGauges++;
      geometricMean += face[node];
      discrepancySquared +=
        (depth[node] + props.bedElevation[node] - props.waterLevel - face[node]) ** 2;
    }
    samples.push({
      time: model.time,
      pinnedDepth,
      geometricMean: geometricMean / numberOfGauges,
      depthDiscrepancyRms: Math.sqrt(discrepancySquared / numberOfGauges),
      numberOfGauges
    });
  }
  return {cellSize, bedContact, beach, samples};
}

// Manufactured particle clouds check that a detached packet ahead of a
// monotone face cannot be mistaken for a connected overhang.
export function checkExteriorGauge() {
  const cellSize = 0.05;
  const {props} = makeSolitaryFlume(31, cellSize, 0, 6, 12, 0);
  const spacing = cellSize / 2;
  const results = [];
  for (const overhang of [false, true]) {
    const data = new Float64Array(120 * 40 * PARTICLE.stride);
    let count = 0;
    for (let column = 0; column < 120; column++) {
      const x = 18.5 + (column + 0.5) * spacing;
      for (let row = 0; row < 40; row++) {
        const z = 0.7 + (row + 0.5) * spacing;
        const front = overhang
          ? 20.25 + 0.65 * Math.max(0, Math.min(z, 1.6) - 1.2)
          : 20.7 - 0.6 * (z - 1);
        const body = x < front && z < 1.65;
        const drop = Math.hypot(x - 20.98, z - 1.43) < 0.08;
        if (!body && !drop) continue;
        const start = count++ * PARTICLE.stride;
        data[start + PARTICLE.x] = x;
        data[start + PARTICLE.z] = z;
        data[start + PARTICLE.volumeRatio] = 1;
        data[start + PARTICLE.mass] = spacing ** 2 * WATER_DENSITY;
      }
    }
    results.push(measureExterior({particles: {data, count}}, props, 20));
  }
  const expectedReach = 0.65 * (1.6 - 1.2);
  if (
    !(
      results[0].peakReach < cellSize / 4 &&
      Math.abs(results[1].peakReach - expectedReach) < cellSize
    )
  )
    throw new Error('Exterior gauge missed the manufactured geometry');
  return {cellSize, expectedReach, monotone: results[0], overhang: results[1]};
}

export {measureImpact} from '../../modules/analysis/test/gpu-raster/vertical-slice-waves/impact-fixture';
