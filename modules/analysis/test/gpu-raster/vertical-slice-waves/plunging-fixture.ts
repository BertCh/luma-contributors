// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  PARTICLE,
  type VerticalSliceProps
} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {CPUVerticalSliceModel} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {measureExterior, trackExteriorOnset} from './exterior-fixture';
import {makeSolitaryFlume, measureSurface} from './slice-fixtures';

const TOE = 12;
const SLOPE = 1 / 15;
const AMPLITUDE = 0.45;
const DEPTH = 1;

// A connected, initially ordered material surface must turn back towards sea and
// descend on the same branch. Ignore isolated point swaps and already dry run-up.
function findFolds(
  surfaceX: Float64Array,
  surfaceZ: Float64Array,
  cellSize: number,
  crestX: number
) {
  const folds: {x: number; z: number; reach: number; drop: number}[] = [];
  let tip = 0;
  for (let index = 1; index <= surfaceX.length; index++) {
    if (
      index < surfaceX.length &&
      surfaceX[index] < surfaceX[index - 1] &&
      surfaceZ[index] < surfaceZ[index - 1] &&
      Math.hypot(surfaceX[index] - surfaceX[index - 1], surfaceZ[index] - surfaceZ[index - 1]) <=
        2 * cellSize
    )
      continue;
    const end = index - 1;
    const x = surfaceX[tip];
    const reach = x - surfaceX[end];
    if (
      end - tip >= 3 &&
      x > TOE &&
      x < TOE + DEPTH / SLOPE &&
      x >= crestX - cellSize &&
      x <= crestX + DEPTH &&
      reach >= cellSize &&
      surfaceZ[tip] - surfaceZ[end] >= cellSize
    ) {
      folds.push({x, z: surfaceZ[tip], reach, drop: surfaceZ[tip] - surfaceZ[end]});
    }
    tip = index;
  }
  return folds;
}

type BreakPoint = {x: number; height: number; depth: number; time: number};
type Capture = (model: CPUVerticalSliceModel, x: number) => void;

// Across two vertical lines under the folded branch, find a common particle-free
// interval bounded by water above and below on both lines. Dilate each particle
// by half a cell at all particle densities so the physical test stays fixed.
function measureAirGap(model: CPUVerticalSliceModel, x: number, z: number, cellSize: number) {
  const bottom = (x - TOE) * SLOPE;
  const spacing = cellSize / 8;
  const samples = Math.max(1, Math.ceil((z + cellSize - bottom) / spacing));
  const occupied = [new Uint8Array(samples), new Uint8Array(samples)];
  const radius = cellSize / 2;
  const {count, data} = model.particles;
  for (let particle = 0; particle < count; particle++) {
    const start = particle * PARTICLE.stride;
    for (let line = 0; line < 2; line++) {
      const offset = data[start + PARTICLE.x] - (x - (0.25 + 0.5 * line) * cellSize);
      if (Math.abs(offset) > radius) continue;
      const halfHeight = Math.sqrt(radius ** 2 - offset ** 2);
      const centre = data[start + PARTICLE.z] - bottom;
      const begin = Math.max(0, Math.ceil((centre - halfHeight) / spacing));
      const end = Math.min(samples, Math.floor((centre + halfHeight) / spacing) + 1);
      if (end > begin) occupied[line].fill(1, begin, end);
    }
  }
  const lower = Math.max(...occupied.map(line => line.indexOf(1)));
  const upper = Math.min(...occupied.map(line => line.lastIndexOf(1)));
  let length = 0;
  let maximum = 0;
  for (let row = Math.max(0, lower); row < upper; row++) {
    length = occupied[0][row] || occupied[1][row] ? 0 : length + 1;
    maximum = Math.max(maximum, length);
  }
  return maximum * spacing;
}

type Control = Partial<
  Pick<
    VerticalSliceProps,
    | 'particlesPerAxis'
    | 'soundSpeed'
    | 'timeStep'
    | 'bedContact'
    | 'flipFraction'
    | 'volumeHistory'
    | 'speedBudget'
  >
> & {
  sampleSeconds?: number;
  onSample?: (model: CPUVerticalSliceModel, props: VerticalSliceProps, crestX: number) => void;
  floorOffset?: number;
  windowHeight?: number;
  windowWidth?: number;
  endTime?: number;
  recordFailure?: boolean;
  qualifyExterior?: boolean;
};
export function runPlungingWave(
  cellSize: number,
  capture?: Capture,
  amplitude = AMPLITUDE,
  control: Control = {}
) {
  const {
    sampleSeconds,
    onSample,
    floorOffset = 0,
    windowHeight = 10,
    windowWidth = 31,
    endTime = 8,
    recordFailure = false,
    qualifyExterior = false,
    ...numerics
  } = control;
  const {props} = makeSolitaryFlume(
    windowWidth,
    cellSize,
    amplitude,
    6,
    TOE,
    SLOPE,
    windowHeight,
    DEPTH
  );
  Object.assign(props, numerics);
  props.floorElevation = -floorOffset;
  const relativeAmplitude = amplitude / DEPTH;
  const slopeParameter = amplitude > 0 ? (1.521 * SLOPE) / Math.sqrt(relativeAmplitude) : NaN;
  // Grilli, Svendsen & Subramanya's plane-beach fit, also in Yang et al. (2021), Eq. 9.
  // The height/depth index is reproduced in Pringle et al. (2016), Eq. 33.
  const predictedDepth = (DEPTH * 0.149) / (slopeParameter / relativeAmplitude) ** 0.523;
  const predictedHeight = predictedDepth * 0.841 * Math.exp(6.421 * slopeParameter);
  const predictedX = TOE + (DEPTH - predictedDepth) / SLOPE;
  const model = new CPUVerticalSliceModel(props);
  let largest = 0;
  let materialFold: BreakPoint | undefined;
  const track = trackExteriorOnset();
  let onset: ReturnType<typeof track>;
  let resolvedAir: BreakPoint | undefined;
  let maximumGap = 0;
  let jet: {reach: number; drop: number; gap: number} | undefined;
  let firstMarkerReversal: BreakPoint | undefined;
  let greatestCrest = 0;
  let lastCrestX = 0;
  let toeHeight = 0;
  let sample = 0;
  let elapsedSteps = 0;
  let failure: string | undefined;
  while (model.time < endTime) {
    const next = sampleSeconds
      ? Math.round((++sample * sampleSeconds) / model.timeStep)
      : elapsedSteps + 10;
    try {
      model.advance(next - elapsedSteps);
    } catch (error) {
      if (!recordFailure) throw error;
      failure = String(error);
      break;
    }
    elapsedSteps = next;
    const {surfaceX, surfaceZ} = measureSurface(model, props.columns, props.particlesPerAxis);
    let crest = -Infinity;
    let crestX = 0;
    for (let index = 0; index < surfaceX.length; index++) {
      if (Math.abs(surfaceX[index] - TOE) <= cellSize / 2) {
        toeHeight = Math.max(toeHeight, surfaceZ[index] - DEPTH);
      }
      if (
        surfaceX[index] > TOE &&
        surfaceX[index] < TOE + DEPTH / SLOPE &&
        surfaceZ[index] > crest
      ) {
        crest = surfaceZ[index];
        crestX = surfaceX[index];
      }
    }
    onSample?.(model, props, crestX);
    greatestCrest = Math.max(greatestCrest, crest - DEPTH);
    lastCrestX = crestX;
    // Historical onset proxy: reversal of two initially uppermost material points.
    // A later one-cell fold is a separate resolution requirement.
    if (!firstMarkerReversal) {
      for (let index = 1; index + 1 < surfaceX.length; index++) {
        const x = surfaceX[index];
        if (
          x < TOE ||
          x >= TOE + DEPTH / SLOPE ||
          x < crestX - cellSize ||
          x > crestX + DEPTH ||
          surfaceZ[index] < DEPTH ||
          !(surfaceX[index + 1] < x && surfaceZ[index + 1] < surfaceZ[index])
        )
          continue;
        firstMarkerReversal = {
          x,
          height: crest - DEPTH,
          depth: DEPTH - (x - TOE) * SLOPE,
          time: model.time
        };
        break;
      }
    }
    for (const fold of findFolds(surfaceX, surfaceZ, cellSize, crestX)) {
      largest = Math.max(largest, fold.reach);
      const point = {
        x: fold.x,
        height: crest - DEPTH,
        depth: DEPTH - (fold.x - TOE) * SLOPE,
        time: model.time
      };
      if (!materialFold) {
        materialFold = point;
        capture?.(model, fold.x);
      }
      const gap = measureAirGap(model, fold.x, fold.z, cellSize);
      maximumGap = Math.max(maximumGap, gap);
      if (gap >= cellSize) {
        resolvedAir = point;
        jet = {reach: fold.reach, drop: fold.drop, gap};
        capture?.(model, fold.x);
        break;
      }
    }
    if (qualifyExterior && model.time >= 3)
      onset ??= track(measureExterior(model, props, crestX), model.time);
    if (qualifyExterior ? onset : resolvedAir) break;
  }
  return {
    cellSize,
    count: model.particles.count,
    toeHeight,
    predictedDepth,
    predictedHeight,
    predictedX,
    largest,
    firstMarkerReversal,
    materialFold,
    onset,
    maximumGap,
    resolvedAir,
    jet,
    greatestCrest,
    lastCrestX,
    failure
  };
}
