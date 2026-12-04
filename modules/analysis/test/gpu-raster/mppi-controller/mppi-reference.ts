// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUMPPIControllerSettings} from '../../../src/raster-analysis/cost-distance/mppi-controller/mppi-controller-parameters';

type Position = readonly [number, number];

export type MPPIReferenceInput = {
  grid: GPURasterMetadata;
  mode: 'cost' | 'distance';
  values: Float32Array;
  validity: Uint32Array;
  calibration?: {scale: number; offset: number; noDataValue: number};
  controls: Float32Array;
  rolloutCount: number;
  settings: GPUMPPIControllerSettings;
};

type DrawNormal = (rollout: number, step: number, component: number) => number;

const WORD_MASK = 0xffffffffn;

// Independent Philox4x32-10 using integer products. Box-Muller below uses analytic log and cosine
// on the stream's discretized uniforms, instead of production's fixed-point polynomials.
export function getReferencePhiloxWords(
  counter: readonly [bigint, bigint, bigint, bigint],
  key: readonly [bigint, bigint]
): readonly [bigint, bigint, bigint, bigint] {
  let [first, second, third, fourth] = counter;
  let [seed, scenario] = key;
  for (let round = 0; round < 10; round++) {
    const firstProduct = 0xd2511f53n * first;
    const secondProduct = 0xcd9e8d57n * third;
    [first, second, third, fourth] = [
      (secondProduct >> 32n) ^ second ^ seed,
      secondProduct & WORD_MASK,
      (firstProduct >> 32n) ^ fourth ^ scenario,
      firstProduct & WORD_MASK
    ];
    seed = (seed + 0x9e3779b9n) & WORD_MASK;
    scenario = (scenario + 0xbb67ae85n) & WORD_MASK;
  }
  return [first, second, third, fourth];
}

function getReferenceNormal(
  settings: GPUMPPIControllerSettings,
  rollout: number,
  step: number,
  component: number
): number {
  const [, , radiusWord, angleWord] = getReferencePhiloxWords(
    [BigInt(rollout), BigInt(step), 0x4d505000n + BigInt(component), 0x43525331n],
    [BigInt(settings.seed), BigInt(settings.scenario ?? 0)]
  );
  const radiusUniform = (Number(radiusWord >> 9n) + 0.5) / 2 ** 23;
  const angleUniform = Number(angleWord >> 8n) / 2 ** 24;
  return Math.sqrt(-2 * Math.log(radiusUniform)) * Math.cos(2 * Math.PI * angleUniform);
}

function getPixelPosition(grid: GPURasterMetadata, [worldX, worldY]: Position): Position {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const x = worldX - originX;
  const y = worldY - originY;
  const determinant = columnX * rowY - rowX * columnY;
  return [(rowY * x - rowX * y) / determinant, (columnX * y - columnY * x) / determinant];
}

function getTouchedAxisCells(coordinate: number): readonly number[] {
  const nearestLine = Math.round(coordinate);
  return Math.abs(coordinate - nearestLine) < 1e-12
    ? [nearestLine - 1, nearestLine]
    : [Math.floor(coordinate)];
}

// Break the path into open intervals between grid-line crossings. Test each interval's midpoint
// and every crossing itself so a corner touch visits all incident in-bounds cells.
function getTouchedCells(
  grid: GPURasterMetadata,
  start: Position,
  end: Position
): Set<number> | null {
  const [firstColumn, firstRow] = getPixelPosition(grid, start);
  const [lastColumn, lastRow] = getPixelPosition(grid, end);
  if (
    [firstColumn, lastColumn].some(column => !(column >= 0 && column < grid.width)) ||
    [firstRow, lastRow].some(row => !(row >= 0 && row < grid.height)) ||
    Math.max(Math.abs(lastColumn - firstColumn), Math.abs(lastRow - firstRow)) > 4
  ) {
    return null;
  }
  const crossings = [0, 1];
  for (const [first, last] of [
    [firstColumn, lastColumn],
    [firstRow, lastRow]
  ]) {
    for (let line = Math.floor(Math.min(first, last)) + 1; line < Math.max(first, last); line++) {
      crossings.push((line - first) / (last - first));
    }
  }
  crossings.sort((first, second) => first - second);
  const cells = new Set<number>();
  for (let index = 0; index < crossings.length; index++) {
    const fraction = crossings[index];
    const fractions = index === 0 ? [fraction] : [fraction, (fraction + crossings[index - 1]) / 2];
    for (const probe of fractions) {
      const columns = getTouchedAxisCells(firstColumn + probe * (lastColumn - firstColumn));
      const rows = getTouchedAxisCells(firstRow + probe * (lastRow - firstRow));
      for (const row of rows) {
        for (const column of columns) {
          if (row >= 0 && row < grid.height && column >= 0 && column < grid.width) {
            cells.add(row * grid.width + column);
          }
        }
      }
    }
  }
  return cells;
}

export function computeMPPIReference(
  input: MPPIReferenceInput,
  drawNormal: DrawNormal = (rollout, step, component) =>
    getReferenceNormal(input.settings, rollout, step, component)
) {
  const {grid, mode, controls, rolloutCount, settings} = input;
  const {
    initialPosition,
    goalPosition,
    timeStep,
    maximumVelocity,
    noiseStandardDeviation,
    temperature,
    minimumClearance = 0,
    preferredClearance = minimumClearance,
    fieldWeight = 1,
    goalWeight = 1
  } = settings;
  const stepCount = controls.length / 2;
  const noDataValue = input.calibration && Math.fround(input.calibration.noDataValue);
  const runningScale = Math.fround(Math.fround(fieldWeight) * Math.fround(timeStep));
  const costs = Float64Array.from(input.values, (raw, index) => {
    const value = raw * (input.calibration?.scale ?? 1) + (input.calibration?.offset ?? 0);
    return input.validity[index] !== 0 &&
      raw !== noDataValue &&
      Number.isFinite(raw) &&
      Number.isFinite(value) &&
      (mode === 'distance' ? value > minimumClearance : value >= 0)
      ? mode === 'distance'
        ? Math.max(preferredClearance - value, 0) ** 2
        : value
      : Infinity;
  });
  const clear = (first: Position, second: Position) => {
    const touched = getTouchedCells(grid, first, second);
    return touched !== null && Array.from(touched).every(index => Number.isFinite(costs[index]));
  };
  const limit = (velocity: number) =>
    Math.min(maximumVelocity, Math.max(-maximumVelocity, velocity));
  const trajectories = new Float64Array(2 * (stepCount + 1) * rolloutCount).fill(NaN);
  const proposals = new Float64Array(2 * stepCount * rolloutCount);
  const energies = new Float64Array(rolloutCount).fill(Infinity);
  for (let rollout = 0; rollout < rolloutCount; rollout++) {
    let position = initialPosition;
    if (!clear(position, position)) continue;
    const trajectoryOffset = 2 * rollout * (stepCount + 1);
    trajectories.set(position, trajectoryOffset);
    let runningCost = 0;
    let logLikelihoodRatio = 0;
    let step = 0;
    for (; step < stepCount; step++) {
      if (!Number.isFinite(controls[2 * step]) || !Number.isFinite(controls[2 * step + 1])) break;
      const meanX = limit(controls[2 * step]);
      const meanY = limit(controls[2 * step + 1]);
      const unboundedX = meanX + noiseStandardDeviation * drawNormal(rollout, step, 0);
      const unboundedY = meanY + noiseStandardDeviation * drawNormal(rollout, step, 1);
      const velocity: Position = [limit(unboundedX), limit(unboundedY)];
      const next: Position = [
        position[0] + timeStep * velocity[0],
        position[1] + timeStep * velocity[1]
      ];
      if (!clear(position, next)) break;
      if (noiseStandardDeviation > 0) {
        // Full log ratio of the two isotropic Gaussian densities on raw commands.
        const baseNorm = unboundedX ** 2 + unboundedY ** 2;
        const shiftedNorm = (unboundedX - meanX) ** 2 + (unboundedY - meanY) ** 2;
        logLikelihoodRatio += (baseNorm - shiftedNorm) / (2 * noiseStandardDeviation ** 2);
      }
      const [column, row] = getPixelPosition(grid, next);
      const cost = costs[Math.floor(row) * grid.width + Math.floor(column)];
      if (fieldWeight > 0 && !Number.isFinite(Math.fround(runningScale * Math.fround(cost)))) break;
      runningCost += cost;
      proposals.set([unboundedX, unboundedY], 2 * (rollout * stepCount + step));
      trajectories.set(next, trajectoryOffset + 2 * (step + 1));
      position = next;
    }
    if (step === stepCount) {
      const terminalDistance =
        (goalPosition[0] - position[0]) ** 2 + (goalPosition[1] - position[1]) ** 2;
      if (goalWeight > 0 && !Number.isFinite(Math.fround(goalWeight * terminalDistance))) continue;
      energies[rollout] =
        (fieldWeight * timeStep * runningCost + goalWeight * terminalDistance) / temperature +
        logLikelihoodRatio;
    }
  }
  const minimumEnergy = Math.min(...energies);
  const invalidCount = energies.filter(energy => !Number.isFinite(energy)).length;
  const weights = Float64Array.from(energies, energy =>
    Number.isFinite(energy) ? Math.exp(minimumEnergy - energy) : 0
  );
  const weightSum = weights.reduce((sum, weight) => sum + weight, 0);
  const updatedControls = new Float64Array(controls.length);
  if (weightSum === 0) {
    updatedControls.fill(NaN);
    return {controls: updatedControls, trajectories, weights, invalidCount, effectiveSupport: 0};
  }
  for (let rollout = 0; rollout < rolloutCount; rollout++) {
    weights[rollout] /= weightSum;
    for (let component = 0; component < controls.length; component++) {
      updatedControls[component] +=
        weights[rollout] * proposals[rollout * controls.length + component];
    }
  }
  const effectiveSupport = 1 / weights.reduce((sum, weight) => sum + weight ** 2, 0);
  return {
    controls: updatedControls.map(limit),
    trajectories,
    weights,
    invalidCount,
    effectiveSupport
  };
}

export function createMPPIObstacleCourse(): MPPIReferenceInput {
  const width = 8;
  const height = 7;
  const values = Float32Array.from({length: width * height}, (_, index) => 1 + (index % 5) * 0.25);
  const validity = new Uint32Array(width * height).fill(1);
  values[3 * width + 2] = 0;
  values[4 * width + 2] = -99;
  // Despite favorable calibrated clearance, the mask blocks this cell.
  values[2 * width + 4] = 10;
  validity[2 * width + 4] = 0;
  values[3 * width + 4] = NaN;
  return {
    grid: {width, height, affine: [2, 0, 10, 0, -1, 8], pixelInterpretation: 'area'},
    mode: 'distance',
    values,
    validity,
    calibration: {scale: 0.5, offset: 0.125, noDataValue: -99},
    controls: Float32Array.of(2, 0, 2, 0, 2, 0, 2, 0, 2, 0),
    rolloutCount: 257,
    settings: {
      initialPosition: [11.25, 4.375],
      goalPosition: [20.5, 5.375],
      timeStep: 0.75,
      maximumVelocity: 2.5,
      noiseStandardDeviation: 1.25,
      temperature: 4,
      minimumClearance: 0.25,
      preferredClearance: 1,
      fieldWeight: 0.75,
      goalWeight: 0.375,
      seed: 0xf1e2d3c4,
      scenario: 0x89abcdef
    }
  };
}

export function createMPPISweepCase(): MPPIReferenceInput {
  return {
    grid: {width: 5, height: 3, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
    mode: 'cost',
    values: new Float32Array(15).fill(3),
    validity: new Uint32Array(15).fill(1),
    controls: Float32Array.of(10, 0),
    rolloutCount: 4,
    settings: {
      initialPosition: [0.5, 1.5],
      goalPosition: [10000, 1.5],
      timeStep: 0.75,
      maximumVelocity: 4,
      noiseStandardDeviation: 0,
      temperature: 0.125,
      seed: 1
    }
  };
}
