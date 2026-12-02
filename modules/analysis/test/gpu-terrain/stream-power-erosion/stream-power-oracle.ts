// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  getRasterGroundCellSize,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';
import type {GPUTerrainStreamPowerErosionSettings} from '../../../src/gpu-terrain/stream-power-erosion/terrain-stream-power-erosion-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';

export type StreamPowerFixture = {
  grid: GPURasterMetadata;
  elevation: readonly number[];
  mask?: readonly number[];
  directions: readonly number[];
  drainageArea: readonly number[];
  maximumIterations: number;
  settings: Required<GPUTerrainStreamPowerErosionSettings>;
  cellSizeMode?: GPURasterCellSizeMode;
};

const OFFSETS = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1]
] as const;

export const DEFAULT_SETTINGS = {
  timeStep: 1,
  upliftRate: 0,
  erodibility: 1,
  areaExponent: 0,
  slopeExponent: 1,
  talusAngle: 45,
  thermalRelaxation: 0
};

export const CHAIN: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 3, height: 1}),
  elevation: [10, 6, 0],
  directions: [1, 1, 0],
  drainageArea: [1, 2, 3],
  maximumIterations: 3,
  settings: DEFAULT_SETTINGS
};

export const BRANCHING_TREE: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 3, height: 2, cellSize: [2, 3], rowDirection: 'north'}),
  elevation: [12, -999, 10, NaN, 8, 0],
  mask: [1, 0, 1, 1, 2, 1],
  directions: [2, 0xffffffff, 8, 0xffffffff, 1, 0],
  drainageArea: [6, NaN, 6, NaN, 18, 24],
  maximumIterations: 3,
  settings: {...DEFAULT_SETTINGS, erodibility: 0.5, areaExponent: 0.5, upliftRate: 2}
};

export function makeSteadyTree(slopeExponent: number): StreamPowerFixture {
  const {drainageArea} = BRANCHING_TREE;
  const elevation = [...BRANCHING_TREE.elevation];
  const {upliftRate, erodibility, areaExponent} = BRANCHING_TREE.settings;
  const slope = (cell: number) =>
    (upliftRate / erodibility) ** (1 / slopeExponent) *
    drainageArea[cell] ** (-areaExponent / slopeExponent);
  elevation[5] = 4;
  elevation[4] = elevation[5] + 2 * slope(4);
  elevation[0] = elevation[4] + Math.sqrt(13) * slope(0);
  elevation[2] = elevation[4] + Math.sqrt(13) * slope(2);
  return {
    ...BRANCHING_TREE,
    settings: {...BRANCHING_TREE.settings, slopeExponent},
    elevation
  };
}

export function makeCone(multiplier: number): StreamPowerFixture {
  const width = 5;
  const elevation = Array.from({length: width * width}, (_, cell) =>
    Math.fround(
      multiplier * Math.max(0, 3 - Math.hypot((cell % width) - 2, Math.floor(cell / width) - 2))
    )
  );
  return {
    grid: makeGPURasterMetadata({width, height: width}),
    elevation,
    directions: elevation.map(() => 0),
    drainageArea: elevation.map(() => 1),
    maximumIterations: 1,
    settings: {...DEFAULT_SETTINGS, thermalRelaxation: 1}
  };
}

export const PARTIAL_BASINS: StreamPowerFixture = {
  ...CHAIN,
  grid: makeGPURasterMetadata({width: 6, height: 1}),
  elevation: [10, 6, 0, NaN, 8, 0],
  directions: [1, 1, 0, 0xffffffff, 1, 0],
  drainageArea: [1, 2, 3, NaN, 1, 2],
  maximumIterations: 2
};

export const GEOGRAPHIC_THERMAL: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 2, height: 2, cellSize: [0.5, 5], origin: [30, 70]}),
  elevation: [30, 6, 0, -9999],
  mask: [1, 1, 1, 0],
  directions: [0, 0, 0, 0xffffffff],
  drainageArea: [1e10, 1e10, 1e10, NaN],
  maximumIterations: 1,
  settings: {...DEFAULT_SETTINGS, talusAngle: 0, thermalRelaxation: 1},
  cellSizeMode: 'geographic'
};

export const THERMAL_ONE_CUBIC_METER_LOSS: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: 8192}),
  elevation: [16, 2 ** -26],
  directions: [0, 0],
  drainageArea: [2 ** 26, 2 ** 26],
  maximumIterations: 1,
  settings: {...DEFAULT_SETTINGS, talusAngle: 0, thermalRelaxation: 1}
};

export const THERMAL_CANCELLING_TRANSFERS: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 2, height: 2, cellSize: 8192}),
  elevation: [0, 4096, -4096, 2 ** -12],
  directions: [0, 0, 0, 0],
  drainageArea: [1, 1, 1, 1],
  maximumIterations: 1,
  settings: {...DEFAULT_SETTINGS, talusAngle: 0, thermalRelaxation: 1}
};

export const WEAK_NONLINEAR_INCISION: StreamPowerFixture = {
  grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: 4096}),
  elevation: [0, -4096],
  directions: [1, 0],
  drainageArea: [2 ** 24, 2 ** 25],
  maximumIterations: 2,
  settings: {...DEFAULT_SETTINGS, erodibility: 2 ** -14, slopeExponent: 2}
};

export const LINEAR_UPLIFT_CANCELLATION: StreamPowerFixture = {
  ...WEAK_NONLINEAR_INCISION,
  grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: 8192}),
  elevation: [8192, -8192],
  drainageArea: [2 ** 26, 2 ** 27],
  settings: {...DEFAULT_SETTINGS, erodibility: 8192, upliftRate: 2 ** -11}
};

export const SIGNED_UPLIFT_CANCELLATION: StreamPowerFixture = {
  ...LINEAR_UPLIFT_CANCELLATION,
  grid: makeGPURasterMetadata({width: 2, height: 1}),
  elevation: [2 ** 26, -1],
  drainageArea: [1, 2],
  settings: {...DEFAULT_SETTINGS, timeStep: 8192, upliftRate: -8192, erodibility: 1 / 8192}
};

export const STRONG_NONLINEAR_INCISION: StreamPowerFixture = {
  ...WEAK_NONLINEAR_INCISION,
  grid: makeGPURasterMetadata({width: 2, height: 1, cellSize: 256}),
  elevation: [1, 0],
  drainageArea: [2 ** 16, 2 ** 17],
  settings: {
    ...DEFAULT_SETTINGS,
    timeStep: 2 ** 19,
    erodibility: 2 ** 19,
    areaExponent: 1,
    slopeExponent: 0.5
  }
};

/** Solve D + coefficient * D^exponent = drop in float64. */
function solveReferenceDrop(drop: number, coefficient: number, exponent: number): number {
  if (exponent === 1) return drop / (1 + coefficient);
  if (exponent === 0.5) {
    // Positive quadratic root in sqrt(D), rationalized to avoid cancellation.
    const root = (2 * drop) / (coefficient + Math.hypot(coefficient, 2 * Math.sqrt(drop)));
    return root * root;
  }
  let lower = 0;
  let upper = Math.min(drop, (drop / coefficient) ** (1 / exponent));
  // The bracket follows the root's scale, even when D is many orders smaller than drop.
  for (let round = 0; round < 64 && upper - lower > upper * 1e-14; round++) {
    const candidate = (lower + upper) / 2;
    if (candidate + coefficient * candidate ** exponent < drop) lower = candidate;
    else upper = candidate;
  }
  return (lower + upper) / 2;
}

/** CPU oracle: queue-based topology, scalar float64 root search, and unordered edge transfers. */
export function computeStreamPowerReference(fixture: StreamPowerFixture) {
  const {grid, settings, maximumIterations, directions, mask} = fixture;
  const {width, height} = grid;
  const source = Float32Array.from(fixture.elevation);
  const area = Float32Array.from(fixture.drainageArea);
  const validity = Uint32Array.from(source, (value, cell) =>
    Number(Number.isFinite(value) && (mask === undefined || mask[cell] !== 0))
  );
  const elevation = Float64Array.from(source, (value, cell) => (validity[cell] ? value : NaN));
  const cellSizeMode = fixture.cellSizeMode ?? 'uniform';
  const georeference = getRasterGridGeoreference(grid);
  const cellSizeAt = (row: number) =>
    getRasterGroundCellSize(cellSizeMode, georeference, row, height);
  const cellArea = (cell: number) => {
    const [width, height] = cellSizeAt(Math.floor(cell / grid.width) + 0.5);
    return width * height;
  };
  const distance = (cell: number, neighbor: number) => {
    const row = Math.floor(cell / width);
    const neighborRow = Math.floor(neighbor / width);
    const [horizontal, vertical] = cellSizeAt((row + neighborRow + 1) / 2);
    return Math.hypot(
      horizontal * Math.abs((cell % width) - (neighbor % width)),
      vertical * Math.abs(row - neighborRow)
    );
  };
  const getNeighbor = (cell: number, [columnOffset, rowOffset]: readonly [number, number]) => {
    const column = (cell % width) + columnOffset;
    const row = Math.floor(cell / width) + rowOffset;
    return column < 0 || row < 0 || column >= width || row >= height ? -1 : row * width + column;
  };
  const receivers = new Int32Array(source.length).fill(-1);
  const donors = new Uint8Array(source.length);
  let inputValid = true;
  for (const [cell, code] of directions.entries()) {
    if (!validity[cell]) continue;
    if (
      !(area[cell] >= Math.fround(1e-6) && area[cell] <= Math.fround(1e20)) ||
      Math.abs(source[cell]) > 1e8
    ) {
      inputValid = false;
    }
    if (code === 0) continue;
    const offset = OFFSETS[Math.log2(code)];
    const receiver = offset ? getNeighbor(cell, offset) : -1;
    if (receiver === -1 || !validity[receiver]) {
      inputValid = false;
    } else {
      receivers[cell] = receiver;
      donors[receiver]++;
    }
  }
  let frontier = Array.from(validity.keys()).filter(cell => validity[cell] && !donors[cell]);
  let iterationCount = 0;
  const order: number[] = [];
  if (inputValid) {
    while (iterationCount < maximumIterations && frontier.length > 0) {
      const next: number[] = [];
      for (const cell of frontier) {
        order.push(cell);
        const receiver = receivers[cell];
        if (receiver !== -1 && --donors[receiver] === 0) next.push(receiver);
      }
      frontier = next;
      iterationCount++;
    }
    if (frontier.length === 0 && order.length < validity.reduce((sum, value) => sum + value, 0)) {
      inputValid = false;
    }
  }
  if (inputValid) {
    const solved = new Uint8Array(source.length);
    for (const cell of order.reverse()) {
      const receiver = receivers[cell];
      if (receiver < 0) {
        solved[cell] = 1;
        continue;
      }
      if (!solved[receiver]) continue;
      const upliftDepth = settings.timeStep * settings.upliftRate;
      const receiverElevation = elevation[receiver];
      const length = distance(cell, receiver);
      const drop = source[cell] - receiverElevation + upliftDepth;
      const forcing =
        settings.timeStep * settings.erodibility * area[cell] ** settings.areaExponent;
      if (drop <= 0 || forcing === 0) {
        elevation[cell] = source[cell] + upliftDepth;
      } else {
        const exponent = settings.slopeExponent;
        const coefficient = forcing / length ** exponent;
        const solvedDrop = solveReferenceDrop(drop, coefficient, exponent);
        elevation[cell] =
          solvedDrop > drop / 2
            ? source[cell] - coefficient * solvedDrop ** exponent + upliftDepth
            : receiverElevation + solvedDrop;
      }
      solved[cell] = 1;
    }
  }

  const thermalBaseline = Float32Array.from(elevation);
  const netVolume = new Float64Array(source.length);
  const talus = Math.tan((settings.talusAngle * Math.PI) / 180);
  if (inputValid && settings.thermalRelaxation > 0) {
    for (const cell of source.keys()) {
      if (!validity[cell]) continue;
      for (const offset of OFFSETS) {
        const neighbor = getNeighbor(cell, offset);
        if (neighbor <= cell || !validity[neighbor]) continue;
        const difference = thermalBaseline[cell] - thermalBaseline[neighbor];
        const excess = Math.max(0, Math.abs(difference) - talus * distance(cell, neighbor));
        const volume =
          (Math.sign(difference) *
            excess *
            settings.thermalRelaxation *
            Math.min(cellArea(cell), cellArea(neighbor))) /
          16;
        netVolume[cell] -= volume;
        netVolume[neighbor] += volume;
      }
    }
  }
  const result = Float32Array.from(
    thermalBaseline,
    (value, cell) => value + netVolume[cell] / cellArea(cell)
  );
  const massResidual = inputValid
    ? result.reduce(
        (sum, value, cell) =>
          validity[cell] ? sum + (value - thermalBaseline[cell]) * cellArea(cell) : sum,
        0
      )
    : NaN;
  const iterationLimitReached = Number(inputValid && frontier.length > 0);
  return {
    elevation: result,
    cellArea,
    validity,
    massResidual,
    statusValidity: Number(inputValid),
    iterationCount,
    converged: Number(inputValid && !iterationLimitReached),
    iterationLimitReached
  };
}
