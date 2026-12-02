// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTemporalContext} from '../../../src/analysis-core/contracts/temporal-context';
import {makeVelocityField, type ResidenceTimeReferenceInput} from './residence-time-reference';

export const TEMPORAL_CONTEXT: GPUTemporalContext = {
  epoch: 0n,
  unit: 'second',
  encoding: 'float32-relative',
  axis: {kind: 'irregular'}
};

export function makeGrid(width: number, height: number): GPURasterMetadata {
  return {width, height, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'};
}

export function makeUniformFlow(): ResidenceTimeReferenceInput {
  const grid = {...makeGrid(5, 3), affine: [2, 1, 1e9, 1, -3, -1e9]} satisfies GPURasterMetadata;
  return {
    grid,
    mask: Uint32Array.from({length: 15}, (_, cell) => Number(cell >= 5 && cell < 10)),
    velocitiesStart: makeVelocityField(5, 3, () => [2, 1]),
    timeStep: 0.75,
    timeHorizon: 4.25,
    maximumIterations: 8
  };
}

export function makeGapCrossing(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(5, 1),
    mask: Uint32Array.of(0, 1, 0, 1, 0),
    velocitiesStart: makeVelocityField(5, 1, () => [2, 0]),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}

export function makeReversingFlow(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(5, 1),
    mask: Uint32Array.of(0, 0, 1, 0, 0),
    velocitiesStart: makeVelocityField(5, 1, () => [2, 0]),
    velocitiesEnd: makeVelocityField(5, 1, () => [-2, 0]),
    sliceTimes: [0, 2],
    timeStep: 0.25,
    timeHorizon: 2,
    maximumIterations: 8
  };
}

export function makeLinearStrain(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(10, 1),
    mask: Uint32Array.of(0, 0, 0, 0, 0, 1, 1, 0, 0, 0),
    velocitiesStart: makeVelocityField(10, 1, column => [column - 4.5, 0]),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}

export function makeRotation(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(9, 9),
    mask: Uint32Array.from({length: 81}, (_, cell) => {
      const column = cell % 9;
      const row = Math.floor(cell / 9);
      return Number(column >= 2 && column <= 6 && row >= 2 && row <= 6);
    }),
    velocitiesStart: makeVelocityField(9, 9, (column, row) => [4.5 - row, column - 4.5]),
    timeStep: 0.125,
    timeHorizon: 7,
    maximumIterations: 56
  };
}

export function makeBackwardAttribution(): ResidenceTimeReferenceInput {
  const width = 9;
  const epoch = 1_700_000_000;
  const allValid = () => new Uint32Array(width).fill(1);
  const sourceValidity = allValid();
  sourceValidity[3] = 0;
  return {
    grid: makeGrid(width, 1),
    mask: Uint32Array.of(0, 0, 0, 0, 1, 0, 0, 0, 0),
    maskValidity: allValid(),
    maskNoDataValue: 98,
    velocitiesStart: makeVelocityField(width, 1, () => [1, 0]),
    startValidity: allValid(),
    velocitiesEnd: makeVelocityField(width, 1, () => [3, 0]),
    endValidity: allValid(),
    sourceRegions: Uint32Array.of(
      0xffffffff,
      42,
      0,
      31,
      99,
      23,
      0xffffffff,
      0xffffffff,
      0xffffffff
    ),
    sourceValidity,
    sourceNoDataValue: 99,
    sliceTimes: [epoch, epoch + 2],
    startTime: epoch + 2,
    timeStep: -0.5,
    timeHorizon: 2.25,
    maximumIterations: 8
  };
}

export function makeCornerCrossing(): ResidenceTimeReferenceInput {
  return {
    grid: {...makeGrid(3, 3), affine: [0, 2, 1e9, -4, 0, -1e9]},
    mask: Uint32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 0),
    velocitiesStart: makeVelocityField(3, 3, () => [2, -4]),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}

export function makeNearCornerCrossing(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(2, 2),
    mask: Uint32Array.of(1, 0, 0, 1),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1,
    velocitiesStart: makeVelocityField(2, 2, () => [1.5 - 2 ** -22, 1.5 - 2 ** -23])
  };
}

export function makeExitBeforeMissingStencil(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(5, 2),
    mask: new Uint32Array(10).fill(1),
    velocitiesStart: makeVelocityField(5, 2, () => [4, 4]),
    startValidity: Uint32Array.of(1, 1, 0, 0, 0, 1, 1, 0, 0, 0),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}

export function makeDecimalHorizon(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(1, 1),
    mask: Uint32Array.of(1),
    velocitiesStart: Float32Array.of(0, 0),
    timeStep: 0.01,
    timeHorizon: 0.15,
    maximumIterations: 15
  };
}

export function makeLargeReversingFlow(): ResidenceTimeReferenceInput {
  const duration = 2 ** -120;
  return {
    grid: makeGrid(40, 1),
    mask: Uint32Array.of(1, ...new Uint32Array(39)),
    velocitiesStart: makeVelocityField(40, 1, () => [2 ** 127, 0]),
    velocitiesEnd: makeVelocityField(40, 1, () => [-(2 ** 127), 0]),
    sliceTimes: [0, duration],
    timeStep: duration,
    timeHorizon: duration,
    maximumIterations: 1
  };
}

export function makeVisitLimit(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(140, 1),
    mask: new Uint32Array(140).fill(1),
    velocitiesStart: makeVelocityField(140, 1, () => [128, 0]),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}

export function makeSlowUniformFlow(seedColumn: number): ResidenceTimeReferenceInput {
  const width = seedColumn + 2;
  const mask = new Uint32Array(width);
  mask[seedColumn] = 1;
  return {
    grid: makeGrid(width, 1),
    mask,
    velocitiesStart: makeVelocityField(width, 1, () => [1 / 1024, 0]),
    startTime: 1_700_000_000,
    timeStep: 1,
    timeHorizon: 1024,
    maximumIterations: 1024
  };
}

export function makeMixedCorner(step: number, backward: boolean): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(2, 2),
    mask: Uint32Array.of(0, 1, 1, 0),
    velocitiesStart: makeVelocityField(2, 2, () => (backward ? [-1, 1] : [1, -1])),
    sourceRegions: Uint32Array.of(0xffffffff, 42, 0xffffffff, 13),
    timeStep: backward ? -step : step,
    timeHorizon: 1,
    maximumIterations: 2
  };
}

export function makeSliceKink(backward: boolean, endSpeed = 4): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(2, 1),
    mask: Uint32Array.of(1, 0),
    velocitiesStart: makeVelocityField(2, 1, () => [0, 0]),
    velocitiesEnd: makeVelocityField(2, 1, () => [endSpeed, 0]),
    sliceTimes: [7 / 8, 1],
    startTime: backward ? 1 : 0,
    timeStep: backward ? -1 : 1,
    timeHorizon: 1,
    maximumIterations: 2
  };
}

export function makeExhaustedAfterExit(): ResidenceTimeReferenceInput {
  const input = makeVisitLimit();
  input.mask.fill(0);
  input.mask[0] = 1;
  return input;
}

export function makeMissingStencilCorner(): ResidenceTimeReferenceInput {
  return {
    grid: makeGrid(2, 1),
    mask: Uint32Array.of(1, 0),
    velocitiesStart: new Float32Array(4),
    startValidity: Uint32Array.of(1, 0),
    timeStep: 1,
    timeHorizon: 1,
    maximumIterations: 1
  };
}
