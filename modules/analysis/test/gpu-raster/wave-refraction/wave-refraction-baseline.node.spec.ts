// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createHash} from 'node:crypto';
import {expect, it} from 'vitest';
import {computeWaveRefractionOnCPU} from '../../../src/raster-analysis/wave-refraction/cpu-wave-refraction';
import {makePlanarBeach, makeShoal, makeWaveGrid} from './wave-refraction-fixtures';

const fixtures = [
  {
    name: 'flat bed',
    digest: 'ea45b17234cd9f7e9d43329ad37b5c414213b7c877495b3b1414945ca55d64af',
    grid: makeWaveGrid(4, 4, 100),
    elevation: new Float32Array(16).fill(-1000),
    settings: {period: 10, directionFromDegrees: 270},
    raysPerCell: 1
  },
  {
    name: 'planar beach',
    digest: '2dbd5cc2df67e7fbd6bff48126423efe5860f807b0f46e438e06a6179eb0c99f',
    grid: makeWaveGrid(96, 112, 25),
    elevation: makePlanarBeach(96, 112, 25, 0.03),
    settings: {period: 12, directionFromDegrees: 240}
  },
  {
    name: 'shoal with direction spread',
    digest: 'ccc1730b1d6ccc6fe5d3a9244854d2baa4d1f948c68cedd4c2ac619c72ffebf1',
    grid: makeWaveGrid(128, 96, 40),
    elevation: makeShoal(128, 96, 40, 30, 6),
    settings: {period: 14, directionFromDegrees: 270, spreadingExponent: 30, directionBinCount: 5}
  },
  {
    name: 'step capacity',
    digest: 'eacf439826b73c748bc5860ea75ece80ebe59f52f75e52dacd44d53887ae7e25',
    grid: makeWaveGrid(64, 64, 25),
    elevation: makePlanarBeach(64, 64, 25, 0.03),
    settings: {period: 10, directionFromDegrees: 270},
    maximumSteps: 16
  }
];

it.each(fixtures)('preserves every legacy CPU output word on $name', fixture => {
  const {
    energyRatio,
    direction,
    rayDensity,
    boundaryShare,
    arrivalTime,
    validity,
    iterationLimitReached
  } = computeWaveRefractionOnCPU(fixture);
  const hash = createHash('sha256');
  for (const field of [
    energyRatio,
    direction,
    rayDensity,
    boundaryShare,
    arrivalTime,
    validity,
    Uint32Array.of(iterationLimitReached)
  ]) {
    hash.update(new Uint8Array(field.buffer, field.byteOffset, field.byteLength));
  }
  expect(hash.digest('hex')).toBe(fixture.digest);
});

// The second-round fields, including both extended status words.
it.each([
  {
    name: 'spectral shoal',
    grid: makeWaveGrid(128, 96, 40),
    elevation: makeShoal(128, 96, 40, 30, 6),
    settings: {
      period: 14,
      directionFromDegrees: 270,
      directionBinCount: 5,
      spreadingExponent: 30,
      periodBinCount: 5
    },
    digest: 'e815c6732b8c3f645c455b17a155dfc8448779a8d476151550353487cba6ccab'
  },
  {
    name: 'spectral beach',
    grid: makeWaveGrid(96, 112, 25),
    elevation: makePlanarBeach(96, 112, 25, 0.03),
    settings: {
      period: 12,
      directionFromDegrees: 240,
      periodBinCount: 3,
      frequencyRange: [0.6, 1.4] as const
    },
    digest: '8bdecde1c4e631fa425a4710476d58cf112993457a08976a6ae02ec003523401'
  }
])('preserves every extended CPU output word on $name', fixture => {
  const result = computeWaveRefractionOnCPU(fixture);
  const hash = createHash('sha256');
  for (const field of [
    result.energyRatio,
    result.direction,
    result.rayDensity,
    result.boundaryShare,
    result.arrivalTime,
    result.validity,
    Uint32Array.of(result.iterationLimitReached, result.overflow ?? 0xffffffff)
  ]) {
    hash.update(new Uint8Array(field.buffer, field.byteOffset, field.byteLength));
  }
  expect(hash.digest('hex')).toBe(fixture.digest);
});
