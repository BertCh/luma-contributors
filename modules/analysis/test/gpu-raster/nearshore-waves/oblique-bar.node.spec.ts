// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  CPUWaveModel,
  resolveNearshoreComponents
} from '../../../src/raster-analysis/nearshore-waves/cpu-wave-model';
import {
  buildNearshoreWaveComponents,
  getGPUNearshoreWavesParameterValues
} from '../../../src/raster-analysis/nearshore-waves/index';
import {resolveNearshoreWavesOptions} from '../../../src/raster-analysis/nearshore-waves/nearshore-waves-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';

function getLargestFrontSpan(cells: Set<number>, width: number, cellSize: number): number {
  let largest = 0;
  while (cells.size > 0) {
    const seed = cells.values().next().value!;
    const pending = [seed];
    let firstRow = Math.floor(seed / width);
    let lastRow = firstRow;
    cells.delete(seed);
    while (pending.length > 0) {
      const cell = pending.pop()!;
      const row = Math.floor(cell / width);
      firstRow = Math.min(firstRow, row);
      lastRow = Math.max(lastRow, row);
      for (let deltaRow = -1; deltaRow <= 1; deltaRow++) {
        for (let deltaColumn = -1; deltaColumn <= 1; deltaColumn++) {
          const neighbour = cell + deltaRow * width + deltaColumn;
          // The sampled physical window stays at least one column from the grid edges.
          if (cells.delete(neighbour)) pending.push(neighbour);
        }
      }
    }
    largest = Math.max(largest, (lastRow - firstRow + 1) * cellSize);
  }
  return largest;
}

it('measures the transverse span of the largest diagonally connected breaking front', () => {
  const width = 13;
  const cellSize = 2;
  const front = [
    [3, 1],
    [4, 2],
    [5, 3],
    [4, 4],
    [3, 5],
    [9, 6],
    [9, 7],
    [10, 7],
    [11, 7],
    [10, 8],
    [11, 8]
  ];
  const flagged = new Set(front.map(([column, row]) => row * width + column));
  // Rows 1–5 form one diagonal chain. The other component has more cells but spans only rows 6–8.
  expect(getLargestFrontSpan(flagged, width, cellSize)).toBe(5 * cellSize);
  expect(getLargestFrontSpan(new Set(), width, cellSize)).toBe(0);
  expect(getLargestFrontSpan(new Set([4 * width + 7]), width, cellSize)).toBe(cellSize);
});

// From the second review. Use the same physical region and timestep at both resolutions.
const BAR_CASES = [
  {cellSize: 4, minimumFlaggedShare: 0.07, minimumFrontSpan: 32},
  {cellSize: 2, minimumFlaggedShare: 0.2, minimumFrontSpan: 64}
];

it.runIf(process.env['COAST07_OBLIQUE_BAR'] === '1').each(BAR_CASES)(
  'produces connected breaking fronts on the oblique bar at $cellSize m',
  ({cellSize, minimumFlaggedShare, minimumFrontSpan}) => {
    const width = 400 / cellSize;
    const height = 336 / cellSize;
    const grid = makeGPURasterMetadata({width, height, cellSize});
    const elevation = Float32Array.from({length: width * height}, (_, cell) => {
      const crossShore = ((cell % width) + 0.5) * cellSize;
      const alongshore = (Math.floor(cell / width) + 0.5) * cellSize;
      const ridge = 220 + 0.22 * (alongshore - 168);
      return (
        Math.min(2, -6 + Math.max(0, crossShore - 72) / 40) +
        1.25 *
          Math.exp(-0.5 * ((crossShore - ridge) / 15) ** 2 - 0.5 * ((alongshore - 168) / 85) ** 2)
      );
    });
    const components = buildNearshoreWaveComponents({
      significantHeight: 1.5,
      peakPeriod: 12,
      directionFromDegrees: 250,
      seed: 7307,
      periodBinCount: 8,
      directionBinCount: 5,
      spreadingExponent: 16,
      directionWeighting: 'integrated',
      frequencyRange: [0.7, 1.8],
      peakEnhancement: 3.3
    });
    const timeStep = 0.0625;
    const componentCount = components.length / 4;
    const parameters = getGPUNearshoreWavesParameterValues(
      {
        timeStep,
        componentCount,
        waveMakerDepth: 6,
        rampDuration: 36
      },
      grid
    );
    const forcing = resolveNearshoreComponents(components, componentCount, 6, grid)!;
    const configuration = resolveNearshoreWavesOptions('nearshore-waves', grid, {
      maximumDepth: 10,
      waveMakerSide: 'west',
      spongeWidth: 64 / cellSize,
      solidSides: ['east']
    });
    const model = new CPUWaveModel(configuration, elevation);
    model.reset(0);
    const steps = 180 / timeStep;
    let flaggedSteps = 0;
    let largestFront = 0;
    let flaggedSnapshots = 0;
    for (let step = 1; step <= steps; step++) {
      if (!model.step(parameters, forcing)) throw new Error(`Bar trial failed at step ${step}`);
      const flagged = new Set<number>();
      for (let row = 80 / cellSize; row < 256 / cellSize; row++) {
        for (let column = 140 / cellSize; column < 336 / cellSize; column++) {
          const cell = row * width + column;
          if (model.breaking[cell] > 0) flagged.add(cell);
        }
      }
      if (flagged.size > 0) {
        flaggedSteps++;
        if (step % 8 === 0) {
          flaggedSnapshots++;
          largestFront = Math.max(largestFront, getLargestFrontSpan(flagged, width, cellSize));
        }
      }
    }
    console.log(
      `Oblique bar ${cellSize} m: ${flaggedSteps}/${steps} flagged steps, ${flaggedSnapshots}/360 flagged snapshots, span ${largestFront} m`
    );
    expect(flaggedSteps / steps).toBeGreaterThan(minimumFlaggedShare);
    expect(largestFront).toBeGreaterThanOrEqual(minimumFrontSpan);
  },
  1200000
);
