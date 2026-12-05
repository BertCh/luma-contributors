// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {CPUVerticalSliceModel} from '../../../src/raster-analysis/vertical-slice-waves/cpu-vertical-slice-waves';
import {PARTICLE} from '../../../src/raster-analysis/vertical-slice-waves/vertical-slice-initial-state';
import {WAVE_GRAVITY} from '../../../src/raster-analysis/wave-refraction/wave-dispersion';
import {makeFlume, measureSurface} from './slice-fixtures';

const grids = [
  [2, 0.1],
  [4, 0.1],
  [2, 0.05]
];
it.each(
  grids.flatMap(([width, cellSize]) =>
    (['retain', 'reset'] as const).map(volumeHistory => ({width, cellSize, volumeHistory}))
  )
)('times three complete Airy cycles in a $width m tank at $cellSize m ($volumeHistory)', ({
  width,
  cellSize,
  volumeHistory
}) => {
  const props = makeFlume(width, 1.5, cellSize);
  props.volumeHistory = volumeHistory;
  const waveNumber = Math.PI / width;
  props.surfaceElevation = props.surfaceElevation.map(
    (_, column) => 0.01 * Math.cos(waveNumber * column * cellSize)
  );
  const model = new CPUVerticalSliceModel(props);
  const frequency = Math.sqrt(WAVE_GRAVITY * waveNumber * Math.tanh(waveNumber * props.waterLevel));
  const period = (2 * Math.PI) / frequency;
  const sample = () => {
    const markerMode = measureSurface(model, props.columns).surfaceZ.reduce(
      (sum, z, column) => sum + z * Math.cos((waveNumber * (column + 0.5) * cellSize) / 2),
      0
    );
    let volumeMode = 0;
    const {data, count} = model.particles;
    for (let row = 0; row < count; row++) {
      const start = row * PARTICLE.stride;
      volumeMode +=
        Math.cos(waveNumber * data[start + PARTICLE.x]) *
        data[start + PARTICLE.mass] *
        Math.min(1, data[start + PARTICLE.volumeRatio]);
    }
    return [markerMode, volumeMode];
  };
  const initial = sample();
  const descending: number[][] = [[], []];
  const halfCycles: number[] = [];
  let previous = initial;
  let lateAmplitude = 0;
  while (model.time < 3.65 * period) {
    model.advance(10);
    const current = sample();
    for (let mode = 0; mode < 2; mode++) {
      if (previous[mode] * current[mode] < 0) {
        const crossing =
          model.time - (10 * model.timeStep * current[mode]) / (current[mode] - previous[mode]);
        if (mode === 0) halfCycles.push(crossing);
        if (previous[mode] > 0) descending[mode].push(crossing);
      }
    }
    if (model.time > 2.65 * period) lateAmplitude = Math.max(lateAmplitude, Math.abs(current[0]));
    previous = current;
  }
  for (const crossings of descending) expect(crossings.length).toBeGreaterThanOrEqual(4);
  const errors = descending.map(crossings => (3 * period) / (crossings[3] - crossings[0]) - 1);
  const retained = lateAmplitude / initial[0];
  process.stdout.write(
    JSON.stringify({
      cellSize,
      volumeHistory,
      kh: waveNumber * props.waterLevel,
      markerError: errors[0],
      volumeError: errors[1],
      retained,
      firstHalfError: period / (2 * (halfCycles[1] - halfCycles[0])) - 1
    }) + '\n'
  );
  expect(retained).toBeGreaterThan(0.5);
  for (const error of errors) expect(Math.abs(error)).toBeLessThan(0.05);
}, 180_000);
