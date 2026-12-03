// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import {getGPUEmergingHotSpotsParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {computeEmergingHotSpotCells} from '../../../analysis/test/gpu-spatial-analysis/emerging-hot-spots/emerging-hot-spots-oracle';
import {
  createEmergingCaptureObservations,
  EMERGING_CAPTURE_PALETTE
} from '../../../../website/src/gpu/runs/workflow-intermediate-emerging-hot-spots';
import type {WorkflowIntermediateRun} from '../../../../website/src/gpu/runs/workflow-intermediates';

/** Compute the fixed fixture with host UTC dates and a direct scalar Gi* formula. */
export function computeEmergingCaptureReference(
  {positions, timestamps} = createEmergingCaptureObservations()
) {
  const eventCount = timestamps.length / 2;
  const year = new Int32Array(eventCount);
  const month = new Uint32Array(eventCount);
  const periods = new Uint32Array(eventCount).fill(0xfffffffe);
  const binKeys = new Uint32Array(eventCount).fill(0xffffffff);
  const cube = new Uint32Array(25 * 6);
  let invalidCount = 0;
  for (let event = 0; event < eventCount; event++) {
    const date = new Date(timestamps[2 * event] + timestamps[2 * event + 1] * 2 ** 32);
    year[event] = date.getUTCFullYear();
    month[event] = date.getUTCMonth() + 1;
    const inTime = year[event] === 2023 && month[event] <= 6;
    if (inTime) periods[event] = month[event] - 1;
    const column = Math.floor(positions[2 * event]);
    const row = Math.floor(positions[2 * event + 1]);
    if (column < 0 || column >= 5 || row < 0 || row >= 5) continue;
    if (inTime) {
      const bin = row * 30 + column * 6 + periods[event];
      binKeys[event] = bin;
      cube[bin]++;
    } else {
      invalidCount++;
    }
  }
  const mean = cube.reduce((sum, count) => sum + count, 0) / cube.length;
  const deviation = Math.sqrt(
    cube.reduce((sum, count) => sum + (count - mean) ** 2, 0) / cube.length
  );
  // With a focal-cell-only neighborhood, the Gi* denominator reduces to the population SD.
  const giZScores = Array.from(cube, count => (count - mean) / deviation);
  const settings = getGPUEmergingHotSpotsParameterValues({
    radius: 0,
    temporalWindow: 0,
    minimumTrendSliceCount: 3,
    multipleTesting: 'benjamini-hochberg'
  });
  const cells = computeEmergingHotSpotCells(
    giZScores,
    {gridWidth: 5, gridHeight: 5, sliceCount: 6},
    settings
  );
  const category = Uint32Array.from(cells.category);
  const colors = Uint32Array.from(category, value => {
    const [red, green, blue] = EMERGING_CAPTURE_PALETTE[value];
    return red + 256 * green + 65536 * blue + 16777216 * 255;
  });
  return {
    year,
    month,
    periods,
    binKeys,
    cube,
    invalidCount,
    giZScores,
    category,
    colors,
    trendZ: cells.trendZ,
    trendP: cells.trendP,
    trendS: Int32Array.from(cells.trendS),
    hotSliceCount: Uint32Array.from(cells.hotSliceCount),
    coldSliceCount: Uint32Array.from(cells.coldSliceCount)
  };
}

export function expectEmergingCaptureReference(run: WorkflowIntermediateRun) {
  const expected = computeEmergingCaptureReference();
  const [calendar, periods, cube, emerging, colors] = run.stages;
  const sameBytes = (actual: number[], values: Int32Array | Uint32Array) => {
    expect(actual).toEqual(Array.from(new Uint8Array(values.buffer)));
  };
  sameBytes(calendar.snapshots[0].bytes, expected.year);
  sameBytes(calendar.snapshots[1].bytes, expected.month);
  sameBytes(periods.snapshots[0].bytes, expected.periods);
  sameBytes(cube.snapshots[0].bytes, expected.cube);
  sameBytes(emerging.snapshots[0].bytes, expected.category);
  sameBytes(emerging.snapshots[4].bytes, expected.trendS);
  sameBytes(emerging.snapshots[5].bytes, expected.hotSliceCount);
  sameBytes(emerging.snapshots[6].bytes, expected.coldSliceCount);
  sameBytes(colors.snapshots[0].bytes, expected.colors);
  const expectFloats = (sourceIndex: number, name: string, reference: number[]) => {
    const values = new Float32Array(Uint8Array.from(emerging.snapshots[sourceIndex].bytes).buffer);
    expect(values).toHaveLength(reference.length);
    values.forEach((value, index) => {
      expect(Number.isFinite(value), `${name}[${index}]`).toBe(true);
      expect(Math.abs(value - reference[index]), `${name}[${index}]`).toBeLessThan(2e-4);
    });
  };
  expectFloats(1, 'Gi*', expected.giZScores);
  expectFloats(2, 'trendZ', expected.trendZ);
  expectFloats(3, 'trendP', expected.trendP);
  expect(run.status).toEqual([
    expect.objectContaining({
      stageId: 'slice-range',
      name: 'invalidCount',
      value: expected.invalidCount
    })
  ]);
}
