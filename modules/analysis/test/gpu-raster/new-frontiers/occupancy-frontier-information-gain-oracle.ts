// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterFrontierInformationGainOptions} from '../../../src/raster-analysis/connected-components/frontiers/occupancy-frontier-information-gain-parameters';
import type {FrontierScene} from './occupancy-frontiers-oracle';

export type RayOffset = readonly [column: number, row: number];
export type Sensor = Pick<
  GPURasterFrontierInformationGainOptions,
  'maximumRayOffset' | 'sensorRule'
> & {
  rayOffsets: readonly RayOffset[];
};
export type GainScene = Omit<FrontierScene, 'occupancy'> & {occupancy: Uint32Array | Int32Array};

/** Enumerate boundary events at integer-scaled times, then collect unknown cells in a set per origin. */
export function scoreFrontiersOnCPU(
  scene: GainScene,
  representatives: readonly number[],
  {maximumRayOffset, rayOffsets, sensorRule}: Sensor,
  regionComplete = true
) {
  const {width, height, occupancy, validity, noDataValue} = scene;
  const signed = occupancy instanceof Int32Array;
  const boundedRays = rayOffsets.filter(ray =>
    ray.every(offset => Math.abs(offset) <= maximumRayOffset)
  );
  const invalidCount = rayOffsets.length - boundedRays.length;
  const scores = representatives.map(representative => {
    const unknownCells = new Set<number>();
    for (const [columnOffset, rowOffset] of boundedRays) {
      const columnDistance = Math.abs(columnOffset);
      const rowDistance = Math.abs(rowOffset);
      // Multiply times by 2 * max(1, columnDistance) * max(1, rowDistance).
      // Events at the same exact time combine into a diagonal step.
      const events = new Map<number, [number, number]>();
      for (let column = 0; column < columnDistance; column++) {
        const time = (2 * column + 1) * Math.max(rowDistance, 1);
        events.set(time, [Math.sign(columnOffset), 0]);
      }
      for (let row = 0; row < rowDistance; row++) {
        const time = (2 * row + 1) * Math.max(columnDistance, 1);
        events.set(time, [events.get(time)?.[0] ?? 0, Math.sign(rowOffset)]);
      }
      let column = representative % width;
      let row = Math.floor(representative / width);
      for (const [, [columnStep, rowStep]] of [...events].sort(
        ([first], [second]) => first - second
      )) {
        column += columnStep;
        row += rowStep;
        if (column < 0 || column >= width || row < 0 || row >= height) break;
        const index = row * width + column;
        const value = occupancy[index];
        const unknown =
          validity?.[index] === 0 || (!signed && (value === 0xffffffff || value === noDataValue));
        if (unknown) {
          unknownCells.add(index);
          if (sensorRule === 'first-unknown') break;
        } else if (signed ? value >= 0 : value !== 0) {
          break;
        }
      }
    }
    return unknownCells.size;
  });
  const maximum = Math.max(-1, ...scores);
  const winners = representatives.filter((_, row) => scores[row] === maximum);
  return {
    scores,
    bestRepresentative: Math.min(0xffffffff, ...winners),
    status: {complete: Number(regionComplete && invalidCount === 0), invalidCount}
  };
}
