// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const NO_ZONE = 0xffffffff;
export const IGNORED_ZONE = 99;
export const NO_DATA = -9999;

export const SMALL_DISTRIBUTION_SCENE = {
  width: 7,
  height: 3,
  zoneCapacity: 4,
  zones: Uint32Array.of(
    1,
    0,
    1,
    3,
    0,
    1,
    0,
    1,
    0,
    0,
    1,
    0,
    1,
    1,
    0,
    9,
    IGNORED_ZONE,
    NO_ZONE,
    0,
    2,
    2
  ),
  values: Float32Array.of(
    8,
    -8,
    2,
    9,
    0,
    8,
    -8,
    2,
    -0,
    4,
    10,
    12,
    NaN,
    Infinity,
    NO_DATA,
    7,
    7,
    7,
    0,
    -2,
    4
  ),
  mask: Uint32Array.of(1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
  edges: Float32Array.of(-8, 0, 4, 10),
  ignoredZone: IGNORED_ZONE,
  noDataValue: NO_DATA
};

export type DistributionScene = {
  width: number;
  height: number;
  zoneCapacity: number;
  zones: Uint32Array;
  values: Float32Array;
  mask: Uint32Array;
  edges: Float32Array;
  ignoredZone?: number;
  noDataValue?: number;
  scale?: number;
  offset?: number;
};

/** Inputs whose float32 metadata rounding changes a cell's acceptance or value. */
export const METADATA_ROUNDING_SCENES = [
  {
    width: 1,
    height: 1,
    zoneCapacity: 1,
    zones: Uint32Array.of(0),
    values: Float32Array.of(0.1),
    mask: Uint32Array.of(1),
    edges: Float32Array.of(-1, 1),
    noDataValue: 0.1
  },
  {
    width: 1,
    height: 1,
    zoneCapacity: 1,
    zones: Uint32Array.of(0),
    values: Float32Array.of(1),
    mask: Uint32Array.of(1),
    edges: Float32Array.of(-1, 1),
    scale: 1 + 2 ** -25,
    offset: -1
  },
  {
    width: 1,
    height: 1,
    zoneCapacity: 1,
    zones: Uint32Array.of(0),
    values: Float32Array.of(1),
    mask: Uint32Array.of(1),
    edges: Float32Array.of(-1, 1),
    offset: -1 + 2 ** -26
  }
] satisfies DistributionScene[];

export function computeDistributionOnCPU(scene: DistributionScene, inputIncomplete = 0) {
  const {zoneCapacity, zones, values, mask, edges} = scene;
  const ignoredZone = scene.ignoredZone ?? NO_ZONE;
  const noDataValue = scene.noDataValue === undefined ? undefined : Math.fround(scene.noDataValue);
  const scale = Math.fround(scene.scale ?? 1);
  const offset = Math.fround(scene.offset ?? 0);
  const binCount = edges.length - 1;
  const members: number[][] = Array.from({length: zoneCapacity}, () => []);
  const histogram = new Array<number>(zoneCapacity * binCount).fill(0);
  const median = new Array<number>(zoneCapacity).fill(NaN);
  const majority = new Array<number>(zoneCapacity).fill(NaN);
  const validity = new Array<number>(zoneCapacity).fill(0);
  const validCount = new Array<number>(zoneCapacity).fill(inputIncomplete ? NO_ZONE : 0);
  const invalidInput = Number(
    edges.some((edge, index) => !Number.isFinite(edge) || (index > 0 && edge <= edges[index - 1]))
  );
  let overflow = 0;
  for (const [index, zone] of zones.entries()) {
    if (zone === ignoredZone) continue;
    if (zone >= zoneCapacity) {
      overflow = 1;
      continue;
    }
    if (inputIncomplete || mask[index] === 0) continue;
    const rawValue = values[index];
    if (!Number.isFinite(rawValue) || rawValue === noDataValue) continue;
    const value = Math.fround(rawValue * scale + offset);
    if (Number.isFinite(value)) members[zone].push(value === 0 ? 0 : value);
  }
  for (const [zone, samples] of members.entries()) {
    if (samples.length === 0) continue;
    validCount[zone] = samples.length;
    validity[zone] = 1;
    const frequencies = new Map<number, number>();
    for (const value of samples) {
      frequencies.set(value, (frequencies.get(value) ?? 0) + 1);
      // Direct interval comparison is independent of the GPU key searches.
      for (let bin = 0; bin < binCount; bin++) {
        if (
          value >= edges[bin] &&
          (value < edges[bin + 1] || (bin === binCount - 1 && value === edges[bin + 1]))
        ) {
          histogram[zone * binCount + bin]++;
        }
      }
    }
    const modes = [...frequencies.entries()].sort(
      ([firstValue, firstCount], [secondValue, secondCount]) =>
        secondCount - firstCount || firstValue - secondValue
    );
    majority[zone] = modes[0][0];
    samples.sort((first, second) => first - second);
    const middle = Math.floor(samples.length / 2);
    const middleValue =
      samples.length % 2 === 0
        ? Math.fround((samples[middle - 1] + samples[middle]) / 2)
        : samples[middle];
    median[zone] = middleValue === 0 ? 0 : middleValue;
  }
  if (invalidInput || inputIncomplete) histogram.fill(NO_ZONE);
  const complete = Number(!(overflow || invalidInput || inputIncomplete));
  return {
    histogram,
    median,
    majority,
    validity,
    validCount,
    overflow,
    invalidInput,
    inputIncomplete,
    complete
  };
}
