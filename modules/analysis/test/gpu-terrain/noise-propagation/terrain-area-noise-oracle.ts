// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeTerrainNoise,
  makeSpectra,
  type TerrainNoiseOracleInput
} from './terrain-noise-oracle';

export type TerrainAreaNoiseInput = TerrainNoiseOracleInput & {
  sourceAreaWeights: Float32Array;
};

/** Keeps direct linear-energy sums representable in float64 with float32 weights and 256 elements. */
const MAXIMUM_ORACLE_LEVEL_MAGNITUDE = 2_000;

/**
 * Small-fixture reference. Run the independent point oracle per element, then integrate linearly.
 * Finite unweighted received levels must be within ±2,000 dB(A). This fixture limit is separate
 * from the GPU range. Silence is represented by -Infinity and unresolved paths by NaN.
 */
export function computeTerrainAreaNoise(input: TerrainAreaNoiseInput): {
  levels: number[];
  validity: number[];
  unresolvedCount: number;
} {
  const {sourceAreaWeights} = input;
  const elementLevels = Array.from(sourceAreaWeights, (_, element) =>
    computeTerrainNoise({
      ...input,
      sourcePositions: input.sourcePositions.subarray(3 * element, 3 * (element + 1)),
      sourceSoundPowerLevels: input.sourceSoundPowerLevels.subarray(8 * element, 8 * (element + 1))
    })
  );
  let unresolvedCount = 0;
  const validity: number[] = [];
  const levels = Array.from({length: input.width * input.height}, (_, receiver) => {
    let energy = 0;
    let resolved = true;
    for (const [element, weight] of sourceAreaWeights.entries()) {
      const level = elementLevels[element][receiver];
      if (!Number.isFinite(weight) || weight < 2 ** -126 || Number.isNaN(level)) {
        unresolvedCount++;
        resolved = false;
      } else if (level !== -Infinity) {
        if (Math.abs(level) > MAXIMUM_ORACLE_LEVEL_MAGNITUDE) {
          throw new RangeError(
            `computeTerrainAreaNoise received level must be within ±${MAXIMUM_ORACLE_LEVEL_MAGNITUDE} dB(A)`
          );
        }
        energy += weight * 10 ** (level / 10);
      }
    }
    validity.push(Number(resolved));
    return resolved ? 10 * Math.log10(energy) : NaN;
  });
  return {levels, validity, unresolvedCount};
}

/** A unit-area patch split between points equidistant from the central receiver. */
export function makeFlatAreaNoiseInput(): TerrainAreaNoiseInput {
  return {
    width: 3,
    height: 1,
    cellSize: [10, 1],
    elevation: new Float32Array(3),
    sourcePositions: Float32Array.of(0, 0, 1, 2, 0, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}, {1000: 100}),
    sourceAreaWeights: Float32Array.of(0.25, 0.75),
    atmosphericAbsorption: new Float32Array(8),
    receiverHeight: 1,
    groundFactor: 0,
    maximumProfileSamples: 8
  };
}

/** With a thin barrier only in the left element's path to the middle receiver. */
export function makeScreenedAreaNoiseInput(): TerrainAreaNoiseInput {
  return {
    ...makeFlatAreaNoiseInput(),
    width: 5,
    cellSize: [400, 1],
    elevation: new Float32Array(5),
    barrierHeight: Float32Array.of(0, 80, 0, 0, 0),
    sourcePositions: Float32Array.of(0, 0, 1, 4, 0, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}, {2000: 106})
  };
}

/** A single unit-area element at the left endpoint, with 1 m source and receiver heights. */
export function makeSingleElementNoiseInput(elevation: Float32Array): TerrainAreaNoiseInput {
  return {
    ...makeFlatAreaNoiseInput(),
    width: elevation.length,
    elevation,
    sourcePositions: Float32Array.of(0, 0, 1),
    sourceSoundPowerLevels: makeSpectra({1000: 100}),
    sourceAreaWeights: Float32Array.of(1)
  };
}
