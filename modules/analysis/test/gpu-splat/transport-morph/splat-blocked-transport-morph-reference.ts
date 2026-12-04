// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatTransportBlock} from '../../../src/splat-analysis/transport-morph/blocked/gpu-splat-blocked-transport-morph';
import {
  isEligibleSplat,
  rectangularScenes,
  splat,
  type ReferenceSplat
} from './splat-transport-morph-reference';

/** Float64 mass constraints, independent of Sinkhorn and the GPU pair layout. */
export function referenceBlockedMarginals(
  source: readonly ReferenceSplat[],
  destination: readonly ReferenceSplat[],
  blocks: readonly GPUSplatTransportBlock[]
) {
  const sourceTotal = source.filter(isEligibleSplat).length;
  const destinationTotal = destination.filter(isEligibleSplat).length;
  let sourceStart = 0;
  let destinationStart = 0;
  return blocks.map(({sourceCount, destinationCount}) => {
    const sourceRows = source.slice(sourceStart, sourceStart + sourceCount);
    const destinationRows = destination.slice(
      destinationStart,
      destinationStart + destinationCount
    );
    sourceStart += sourceCount;
    destinationStart += destinationCount;
    const eligibleSource = sourceRows.filter(isEligibleSplat).length;
    const eligibleDestination = destinationRows.filter(isEligibleSplat).length;
    const sourceMass = sourceTotal ? eligibleSource / sourceTotal : 0;
    const destinationMass = destinationTotal ? eligibleDestination / destinationTotal : 0;
    const matchedMass = Math.min(sourceMass, destinationMass);
    return {
      source: sourceRows,
      destination: destinationRows,
      sourceMass,
      destinationMass,
      matchedMass,
      sourceUnmatchedMass: sourceMass - matchedMass,
      destinationUnmatchedMass: destinationMass - matchedMass,
      sourceMarginal: sourceRows.map(row =>
        isEligibleSplat(row) ? matchedMass / eligibleSource : 0
      ),
      destinationMarginal: destinationRows.map(row =>
        isEligibleSplat(row) ? matchedMass / eligibleDestination : 0
      )
    };
  });
}

/** The 9-by-10 block crosses both tile axes with distinct edge costs and covariances. */
export function tiledTransportScenes() {
  const rectangular = rectangularScenes();
  return {
    source: [
      ...Array.from({length: 9}, (_, row) => splat([(row - 4) / 4, 0, 0], {opacity: 0.5})),
      ...rectangular.source,
      splat([0, 2, 0])
    ],
    destination: [
      ...Array.from({length: 8}, (_, row) =>
        splat([(row - 4) / 4, (row - 4) / 2, 0], {opacity: 0.25})
      ),
      splat([1.5, 2, 0], {scale: [1.5, 0.75, 1.25], opacity: 0.25}),
      splat([-1.5, 2.5, 0], {scale: [0.75, 1.5, 2], opacity: 0.25}),
      ...rectangular.destination,
      splat([0, 0, 0]),
      splat([0, 0, 0], {mask: 0, scale: [-1, 1, 1]})
    ],
    blocks: [
      {sourceCount: 9, destinationCount: 10},
      {sourceCount: 2, destinationCount: 3},
      {sourceCount: 1, destinationCount: 0},
      {sourceCount: 0, destinationCount: 2}
    ]
  };
}

export function sumMass(values: readonly number[]): number {
  return values.reduce((sum, value) => sum + value, 0);
}
