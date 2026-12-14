// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFeatureCenter, type MapFeature} from '../map/features';
import type {HostSpatialWeights} from '../statistics/spatial-lag';
import {createSphereSearch, measureCenterDistance} from './proximity';

export function createDistanceBandWeights(
  features: readonly MapFeature[],
  meters: number,
  maximumEdges = 1_000_000
): HostSpatialWeights {
  if (!Number.isFinite(meters) || meters <= 0)
    throw new RangeError('Enter a positive radius in meters.');
  if (!Number.isSafeInteger(maximumEdges) || maximumEdges < 0 || maximumEdges > 0xffffffff)
    throw new RangeError('Expected an unsigned 32-bit edge limit.');
  const centers = features.map(getFeatureCenter);
  const offsets = new Uint32Array(features.length + 1);
  const neighbors: number[] = [];
  const search = createSphereSearch(centers);
  const candidates: number[] = [];
  for (const [row, origin] of centers.entries()) {
    const count = search(origin, meters, candidates);
    for (let position = 0; position < count; position++) {
      const other = candidates[position];
      if (other === row || measureCenterDistance(origin, centers[other]) > meters) continue;
      if (neighbors.length >= maximumEdges)
        throw new RangeError(
          `Neighborhood exceeds ${maximumEdges} edges. Reduce the radius or filter the layer.`
        );
      neighbors.push(other);
    }
    offsets[row + 1] = neighbors.length;
  }
  return {offsets, neighbors: Uint32Array.from(neighbors)};
}
