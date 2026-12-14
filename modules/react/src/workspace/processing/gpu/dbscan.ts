// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation, ToolInput} from '../types';

export const MAXIMUM_CLUSTER_LOCATIONS = 4000;

// The contributor documents a short-distance float32 floor and a strict half-angle limit.
export function supportsClusterRadius(radius: number) {
  return radius >= 0.017 && radius <= 20015;
}

function supportsClusterSelection({layer, rows}: ToolInput) {
  let count = 0;
  for (const row of rows) {
    const geometry = layer.features[row]?.geometry;
    if (geometry?.type === 'Point') count++;
    else if (geometry?.type === 'MultiPoint') count += geometry.coordinates.length;
    else return false;
    if (count > MAXIMUM_CLUSTER_LOCATIONS) return false;
  }
  return true;
}

export function createClusterEngine(footprints: boolean): ToolImplementation {
  return {
    contributors: ['GPUDBSCAN', 'GPUGroupGeometry', 'GPUGroupConvexHull', 'GPUGeometryMeasures'],
    supports: input =>
      supportsClusterRadius(Number(input.values['radius'])) && supportsClusterSelection(input),
    difference:
      'WebGPU supports up to 4,000 locations and uses float32 great-circle distances from 17 m to 20,015 km, so membership can differ near the search radius. The hull lattice can drop nearly collinear vertices, and spherical measurements approximate slanted-edge areas and reject ambiguous half-world edges.',
    async run(input) {
      const {runDBSCAN} = await import('./dbscan-graph');
      return runDBSCAN(input, footprints);
    }
  };
}

export default createClusterEngine(false);
