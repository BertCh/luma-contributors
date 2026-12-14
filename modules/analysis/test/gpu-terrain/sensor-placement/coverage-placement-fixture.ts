// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUViewshedCoveragePlacementOutput} from '../../../src/gpu-terrain/sensor-placement/gpu-viewshed-coverage-placement';
import {
  GPU_TERRAIN_VISIBILITY,
  getGPUTerrainViewshedParameterValues,
  getGPUTerrainViewshedToleranceParameterValues
} from '../../../src/gpu-terrain/terrain-analysis/gpu-terrain-viewshed';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';

export function makeCoverageOutputs(
  view: <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  targetCount: number,
  selectionCapacity: number
): GPUViewshedCoveragePlacementOutput {
  return {
    ids: view('ids', 'uint32', selectionCapacity),
    marginalGains: view('marginalGains', 'float32', selectionCapacity),
    coveredWeight: view('coveredWeight', 'float32', 1),
    coverageCounts: view('coverageCounts', 'uint32', targetCount),
    status: {
      count: view('count', 'uint32', 1),
      requiredCount: view('requiredCount', 'uint32', 1),
      overflow: view('overflow', 'uint32', 1),
      complete: view('complete', 'uint32', 1),
      iterationCount: view('iterationCount', 'uint32', 1),
      converged: view('converged', 'uint32', 1),
      iterationLimitReached: view('iterationLimitReached', 'uint32', 1),
      approximation: view('approximation', 'uint32', 1),
      invalidCount: view('invalidCount', 'uint32', 1)
    }
  };
}

export function makeAsymmetricTerrainFixture() {
  const grid = makeGPURasterMetadata({width: 5, height: 2, origin: [10, 20]});
  // From [0, 0], the ridge hides the next two cells and grazes the last cell of the top row.
  // From [4, 1], it hides the top-left corner. The bottom row remains visible from both sites.
  const heights = new Float32Array([0, 0.75, 0, 0, 0, 0, 0, 0, 0, 0]);
  const observers = [
    [0, 0],
    [4, 1]
  ] as const;
  const parameters = observers.map(observer =>
    getGPUTerrainViewshedParameterValues({observer, observerHeight: 1}, grid)
  );
  const tolerance = getGPUTerrainViewshedToleranceParameterValues({toleranceMeters: 0.2});
  const {visible, hidden, marginal} = GPU_TERRAIN_VISIBILITY;
  const codesByCandidate = [
    [visible, visible, hidden, hidden, marginal, visible, visible, visible, visible, visible],
    [hidden, visible, visible, visible, visible, visible, visible, visible, visible, visible]
  ];
  const targetsByCandidate = [
    [0, 1, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 5, 6, 7, 8, 9]
  ];
  const packedMasks = [0x3e3, 0x3fe];
  return {grid, heights, parameters, tolerance, codesByCandidate, targetsByCandidate, packedMasks};
}
