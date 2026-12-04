// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeResistanceCellCurrentsOnCPU} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  getWildlifeGridCells,
  WILDLIFE_CELL_COUNT,
  WILDLIFE_CORRIDOR_THRESHOLD,
  WILDLIFE_JOURNEY_ID
} from './wildlife-grid';

export function resolveWildlifeCircuit(
  edges: Uint32Array,
  conductances: Float32Array,
  source: number,
  sink: number
) {
  const result = computeResistanceCellCurrentsOnCPU({
    id: WILDLIFE_JOURNEY_ID,
    vertexCount: WILDLIFE_CELL_COUNT,
    edges,
    conductances,
    source,
    sink,
    maximumIterations: 64,
    tolerance: 1e-10
  });
  const corridor = getWildlifeGridCells().filter(
    ({cell}) => result.cellCurrents[cell] >= WILDLIFE_CORRIDOR_THRESHOLD
  );
  return {...result, corridor};
}
