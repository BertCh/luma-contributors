// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Shared triangulation is owned below the raster and spatial analysis entries.
export {
  GPU_POLYGON_TRIANGULATION_DEFAULT_MONOTONE_MINIMUM_VERTICES,
  GPU_POLYGON_TRIANGULATION_MONOTONE_BYTES_PER_VERTEX,
  getGPUPolygonTriangulationMonotoneMaximumVertexCount,
  getMonotoneJumpPairCount,
  getMonotoneTriangulationNodes,
  validatePolygonTriangulationMonotoneCapacity
} from '../../analysis-core/polygon-triangulation/polygon-triangulation-monotone';
export type {
  MonotoneStep,
  MonotoneStepRecorder,
  MonotoneTriangulationProps
} from '../../analysis-core/polygon-triangulation/polygon-triangulation-monotone';
