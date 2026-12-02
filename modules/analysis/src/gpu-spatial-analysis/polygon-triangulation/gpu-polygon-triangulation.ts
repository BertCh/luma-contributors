// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Shared triangulation is owned below the raster and spatial analysis entries.
export {
  GPUPolygonTriangulation,
  GPU_POLYGON_TRIANGULATION_DEFAULT_MAXIMUM_WORK,
  getGPUPolygonTriangulationMaximumNodeCount,
  getPolygonTriangulationIndexCount,
  getPolygonTriangulationNodeCount,
  validatePolygonTriangulationScratch,
  validatePolygonTriangulationWorkLimits
} from '../../analysis-core/polygon-triangulation/gpu-polygon-triangulation';
export type {
  GPUPolygonTriangulationOutput,
  GPUPolygonTriangulationProps
} from '../../analysis-core/polygon-triangulation/gpu-polygon-triangulation';
