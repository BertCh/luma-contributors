// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The edge-slab index moved to `utils/` so lower layers (pair statistics, study windows) can use it.
export {
  POLYGON_EDGE_SLAB_DEFAULT_MINIMUM_VERTEX_COUNT,
  POLYGON_EDGE_SLAB_MAXIMUM_SLABS,
  POLYGON_EDGE_SLAB_PARAMS_STRIDE,
  getPolygonEdgeSlabBindings,
  getPolygonEdgeSlabLoopWGSL,
  getPolygonEdgeSlabNodes,
  getPolygonEdgeSlabQueryWGSL
} from '../../analysis-core/kernels/polygon-edge-slabs';
export type {
  PolygonEdgeSlabLoopOptions,
  PolygonEdgeSlabNodes,
  PolygonEdgeSlabOwner,
  PolygonEdgeSlabProps,
  PolygonEdgeSlabStorage,
  PolygonEdgeSlabs
} from '../../analysis-core/kernels/polygon-edge-slabs';
