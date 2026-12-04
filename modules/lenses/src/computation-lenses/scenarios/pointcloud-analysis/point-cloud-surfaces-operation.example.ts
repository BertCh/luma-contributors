// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUPointCloudSurfacesOperation,
  type PointCloudSurfacesOperationProps
} from '@luma-contributors/analysis/pointcloud-analysis';

/** Adds the named operation to a graph with declared point and raster values. */
export async function runExample(graph: GPUGraph, props: PointCloudSurfacesOperationProps) {
  // #region example
  // Bind classified XYZ in the grid's local frame. Read each raster with its validity vector.
  const surfaces = new GPUPointCloudSurfacesOperation(props);
  graph.add(surfaces);
  // #endregion example
  return surfaces;
}
