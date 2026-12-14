// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPURasterZonalStatistics,
  makeGPURasterBand
} from '@luma-contributors/analysis/raster-analysis';

/** Graph, grid and caller-owned views for raster-zonal-statistics. */
export type RasterZonalStatisticsExampleInput = {
  graph: GPUCommandGraph;
  grid: GPURasterMetadata;
  dem: GraphDataView<'float32'>;
  zones: GraphDataView<'uint32'>;
  cellCount: GraphDataView<'uint32'>;
  mean: GraphDataView<'float32'>;
  minimum: GraphDataView<'float32'>;
  maximum: GraphDataView<'float32'>;
};

/** Adds the recorded raster-zonal-statistics computation; it owns no extra resources. */
export async function runExample(device: Device, input: RasterZonalStatisticsExampleInput) {
  const {graph, grid, dem, zones, cellCount, mean, minimum, maximum} = input;
  // #region example
  graph.add(
    new GPURasterZonalStatistics({
      grid, // 64 × 64 cells of 120 m
      zones, // dense zone ID per cell: 0 tree, 1 grass, 2 crop, 3 built-up, 4 water
      values: makeGPURasterBand(dem, grid), // elevation in metres
      zoneCapacity: 5, // one output row per zone
      output: {cellCount, mean, minimum, maximum} // elevation in metres per zone
    })
  );
  // #endregion example
  return {};
}
