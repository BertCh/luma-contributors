// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPUTerrainLineOfSight,
  GPU_TERRAIN_LINE_OF_SIGHT_PARAMETER_LENGTH,
  getGPUTerrainLineOfSightParameterValues
} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

/** Graph, grid and caller-owned views used by this example. */
export type TerrainLineOfSightExampleInput = {
  graph: GPUCommandGraph;
  grid: GPURasterMetadata;
  dem: GraphDataView<'float32'>;
  pairs: GraphDataView<'float32x4'>;
  visibility: GraphDataView<'uint32'>;
  clearance: GraphDataView<'float32'>;
};

/** Adds the terrain computation and returns its parameter buffer for disposal. */
export async function runExample(device: Device, input: TerrainLineOfSightExampleInput) {
  const {graph, grid, dem, pairs, visibility, clearance} = input;
  // #region example
  const parameters = new GPUParameterBuffer(device, {
    id: 'terrain-line-of-sight-parameters',
    format: 'float32',
    length: GPU_TERRAIN_LINE_OF_SIGHT_PARAMETER_LENGTH,
    values: getGPUTerrainLineOfSightParameterValues(
      {observerHeight: 1.7, curvatureCoefficient: 6.8278187e-8},
      grid
    )
  });
  graph.add(
    new GPUTerrainLineOfSight({
      grid,
      elevation: makeGPURasterBand(dem, grid),
      cellSizeMode: 'uniform',
      pairs,
      parameters: parameters.importToGraph(graph),
      output: {visibility, clearance}
    })
  );
  // #endregion example
  return {parameters};
}
