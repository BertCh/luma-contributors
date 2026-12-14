// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUTerrainFlowFieldParameterValues,
  GPUTerrainFlowField,
  GPU_TERRAIN_FLOW_FIELD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

/** Graph, grid and caller-owned views the example wires together. */
export type TerrainFlowFieldExampleInput = {
  graph: GPUCommandGraph;
  grid: GPURasterMetadata;
  dem: GraphDataView<'float32'>;
  velocities: GraphDataView<'float32x2'>;
};

/** Adds the terrain-following wind of `dem` to `graph`; returns the parameter buffer to destroy. */
export async function runExample(device: Device, input: TerrainFlowFieldExampleInput) {
  const {graph, grid, dem, velocities} = input;
  // #region example
  const speed = 8 * Math.SQRT1_2; // 8 m/s from the south-west, toward the north-east
  const parameters = new GPUParameterBuffer(device, {
    id: 'flow-field-parameters',
    format: 'float32',
    length: GPU_TERRAIN_FLOW_FIELD_PARAMETER_LENGTH,
    values: getGPUTerrainFlowFieldParameterValues({wind: [speed, -speed]}, grid) // x east, y south
  });
  graph.add(
    new GPUTerrainFlowField({
      grid, // 64 × 64 cells of 120 m, UTM 10N
      elevation: makeGPURasterBand(dem, grid),
      parameters: parameters.importToGraph(graph),
      output: {velocities} // (u, v) in m/s, raster frame
    })
  );
  // #endregion example
  return {parameters};
}
