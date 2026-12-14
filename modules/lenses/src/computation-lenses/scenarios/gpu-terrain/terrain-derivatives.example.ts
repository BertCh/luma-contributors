// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPUTerrainDerivatives,
  getGPUTerrainDerivativesParameterValues,
  GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

/** Graph, grid and caller-owned views the example wires together. */
export type TerrainDerivativesExampleInput = {
  graph: GPUCommandGraph;
  grid: GPURasterMetadata;
  dem: GraphDataView<'float32'>;
  slope: GraphDataView<'float32'>;
  aspect: GraphDataView<'float32'>;
  hillshade: GraphDataView<'float32'>;
};

/** Adds Horn slope, aspect and hillshade of `dem` to `graph`; returns the parameter buffer to destroy. */
export async function runExample(device: Device, input: TerrainDerivativesExampleInput) {
  const {graph, grid, dem, slope, aspect, hillshade} = input;
  // #region example
  const parameters = new GPUParameterBuffer(device, {
    id: 'derivatives-parameters',
    format: 'float32',
    length: GPU_TERRAIN_DERIVATIVES_PARAMETER_LENGTH,
    values: getGPUTerrainDerivativesParameterValues(
      {azimuthDegrees: 315, altitudeDegrees: 45},
      grid
    )
  });
  graph.add(
    new GPUTerrainDerivatives({
      grid, // 64 × 64 cells of 120 m, UTM 10N
      elevation: makeGPURasterBand(dem, grid),
      parameters: parameters.importToGraph(graph),
      // borderMode defaults to 'one-sided': the outer ring uses second-order one-sided
      // differences, exact on a plane ('clamp' halves the gradient across the edge).
      output: {slope, aspect, hillshade} // degrees, degrees from north, 0–1
    })
  );
  // #endregion example
  return {parameters};
}
