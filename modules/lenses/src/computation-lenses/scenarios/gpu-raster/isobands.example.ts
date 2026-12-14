// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUIsobands,
  GPU_ISOBANDS_PARAMETER_LENGTH,
  getGPUIsobandsParameterValues
} from '@luma-contributors/analysis/raster-analysis';

/** Graph, grid and caller-owned views for isobands. */
export type IsobandsExampleInput = {
  graph: GPUCommandGraph;
  grid: GPURasterMetadata;
  /** Elevation in native grid row order. */
  dem: GraphDataView<'float32'>;
  breaks: GraphDataView<'float32'>;
  triangles: GraphDataView<'float32x2'>;
  triangleBands: GraphDataView<'uint32'>;
  count: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
};

/** Adds the recorded isobands computation; returns its owned parameter buffer. */
export async function runExample(device: Device, input: IsobandsExampleInput) {
  const {graph, grid, dem, breaks, triangles, triangleBands, count, overflow} = input;
  // #region example
  const west = grid.affine[2];
  const south = grid.affine[5] + grid.height * grid.affine[4]; // UTM 10N metres
  const parameters = new GPUParameterBuffer(device, {
    id: 'isobands-parameters',
    format: 'float32',
    length: GPU_ISOBANDS_PARAMETER_LENGTH,
    values: getGPUIsobandsParameterValues(
      {breakCount: 7, firstBand: 3, lastBand: 5, localOrigin: [west, south]},
      grid
    )
  });
  graph.add(
    new GPUIsobands({
      grid,
      values: dem, // elevation in metres
      breaks, // 1100, 1200, ... 1700 m: eight bands, three of them emitted
      parameters: parameters.importToGraph(graph),
      output: {triangles, triangleBands, status: {count, overflow}} // vertices relative to the corner
    })
  );
  // #endregion example
  return {parameters};
}
