// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUChunkedSpatialWeightsAlgebra,
  GPUSpatialWeightsAlgebra,
  type GPUChunkedSpatialWeights,
  type GPUChunkedSpatialWeightsOutput,
  type GPUSpatialWeights,
  type GPUSpatialWeightsProducerOutput
} from '@luma-contributors/analysis/gpu-spatial-analysis';

/** Apply the same global mask to two storage layouts of one matrix. */
export async function runExample(
  graph: GPUCommandGraph,
  input: {
    chunkedWeights: GPUChunkedSpatialWeights;
    wholeWeights: GPUSpatialWeights;
    mask: GraphDataView<'uint32'>;
    chunkedOutput: GPUChunkedSpatialWeightsOutput;
    wholeOutput: GPUSpatialWeightsProducerOutput;
  }
) {
  const {chunkedWeights, wholeWeights, mask, chunkedOutput, wholeOutput} = input;
  // #region example
  // Both layouts share a mask in global row order. Each chunk has its own CSR destination.
  const chunked = new GPUChunkedSpatialWeightsAlgebra({
    id: 'chunked',
    operation: 'subgraph',
    weights: chunkedWeights,
    mask,
    output: chunkedOutput
  });
  const whole = new GPUSpatialWeightsAlgebra({
    id: 'whole',
    operation: 'subgraph',
    weights: wholeWeights,
    mask,
    output: wholeOutput
  });
  graph.add(chunked);
  graph.add(whole);
  // #endregion example
  return {chunked, whole};
}
