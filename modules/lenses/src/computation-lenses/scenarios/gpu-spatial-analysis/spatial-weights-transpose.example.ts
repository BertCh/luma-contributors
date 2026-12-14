// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {assert, Buffer, type Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUContiguityWeights,
  GPUSpatialWeightsSummary,
  GPUSpatialWeightsTransform,
  GPUSpatialWeightsTranspose,
  type GPUContiguityWeightsProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

/** Runs the public-API example used by this weights card. */
export async function runExample(
  device: Device,
  input: {
    graph: GPUCommandGraph;
    tracts: GPUContiguityWeightsProps['polygons'] & {positions: GraphDataView<'float32x2'>};
    values: GraphDataView<'float32'>;
    searchParameters: GraphDataView<'float32'>;
    colorParameters: GraphDataView<'uint32'>;
  }
) {
  const {graph, tracts} = input;
  // Inputs and outputs must belong to this device.
  assert(graph.device === device);
  const count = tracts.featureOffsets.length - 1;
  const capacity = 32768;
  const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
  const createFloat = (name: string, length = count) =>
    createTransientView(graph, name, 'float32', length, usage);
  const createInteger = (name: string, length = count) =>
    createTransientView(graph, name, 'uint32', length, usage);
  const createWeights = (prefix: string) => ({
    offsets: createInteger(`${prefix}RowOffsets`, count + 1),
    neighbors: createInteger(`${prefix}Neighbors`, capacity),
    weights: createFloat(`${prefix}Values`, capacity)
  });
  const sourceOutput = {
    ...createWeights('sourceWeights'),
    status: {overflow: createInteger('sourceWeightsOverflow', 1)}
  };
  const weightOutput = createWeights('weights');
  const statistics = createFloat('statistics', 3);
  const counts = createInteger('counts', 6);
  const neighborCounts = createInteger('neighborCounts');
  const summaryOutput = {statistics, counts, cardinality: neighborCounts};
  // #region example
  const queen = new GPUContiguityWeights({
    polygons: tracts,
    criterion: 'queen',
    output: sourceOutput
  });
  graph.add(queen);
  const row = new GPUSpatialWeightsTransform({weights: queen.outputWeights, operation: 'row'});
  graph.add(row);
  const transpose = new GPUSpatialWeightsTranspose({
    weights: row.outputWeights,
    output: weightOutput
  });
  graph.add(transpose);
  const weights = transpose.outputWeights;
  const {offsets: weightsRowOffsets, neighbors: weightsNeighbors, weights: weightsValues} = weights;
  // #endregion example
  graph.add(new GPUSpatialWeightsSummary({weights, output: summaryOutput}));
  return {
    graph,
    weights,
    views: {
      weightsRowOffsets,
      weightsNeighbors,
      weightsValues,
      weightsOverflow: weights.status!.overflow!,
      weightsCandidateOverflow: weights.status!.candidateOverflow!,
      statistics: statistics,
      counts: counts,
      neighborCounts: neighborCounts,
      sourceWeightsRowOffsets: sourceOutput.offsets,
      sourceWeightsValues: sourceOutput.weights,
      sourceWeightsOverflow: sourceOutput.status.overflow
    }
  };
}
