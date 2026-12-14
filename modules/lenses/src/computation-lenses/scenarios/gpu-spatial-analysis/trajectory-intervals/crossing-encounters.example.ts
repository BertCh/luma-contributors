// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUSpatialContext,
  GPUTrajectoryGeometryFields
} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTrajectoryClosestApproach,
  type GPUTrajectoryClosestApproachProps
} from '@luma-contributors/analysis/gpu-spatial-analysis';

export async function runExample(
  graph: GPUCommandGraph,
  tracks: GPUTrajectoryGeometryFields & {spatialContext?: GPUSpatialContext},
  distance: GraphDataView<'float32'>,
  settings: Pick<
    GPUTrajectoryClosestApproachProps,
    'cellSize' | 'timeCellSize' | 'entryCapacity' | 'hitCapacity'
  > & {pairCapacity: number}
) {
  const {pairCapacity, cellSize, timeCellSize, entryCapacity, hitCapacity} = settings;
  const output = {
    pairs: {
      ids: createTransientView(graph, 'pairTracks', 'uint32', pairCapacity),
      partners: createTransientView(graph, 'pairPartners', 'uint32', pairCapacity),
      minimumDistances: createTransientView(graph, 'minimumDistances', 'float32', pairCapacity),
      firstTimes: createTransientView(graph, 'firstTimes', 'float32', pairCapacity),
      closestTimes: createTransientView(graph, 'closestTimes', 'float32', pairCapacity),
      durations: createTransientView(graph, 'durations', 'float32', pairCapacity),
      status: {
        count: createTransientView(graph, 'pairCount', 'uint32', 1),
        requiredCount: createTransientView(graph, 'pairRequiredCount', 'uint32', 1),
        overflow: createTransientView(graph, 'pairOverflow', 'uint32', 1)
      }
    },
    status: {
      entryOverflow: createTransientView(graph, 'entryOverflow', 'uint32', 1),
      hitOverflow: createTransientView(graph, 'hitOverflow', 'uint32', 1),
      candidateOverflow: createTransientView(graph, 'candidateOverflow', 'uint32', 1)
    }
  };
  // #region example
  // Read pairs and both scratch overflow flags after graph execution.
  graph.add(
    new GPUTrajectoryClosestApproach({
      ...tracks,
      distance,
      cellSize,
      timeCellSize,
      entryCapacity,
      hitCapacity,
      output
    })
  );
  // #endregion example
  return output;
}
