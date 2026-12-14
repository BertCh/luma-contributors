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
import {GPUTrajectoryRecursions} from '@luma-contributors/analysis/gpu-spatial-analysis';

export async function runExample(
  graph: GPUCommandGraph,
  tracks: GPUTrajectoryGeometryFields & {spatialContext?: GPUSpatialContext},
  radii: GraphDataView<'float32'>,
  maximumTrackSegments: number
) {
  const rowCount = tracks.positions.length * radii.length;
  const output = {
    revisits: createTransientView(graph, 'revisits', 'uint32', rowCount),
    residenceTimes: createTransientView(graph, 'residenceTimes', 'float32', rowCount),
    firstPassageTimes: createTransientView(graph, 'firstPassageTimes', 'float32', rowCount),
    firstPassageCensored: createTransientView(graph, 'firstPassageCensored', 'uint32', rowCount),
    status: {candidateOverflow: createTransientView(graph, 'candidateOverflow', 'uint32', 1)}
  };
  // #region example
  // Each output row describes the fix's own track within the chosen radius.
  graph.add(
    new GPUTrajectoryRecursions({
      ...tracks,
      radii,
      maximumTrackSegments,
      output
    })
  );
  // #endregion example
  return output;
}
