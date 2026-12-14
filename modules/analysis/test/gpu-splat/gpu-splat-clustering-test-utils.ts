// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUSplatClusteringProps,
  GPUSplatClusteringStatus
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

type Format = 'float32' | 'float32x3' | 'float32x4' | 'uint32' | 'unorm8x4';
type MakeView = <ViewFormat extends Format>(
  format: ViewFormat,
  length: number
) => GraphDataView<ViewFormat>;

/** Creates every scalar output on its own buffer. */
export function makeClusteringStatus(
  getScalar: () => GraphDataView<'uint32'>
): GPUSplatClusteringStatus {
  return {
    clusterCount: getScalar(),
    iterationCount: getScalar(),
    converged: getScalar(),
    iterationLimitReached: getScalar(),
    invalidCount: getScalar(),
    candidateOverflow: getScalar()
  };
}

/** Declares a clustering fixture with all optional rule columns and all result views. */
export function makeClusteringProps(
  view: MakeView,
  rowCount: number,
  capacity: number
): GPUSplatClusteringProps {
  return {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      colors: view('unorm8x4', rowCount),
      semanticIds: view('uint32', rowCount),
      mask: view('uint32', rowCount)
    },
    neighbors: {
      counts: view('uint32', rowCount),
      indices: view('uint32', rowCount * capacity),
      squaredDistances: view('float32', rowCount * capacity),
      capacity
    },
    output: {
      labels: view('uint32', rowCount),
      clusterSizes: view('uint32', rowCount),
      denseLabels: view('uint32', rowCount),
      rowStatus: view('uint32', rowCount),
      status: makeClusteringStatus(() => view('uint32', 1))
    }
  };
}
