// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH,
  type GPUSplatVoxelMergeProps
} from '@luma-contributors/analysis/splat-analysis';

type MergeViewFormat = 'float32x3' | 'float32x4' | 'float32' | 'uint32';

/** Declaration-only fixture covering every optional scene and output column. */
export function makeMergeProps(
  view: <Format extends MergeViewFormat>(format: Format, length: number) => GraphDataView<Format>,
  rows = 4,
  capacity = 2
): GPUSplatVoxelMergeProps {
  const status = () => view('uint32', 1);
  return {
    grid: {origin: [-1, -1, -1], cellSize: 2, dimensions: [2, 1, 1]},
    parameters: view('float32', GPU_SPLAT_VOXEL_MERGE_PARAMETER_LENGTH),
    outputCapacity: capacity,
    scene: {
      positions: view('float32x3', rows),
      scales: view('float32x3', rows),
      rotations: view('float32x4', rows),
      opacities: view('float32', rows),
      mask: view('uint32', rows),
      colors: view('float32x4', rows),
      semanticIds: view('uint32', rows)
    },
    output: {
      positions: view('float32x3', capacity),
      scales: view('float32x3', capacity),
      rotations: view('float32x4', capacity),
      opacities: view('float32', capacity),
      colors: view('float32x4', capacity),
      semanticIds: view('uint32', capacity),
      sourceCounts: view('uint32', capacity),
      rowStatus: view('uint32', capacity),
      mask: view('uint32', capacity),
      outputRows: view('uint32', rows),
      status: {
        count: status(),
        requiredCount: status(),
        overflow: status(),
        candidateOverflow: status(),
        invalidCount: status(),
        approximation: status(),
        complete: status(),
        maskedCount: status()
      }
    }
  };
}
