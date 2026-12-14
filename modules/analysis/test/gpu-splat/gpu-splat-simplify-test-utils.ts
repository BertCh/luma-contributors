// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH,
  type GPUSplatSimplifyProps
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

type Format = 'float32' | 'float32x3' | 'float32x4' | 'unorm8x4' | 'uint32';

/** Packed port declarations with all optional attributes, diagnostics and mappings. */
export function makeSimplifyProps(
  view: <ViewFormat extends Format>(
    format: ViewFormat,
    length: number
  ) => GraphDataView<ViewFormat>,
  rowCount = 4,
  capacity = 2
): Extract<GPUSplatSimplifyProps, {key: unknown}> {
  const status = () => view('uint32', 1);
  return {
    key: {
      voxel: {origin: [-1, -1, -1], cellSize: 2, dimensions: [4, 4, 4]},
      colorLevels: 16,
      normalLevels: 8,
      semanticClass: true
    },
    parameters: view('float32', GPU_SPLAT_SIMPLIFY_PARAMETER_LENGTH),
    outputCapacity: capacity,
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      colors: view('float32x4', rowCount),
      semanticIds: view('uint32', rowCount),
      mask: view('uint32', rowCount)
    },
    output: {
      positions: view('float32x3', capacity),
      scales: view('float32x3', capacity),
      rotations: view('float32x4', capacity),
      opacities: view('float32', capacity),
      colors: view('float32x4', capacity),
      semanticIds: view('uint32', capacity),
      sourceCounts: view('uint32', capacity),
      outputRows: view('uint32', rowCount),
      rowStatus: view('uint32', capacity),
      mask: view('uint32', capacity),
      status: {
        count: status(),
        requiredCount: status(),
        overflow: status(),
        invalidCount: status(),
        approximation: status(),
        candidateOverflow: status(),
        complete: status(),
        maskedCount: status()
      }
    }
  };
}
