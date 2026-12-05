// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ImageGeometryWeightLayout} from '@luma-contributors/analysis/raster-analysis';
import {getImageGeometryElementCount} from '../../../../../modules/analysis/src/raster-analysis/image-geometry/image-geometry-parameters';
import type {PerceptionWeightBufferPlan} from './weight-preflight';

/** MoGe-2 allocates full shards and binds individual aligned float32 tensors. */
export function getImageGeometryWeightBufferPlans(
  layout: ImageGeometryWeightLayout
): PerceptionWeightBufferPlan[] {
  const elementBytes = Float32Array.BYTES_PER_ELEMENT;
  const largestTensorBytes = layout.bufferLengths.map(() => 0);
  for (const {buffer, shape} of Object.values(layout.tensors)) {
    const tensorBytes = getImageGeometryElementCount(shape) * elementBytes;
    largestTensorBytes[buffer] = Math.max(largestTensorBytes[buffer], tensorBytes);
  }
  return layout.bufferLengths.map((length, index) => ({
    byteLength: length * elementBytes,
    maximumBindingBytes: largestTensorBytes[index]
  }));
}
