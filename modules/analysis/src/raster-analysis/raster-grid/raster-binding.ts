// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {getAnalysisWordLayout} from '../../analysis-core/kernels/analysis-word-layout';
import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Raster kernels use scalar arrays for packed views and for each resolved cell chunk. */
export function rasterBinding<View extends GraphDataView | GraphVectorView>(
  name: string,
  view: View,
  write = false
): Omit<WGSLKernelBinding, 'view'> & {view: View} {
  const layout = getAnalysisWordLayout(view.format);
  validateRequirement(
    name,
    layout !== undefined,
    'raster binding requires a packed 32-bit numeric format'
  );
  return {name, view, type: layout.scalarType, access: write ? 'read_write' : 'read'};
}
