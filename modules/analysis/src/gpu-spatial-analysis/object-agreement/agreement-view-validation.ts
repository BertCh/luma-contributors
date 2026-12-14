// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export function validateAgreementView(
  id: string,
  path: string,
  view: GraphDataView,
  format: 'uint32' | 'uint32x3' | 'float32' | 'float32x2' | 'float32x3',
  length?: number
): void {
  validateSinglePackedView(view, [format], `${id} ${path}`, id);
  if (length !== undefined) {
    validateViewLength(id, path, view, length);
  }
}
