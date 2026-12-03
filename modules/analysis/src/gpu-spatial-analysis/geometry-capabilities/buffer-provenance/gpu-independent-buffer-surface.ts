// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUBufferSurface} from '../../polygon-buffer/gpu-buffer-surface';

/** Enables triangle erosion for opt-in independent arrangements. @internal */
export class GPUIndependentBufferSurface extends GPUBufferSurface {
  protected override get collapseErodedTriangles(): boolean {
    return true;
  }
}
