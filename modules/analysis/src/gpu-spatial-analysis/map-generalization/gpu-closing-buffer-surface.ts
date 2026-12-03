// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUBufferSurface} from '../polygon-buffer/index';

/** Uses the convex inward-offset check for both signed stages of map closing. @internal */
export class GPUClosingBufferSurface extends GPUBufferSurface {
  protected override get collapseErodedConvexRings(): boolean {
    return true;
  }
}
