// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView, GPUGraphResourceUse} from '@luma.gl/graph/api';

/**
 * Returns the buffer view a node declares for a resource use, or undefined for textures. The
 * specs bind views, so the buffer of a use is compared and measured as one.
 */
export function getResourceBuffer(resource: GPUGraphResourceUse): GraphDataView | undefined {
  return 'buffer' in resource ? (resource.buffer as GraphDataView) : undefined;
}
