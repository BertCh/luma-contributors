// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getCoreBindingElementLimit} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Three packed float32x3 points per splat fit in a default 128 MiB storage binding. */
export const GPU_SPLAT_TRIPLET_MAXIMUM_ROWS = getCoreBindingElementLimit(
  3 * 3 * Float32Array.BYTES_PER_ELEMENT
);

/** Shortest supported largest edge component. Its square is the least normal float32. */
export const SPLAT_TRIPLET_MINIMUM_EDGE_EXPONENT = -63;
/** Bounds each edge norm squared, and thus each reconstructed covariance diagonal, in float32. */
export const SPLAT_TRIPLET_MAXIMUM_EDGE_EXPONENT = 63;
/** Angular separation floor, expressed as the sine of the angle between the edges. */
export const SPLAT_TRIPLET_MINIMUM_SINE_EXPONENT = -12;
