// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatWalkableSurface,
  type GPUSplatWalkableSurfaceProps
} from '@luma-contributors/analysis/splat-analysis';

/** Adds the operator with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  props: GPUSplatWalkableSurfaceProps
): Promise<void> {
  // #region example
  // Bind the layer grid in local metres. Read elevation and slowness with output.validity;
  // occupancy also includes the overhead obstacle, regardless of floor validity.
  graph.add(new GPUSplatWalkableSurface(props));
  // #endregion example
}
