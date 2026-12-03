// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatRelight,
  type GPUSplatRelightProps
} from '@luma-contributors/analysis/splat-analysis';

/** Adds the operator with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  props: GPUSplatRelightProps
): Promise<void> {
  // #region example
  // Bind a material and a normal per mast row. Supply row validity and the visibility
  // batch certificate with solarExposure so the output retains both kinds of evidence.
  graph.add(new GPUSplatRelight(props));
  // #endregion example
}
