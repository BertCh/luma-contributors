// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUDatumGridTransform,
  type GPUDatumGridTransformProps
} from '@luma-contributors/analysis/geospatial-analysis';

/** Adds the datum transform with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  props: GPUDatumGridTransformProps
) {
  // #region example
  // Supply the decoded correction grid and inspect each status word before using the position.
  const transform = new GPUDatumGridTransform(props);
  graph.add(transform);
  // #endregion example
  return transform;
}
