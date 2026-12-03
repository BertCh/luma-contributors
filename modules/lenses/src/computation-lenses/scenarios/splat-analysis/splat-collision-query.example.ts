// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatCollisionQuery,
  type GPUSplatCollisionQueryProps
} from '@luma-contributors/analysis/splat-analysis';

/** Adds the operator with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  props: GPUSplatCollisionQueryProps
): Promise<void> {
  // #region example
  // Read nearestMargin with validity. A valid zero margin is contact, and overflow
  // signals that the published collisionCount hit a cap below the resolved count.
  // Name the recorded kernels after the public operator.
  graph.add(new GPUSplatCollisionQuery({...props, id: 'GPUSplatCollisionQuery'}));
  // #endregion example
}
