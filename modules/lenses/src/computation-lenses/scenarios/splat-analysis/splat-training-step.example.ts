// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatTrainingStep,
  type GPUSplatTrainingStepProps
} from '@luma-contributors/analysis/splat-analysis';

/** Adds the operator with caller-owned views. */
export async function runExample(
  graph: GPUCommandGraph<undefined>,
  props: GPUSplatTrainingStepProps
): Promise<void> {
  // #region example
  // Copy the supplied initial or resumed state into output.optimizer before this stage.
  // The step can update that state once.
  // Check output.status.complete before using loss or gradients.
  graph.add(new GPUSplatTrainingStep(props));
  // #endregion example
}
