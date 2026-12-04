// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Mutually exclusive codes published in the paired-depth route's output.rowStatus view. */
export const GPU_RASTER_SCENE_FLOW_ROW_STATUS = Object.freeze({
  /** The row was masked, rejected, lacked usable evidence or could not yield finite motion. */
  unobserved: 0,
  /** Depth evidence agrees and the motion vector is usable, including stationary points. */
  valid: 1,
  /** The observed surface is closer than the prediction by more than the tolerance. */
  occluded: 2,
  /** Finite forward flow leaves the sampleable rectangle of second-image pixel centres. */
  outsideImage: 3
} as const);

/** Checks the paired visibility port topology in both entry forms. @internal */
export function validateSceneFlowVisibilityPorts(
  id: string,
  hasPrediction: boolean,
  hasRowStatus: boolean
): void {
  validateRequirement(
    id,
    !hasPrediction || hasRowStatus,
    'output.rowStatus is required with predictedSecondDepth'
  );
  validateRequirement(
    id,
    !hasRowStatus || hasPrediction,
    'predictedSecondDepth is required with output.rowStatus'
  );
}
