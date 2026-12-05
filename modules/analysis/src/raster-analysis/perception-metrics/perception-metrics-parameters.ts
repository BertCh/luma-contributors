// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Keeps the largest dense float32x3 binding within 48 MiB. */
export const MAXIMUM_PERCEPTION_METRIC_ROWS = 4_194_304;
/** Caps the exhaustive sparse matrix and the serial score-ordered assignment per threshold. */
export const MAXIMUM_PERCEPTION_METRIC_INSTANCES = 256;
/** Covers the text-pointing producer's top-300 output without truncation. */
export const MAXIMUM_PERCEPTION_POINT_PREDICTIONS = 300;
/** Limits the ratio between the longer and shorter horizontal sides of each box to 2^20. */
export const MAXIMUM_PERCEPTION_BOX_HORIZONTAL_ASPECT_RATIO = 1_048_576;
/** Caps AP work, with one independent matching invocation per threshold. */
export const MAXIMUM_PERCEPTION_METRIC_THRESHOLDS = 32;

/** Omni3D evaluation thresholds used in the Molmo 3 report, in fraction units. */
export const PERCEPTION_AP3D_THRESHOLDS: readonly number[] = Object.freeze(
  Array.from({length: 10}, (_, index) => (index + 1) / 20)
);

/** Packs the positive IoU thresholds for the caller's GPUParameterBuffer or other graph view. */
export function getGPUPerceptionAP3DParameterValues(
  thresholds: readonly number[] = PERCEPTION_AP3D_THRESHOLDS
): Float32Array {
  const id = 'getGPUPerceptionAP3DParameterValues';
  validateCapacity(
    id,
    'thresholds.length',
    thresholds.length,
    1,
    MAXIMUM_PERCEPTION_METRIC_THRESHOLDS
  );
  return Float32Array.from(thresholds, (threshold, index) => {
    validateFiniteNumber(id, `thresholds[${index}]`, threshold, 2 ** -126, 1);
    return threshold;
  });
}
