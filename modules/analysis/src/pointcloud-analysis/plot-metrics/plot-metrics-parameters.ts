// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_CLOUD_PLOT_METRICS_ID = 'gpu-pointcloud-plot-metrics';

/** Bounds the width of the caller-owned percentile table. */
export const GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT = 32;
/** Keeps a full-width percentile table in a core storage binding. */
export const GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_GROUP_COUNT = getCoreBindingElementLimit(
  4 * GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT
);
/** Bounds dense polygon membership and each row-proportional sort view to 16 MiB. */
export const GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_MEMBERSHIP_COUNT = 2 ** 22;
/** LAS point formats 6–10 have four bits for return numbers. Zero is missing. */
export const GPU_POINT_CLOUD_PLOT_METRICS_RETURN_NUMBER_COUNT = 15;

export type GPUPointCloudPlotMetricsSettings = {
  /** Strict threshold in the units of the supplied elevations. */
  heightThreshold: number;
  /** One to 32 probabilities in [0, 1]. Output uses the given order, including repeats. */
  percentileProbabilities: readonly number[];
};

/** Packs [heightThreshold, ...percentileProbabilities] for a float32 GPUParameterBuffer. */
export function getGPUPointCloudPlotMetricsParameterValues(
  settings: GPUPointCloudPlotMetricsSettings
): Float32Array {
  const id = POINT_CLOUD_PLOT_METRICS_ID;
  const {heightThreshold, percentileProbabilities} = settings;
  validateFiniteNumber(id, 'heightThreshold', heightThreshold);
  validateRequirement(
    id,
    Array.isArray(percentileProbabilities),
    'percentileProbabilities must be an array'
  );
  validateCapacity(
    id,
    'percentileProbabilities.length',
    percentileProbabilities.length,
    1,
    GPU_POINT_CLOUD_PLOT_METRICS_MAXIMUM_PERCENTILE_COUNT
  );
  const parameters = new Float32Array(1 + percentileProbabilities.length);
  parameters[0] = heightThreshold;
  for (let index = 0; index < percentileProbabilities.length; index++) {
    const probability = percentileProbabilities[index];
    validateFiniteNumber(id, `percentileProbabilities[${index}]`, probability, 0, 1);
    parameters[index + 1] = probability;
  }
  return parameters;
}
