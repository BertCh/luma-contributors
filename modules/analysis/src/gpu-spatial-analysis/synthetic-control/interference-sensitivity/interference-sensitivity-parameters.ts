// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const SPATIAL_INTERFERENCE_SENSITIVITY_ID = 'spatial-interference-sensitivity';

/** Bounds the number of reference-tier fits and their command nodes in one sensitivity run. */
export const SPATIAL_INTERFERENCE_MAXIMUM_CONFIGURATION_COUNT = 16;

export function captureInterferenceConfigurations<Configuration>(
  id: string,
  configurations: readonly Configuration[],
  gpu: boolean
): Configuration[] {
  validateRequirement(id, Array.isArray(configurations), 'configurations must be an array');
  const configurationCount = configurations.length;
  if (gpu) {
    validateCapacity(
      id,
      'configurations length',
      configurationCount,
      1,
      SPATIAL_INTERFERENCE_MAXIMUM_CONFIGURATION_COUNT
    );
  } else {
    validateRequirement(id, configurationCount > 0, 'configurations must be nonempty');
  }
  return Array.from({length: configurationCount}, (_, index) => configurations[index]);
}
