// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createUrbanSunPlan as prepareSolarIntervals,
  type UrbanSunStep
} from '@luma-contributors/analysis/gpu-terrain';
import {URBAN_SUN_DIFFUSE_IRRADIANCE, URBAN_SUN_STEPS} from './urban-sun-data';

export function createUrbanSunPlan(
  steps: readonly UrbanSunStep[] = URBAN_SUN_STEPS,
  diffuseIrradiance = URBAN_SUN_DIFFUSE_IRRADIANCE
) {
  return prepareSolarIntervals(steps, diffuseIrradiance);
}
