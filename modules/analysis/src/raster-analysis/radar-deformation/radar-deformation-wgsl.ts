// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';

/** Preserve a small phase difference when the other two terms nearly cancel. */
export const PHASE_SUM_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
fn sumPhases(first: f32, second: f32, third: f32) -> f32 {
  let partial = first + second;
  let total = partial + third;
  let correction = getAdditionRoundingError(first, second, partial)
                 + getAdditionRoundingError(partial, third, total);
  return total + correction;
}
`;

/** One full phase cycle spans half a wavelength of one-way range. */
export const PHASE_DISTANCE_WGSL = /* wgsl */ `
fn phaseDistance(phase: f32, wavelength: f32) -> f32 {
  return (phase / (4.0 * 3.141592653589793)) * wavelength;
}
`;

/** Ground-to-sensor unit vector in local east, north, up order. */
export const SENSOR_DIRECTION_WGSL = /* wgsl */ `
fn validSensorAngles(incidence: f32, azimuth: f32) -> bool {
  return incidence >= 0.0 && incidence <= 90.0 && azimuth >= 0.0 && azimuth <= 360.0;
}

fn sensorDirection(incidence: f32, azimuth: f32) -> vec3f {
  let horizontal = sin(radians(incidence));
  let vertical = select(cos(radians(incidence)), 0.0, incidence == 90.0);
  // Keep exact zero cross-components for cardinal directions.
  if (azimuth == 0.0 || azimuth == 360.0) { return vec3f(0.0, horizontal, vertical); }
  if (azimuth == 90.0) { return vec3f(horizontal, 0.0, vertical); }
  if (azimuth == 180.0) { return vec3f(0.0, -horizontal, vertical); }
  if (azimuth == 270.0) { return vec3f(-horizontal, 0.0, vertical); }
  let bearing = radians(azimuth);
  return vec3f(horizontal * sin(bearing), horizontal * cos(bearing), vertical);
}
`;
