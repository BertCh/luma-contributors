// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Working envelope for terrestrial surface air temperatures in °C. */
export const DAILY_TEMPERATURE_WGSL = /* wgsl */ `
fn validDailyTemperatures(minimum: f32, maximum: f32) -> bool {
  return minimum >= -100.0 && minimum <= maximum && maximum <= 100.0;
}
`;

/** Land surface elevation envelope in metres relative to sea level. */
export const DAILY_ELEVATION_WGSL = /* wgsl */ `
fn validLandElevation(elevation: f32) -> bool {
  return elevation >= -500.0 && elevation <= 9000.0;
}
`;

/** FAO-56 equation 11, °C to kPa. */
export const SATURATION_VAPOR_PRESSURE_WGSL = /* wgsl */ `
fn saturationVaporPressure(temperature: f32) -> f32 {
  return 0.6108 * exp(17.27 * temperature / (temperature + 237.3));
}
`;
