// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Dot product of a terrain normal and a sun direction expressed in vertical/horizontal parts. @internal */
export const TERRAIN_INCIDENCE_WGSL = /* wgsl */ `
fn getTerrainIncidenceCosine(slopeDirection: vec2f, solarDirection: vec2f, bearingCosine: f32) -> f32 {
  return slopeDirection.y * solarDirection.x + slopeDirection.x * solarDirection.y * bearingCosine;
}
`;
