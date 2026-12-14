// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** SI gravity in m/s², matching the surface runoff integrator. */
export const RIVER_GRAVITY_WGSL = /* wgsl */ `
const RIVER_GRAVITY: f32 = 9.81;
`;
