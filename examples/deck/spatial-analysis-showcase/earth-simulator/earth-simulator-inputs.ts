// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type EarthSimulatorInputs = {
  width: number;
  height: number;
  /** Requested seconds. Runoff may accept a shorter step. */
  timeStep: number;
  /** Packed, north-up elevations in meters on a one-meter grid. NaN marks closed walls. */
  elevation: Float32Array;
  /** Initial water depth in meters. */
  depth: Float32Array;
  /** Initial suspended thickness in meters of equivalent bed material. */
  sediment: Float32Array;
  /** Initial tracer mass per square meter of ground. */
  mass: Float32Array;
};

export type EarthSimulatorRelease = 'upstream' | 'tributary';

export const EARTH_SIMULATOR_TERRAIN_SOURCE =
  'Synthetic channel and tributary generated for the luma.gl Spatial Analysis showcase.';

/** A shallow pool above a curved channel with two selectable tracer releases. */
export function createEarthSimulatorInputs(
  release: EarthSimulatorRelease,
  timeStep: number
): EarthSimulatorInputs {
  const width = 48;
  const height = 32;
  const elevation = new Float32Array(width * height);
  const depth = new Float32Array(elevation.length);
  const sediment = new Float32Array(elevation.length);
  const mass = new Float32Array(elevation.length);

  const releaseColumn = release === 'upstream' ? 9 : 23;
  const releaseRow = release === 'upstream' ? 15 : 6;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      const channelRow = 15 + 3 * Math.sin(column / 8);
      const channelDistance = Math.min(
        Math.abs(row - channelRow),
        Math.abs(column - (19 + row * 0.65)) + Math.max(0, row - channelRow)
      );
      elevation[index] = (width - 1 - column) * 0.025 + channelDistance * 0.06;
      const channelWater = 0.025 + 0.12 * Math.exp(-(channelDistance ** 2) / 18);
      const pool = Math.exp(-((column - 8) ** 2 + (row - 15) ** 2) / 28);
      depth[index] = channelWater + 0.48 * pool;
      sediment[index] = 0.004 * Math.max(0, pool - 0.01);
      const releaseDistance = (column - releaseColumn) ** 2 + (row - releaseRow) ** 2;
      const plume = Math.max(0, (Math.exp(-releaseDistance / 15) - 0.0001) / 0.9999);
      mass[index] = depth[index] * plume;
    }
  }
  return {width, height, timeStep, elevation, depth, sediment, mass};
}
