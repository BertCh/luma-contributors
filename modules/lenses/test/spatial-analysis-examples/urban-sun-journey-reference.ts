// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const WIDTH = 18;
const HEIGHT = 12;
const CELL_METERS = 10;

// Compass directions as integer displacements in the north-up raster.
const DIRECTIONS = [
  [0, -1],
  [1, -1],
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1]
];
const DAYLIGHT = [
  {sector: 2, tangent: 1 / Math.sqrt(3), sine: 0.5, hours: 0.5},
  {sector: 2, tangent: Math.sqrt(3), sine: Math.sqrt(3) / 2, hours: 1.25},
  {sector: 6, tangent: Math.sqrt(3), sine: Math.sqrt(3) / 2, hours: 0.75},
  {sector: 6, tangent: 1 / Math.sqrt(3), sine: 0.5, hours: 0.25}
];

export const FLAT_FIELD_ENERGY = 375 + 1000 * Math.sqrt(3) + 80 * 2.75;

export function getUrbanSunReferenceCell(column: number, row: number): number {
  return row * WIDTH + column;
}

/** Independent index-space DSM: height at each known footprint or canopy cell. */
export function computeUrbanSunReferenceElevation(flat = false) {
  return Float32Array.from({length: WIDTH * HEIGHT}, (_, cell) => {
    if (flat) return 0;
    const column = cell % WIDTH;
    const row = Math.floor(cell / WIDTH);
    if (row >= 3 && row <= 7 && column >= 10 && column <= 12) return 36;
    if (row >= 4 && row <= 5 && column >= 5 && column <= 7) return 12;
    if (row >= 8 && row <= 9 && column >= 13 && column <= 14) return 18;
    return 0;
  });
}

/**
 * Enumerate every discrete ray cell in float64. Work with rise/run directly so this reference
 * uses neither a sweep hull nor horizon angles or the GPU's azimuth interpolation.
 */
export function computeUrbanSunReference(flat = false, diffuseIrradiance = 80) {
  const elevation = computeUrbanSunReferenceElevation(flat);
  const receivers = Array.from(elevation, (receiverHeight, cell) => {
    const column = cell % WIDTH;
    const row = Math.floor(cell / WIDTH);
    const tangents = DIRECTIONS.map(([east, south]) => {
      let maximum = 0;
      const stepLength = CELL_METERS * Math.hypot(east, south);
      for (let step = 1; step < WIDTH + HEIGHT; step++) {
        const nextColumn = column + step * east;
        const nextRow = row + step * south;
        if (nextColumn < 0 || nextColumn >= WIDTH || nextRow < 0 || nextRow >= HEIGHT) break;
        const rise = elevation[getUrbanSunReferenceCell(nextColumn, nextRow)] - receiverHeight;
        maximum = Math.max(maximum, rise / (step * stepLength));
      }
      return maximum;
    });
    const skyViewFactor =
      1 -
      tangents.reduce((sum, tangent) => sum + tangent / Math.hypot(1, tangent), 0) /
        DIRECTIONS.length;
    const irradianceSkyViewFactor =
      tangents.reduce((sum, tangent) => sum + 1 / (1 + tangent * tangent), 0) / DIRECTIONS.length;
    let sunHours = 0;
    let shadowHours = 0;
    let insolation = 0;
    for (const {sector, tangent, sine, hours} of DAYLIGHT) {
      if (tangent > tangents[sector]) {
        sunHours += hours;
        insolation += 1000 * sine * hours;
      } else {
        shadowHours += hours;
      }
      insolation += diffuseIrradiance * irradianceSkyViewFactor * hours;
    }
    return {
      firstSunVisibility: Number(DAYLIGHT[0].tangent > tangents[2]),
      skyViewFactor,
      irradianceSkyViewFactor,
      sunHours,
      shadowHours,
      insolation
    };
  });
  return {elevation, receivers};
}

/**
 * Closed-form direct beam witnesses for zero diffuse and 1000 W/m² normal irradiance.
 * These expectations come from geometry and duration, independently of GRASS output.
 */
export const ANALYTICAL_BEAM_RECEIVERS = [
  {column: 3, row: 6, energy: 375 + 1000 * Math.sqrt(3)},
  {column: 7, row: 6, energy: 125 + 1000 * Math.sqrt(3)},
  {column: 9, row: 6, energy: 125 + 375 * Math.sqrt(3)},
  {column: 11, row: 6, energy: 375 + 1000 * Math.sqrt(3)},
  {column: 15, row: 6, energy: 250 + 1000 * Math.sqrt(3)},
  {column: 12, row: 8, energy: 125 + 375 * Math.sqrt(3)}
] as const;
