// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Regenerate with urban-sun-journey-grass.py in a GRASS GIS session. */
export const urbanSunGrassFixture = {
  schemaVersion: 1,
  settings: {
    grid: {width: 18, height: 12, affine: [10, 0, 0, 0, -10, 120], crs: 'EPSG:3857'},
    daylightIntervals: [
      {
        solarTime: 8,
        azimuthDegrees: 90,
        altitudeDegrees: 30,
        durationHours: 0.5,
        directNormalIrradiance: 1000
      },
      {
        solarTime: 10,
        azimuthDegrees: 90,
        altitudeDegrees: 60,
        durationHours: 1.25,
        directNormalIrradiance: 1000
      },
      {
        solarTime: 14,
        azimuthDegrees: 270,
        altitudeDegrees: 60,
        durationHours: 0.75,
        directNormalIrradiance: 1000
      },
      {
        solarTime: 16,
        azimuthDegrees: 270,
        altitudeDegrees: 30,
        durationHours: 0.25,
        directNormalIrradiance: 1000
      }
    ],
    day: 81,
    latitudeDegrees: 0,
    longitudeDegrees: 0,
    declinationRadians: 0,
    slopeDegrees: 0,
    linkeTurbidity: 0,
    diffuseCoefficient: 0,
    albedo: 0,
    distanceStep: 1,
    solarConstant: null,
    terrainShadows: true
  },
  // Pending an external GRASS run. Analytical predictions are kept in the ray reference.
  measurements: null
};
