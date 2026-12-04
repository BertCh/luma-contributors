// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * Synthetic lit pixels evaluated from the documented landsat::topocorr cosine equations with
 * GRASS.aspect = FALSE, sun elevation 30 degrees and sun azimuth 90 degrees. The decimal
 * expectations below come from the closed forms (1/2, sqrt(3)/2, sin(15°), sqrt(3)/4)
 * and the corresponding reflectance ratios. No package code or sample data is vendored.
 * Reference: https://rdrr.io/cran/landsat/src/R/topocorr.R
 */
export const CLOSED_FORM_COSINE_CASE = {
  slope: [0, 30, 15, 30],
  aspect: [0, 90, 270, 0],
  azimuth: 90,
  altitude: 30,
  reflectance: [0.2, 0.3, 0.4, -0.125],
  incidenceCosine: [0.5, 0.8660254037844386, 0.25881904510252074, 0.4330127018922193],
  corrected: [0.2, 0.17320508075688773, 0.7727406610312546, -0.14433756729740643]
};

type OraclePixel = {
  slope: number;
  aspect: number;
  azimuth: number;
  altitude: number;
  reflectance: number;
  terrainValid?: boolean;
  reflectanceValid?: boolean;
};

const TO_RADIANS = Math.PI / 180;

function sineDegrees(degrees: number) {
  // sin(30°) is exactly 1/2. Rounding its argument to binary64 radians before calling
  // Math.sin creates a spurious residual when C cancels this term.
  return Math.abs(degrees) === 30 ? Math.sign(degrees) / 2 : Math.sin(degrees * TO_RADIANS);
}

function eastNorthUp(bearingDegrees: number, elevationDegrees: number) {
  const bearing = bearingDegrees * TO_RADIANS;
  const elevation = elevationDegrees * TO_RADIANS;
  const horizontal = Math.abs(elevationDegrees) === 90 ? 0 : Math.cos(elevation);
  return [
    horizontal * Math.sin(bearing),
    horizontal * Math.cos(bearing),
    sineDegrees(elevationDegrees)
  ];
}

/** Binary64 ENU vector dot product. The GPU reserves extra headroom near float32 overflow. */
export function correctTopographicPixel(
  pixel: OraclePixel,
  coefficient = 0,
  minimumCosine = 0.0001
) {
  const {slope, aspect, azimuth, altitude, reflectance} = pixel;
  const isBearing = (bearing: number) => bearing >= 0 && bearing < 360;
  const altitudeValid = altitude >= -90 && altitude <= 90;
  const geometryValid =
    (pixel.terrainValid ?? true) &&
    slope >= 0 &&
    slope <= 90 &&
    (isBearing(aspect) || (slope === 0 && aspect === -1)) &&
    isBearing(azimuth) &&
    altitudeValid;
  const thresholdValid = minimumCosine >= Math.fround(1e-6) && minimumCosine < 1;
  const parametersValid = Number.isFinite(coefficient) && thresholdValid;
  let status = parametersValid ? 0 : 8;
  if (!Number.isFinite(reflectance) || pixel.reflectanceValid === false) status |= 16;
  const horizontalCosine = altitudeValid ? sineDegrees(altitude) : NaN;
  let incidenceCosine = NaN;
  let value = NaN;
  if (geometryValid) {
    const normal = eastNorthUp(aspect, 90 - slope);
    const sun = eastNorthUp(azimuth, altitude);
    incidenceCosine = normal.reduce((sum, component, axis) => sum + component * sun[axis], 0);
  } else {
    status |= 1;
  }
  if (horizontalCosine < 0 || incidenceCosine < -(thresholdValid ? minimumCosine : 0)) {
    status |= 2;
  } else if (
    thresholdValid &&
    Math.min(Math.abs(incidenceCosine), horizontalCosine) <= minimumCosine
  ) {
    status |= 4;
  }
  if (status === 0) {
    const denominator = incidenceCosine + coefficient;
    if (Math.abs(denominator) > minimumCosine) {
      const result = reflectance * ((horizontalCosine + coefficient) / denominator);
      if (Number.isFinite(Math.fround(result))) value = result;
    }
    if (!Number.isFinite(value)) status = 32;
  }
  return {incidenceCosine, value, validity: Number(status === 0), status};
}
