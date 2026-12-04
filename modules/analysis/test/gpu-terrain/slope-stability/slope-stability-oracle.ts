// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Original fixture with half-integer shear and normal projections at 45°. */
export const DRY_SOIL = {
  soilDepth: 2,
  unsaturatedUnitWeight: 16,
  saturatedUnitWeight: 20,
  waterUnitWeight: 10,
  cohesion: 4,
  frictionAngleDegrees: 45,
  waterTableFraction: 0
};

/**
 * Independent binary64 force balance on a slice with a 1 m horizontal footprint in each
 * horizontal direction. Computes weight, pore-water force, and resistance in kN.
 * Based on FHWA NHI-06-088 §6.3, figures 6-3 and 6-4 and equations 6-1 through 6-8.
 */
export function computeSlopeStabilityReference(
  slope: number,
  soil: typeof DRY_SOIL,
  options: {
    units?: 'degrees' | 'percent';
    present?: boolean;
    noDataValue?: number;
    scale?: number;
    offset?: number;
  } = {}
): number {
  const rawSlope = Math.fround(slope);
  const noDataValue = Math.fround(options.noDataValue ?? NaN);
  if (options.present === false || !Number.isFinite(rawSlope) || rawSlope === noDataValue) {
    return NaN;
  }
  const scaled = Math.fround(rawSlope * Math.fround(options.scale ?? 1));
  const calibrated = Math.fround(scaled + Math.fround(options.offset ?? 0));
  if (!Number.isFinite(calibrated) || calibrated <= 0) return NaN;
  const percentRise = options.units === 'percent';
  if (percentRise ? calibrated > 100 * 2 ** 62 : calibrated >= 90) return NaN;
  if (
    Object.values(soil).some(value => !Number.isFinite(value)) ||
    soil.soilDepth <= 0 ||
    soil.unsaturatedUnitWeight <= 0 ||
    soil.waterUnitWeight <= 0 ||
    soil.saturatedUnitWeight < soil.unsaturatedUnitWeight ||
    soil.saturatedUnitWeight <= soil.waterUnitWeight ||
    soil.cohesion < 0 ||
    soil.frictionAngleDegrees < 0 ||
    soil.frictionAngleDegrees >= 90 ||
    soil.waterTableFraction < 0 ||
    soil.waterTableFraction > 1
  ) {
    return NaN;
  }
  // Use the rise/run triangle in percent mode so steep grades preserve their horizontal leg.
  const inclination = (calibrated * Math.PI) / 180;
  const grade = calibrated / 100;
  const triangleLength = Math.hypot(1, grade);
  const slopeSine = percentRise ? grade / triangleLength : Math.sin(inclination);
  const slopeCosine = percentRise ? 1 / triangleLength : Math.cos(inclination);
  const saturatedDepth = soil.soilDepth * soil.waterTableFraction;
  const dryDepth = soil.soilDepth - saturatedDepth;
  const weight = dryDepth * soil.unsaturatedUnitWeight + saturatedDepth * soil.saturatedUnitWeight;
  const baseArea = 1 / slopeCosine;
  const porePressure = soil.waterUnitWeight * saturatedDepth * slopeCosine ** 2;
  const effectiveNormalForce = weight * slopeCosine - porePressure * baseArea;
  const drivingForce = weight * slopeSine;
  const frictionCoefficient = Math.tan((soil.frictionAngleDegrees * Math.PI) / 180);
  const resistingForce = soil.cohesion * baseArea + effectiveNormalForce * frictionCoefficient;
  return resistingForce / drivingForce;
}
