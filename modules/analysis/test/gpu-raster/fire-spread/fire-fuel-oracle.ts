// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Synthetic one-foot bed of 1000 ft⁻¹ fuel with dry load chosen for optimum packing. */
export const REFERENCE_FUEL_BED = {
  depthFeet: 1,
  surfaceAreaPerFoot: 1000,
  extinctionMoisture: 0.25,
  loadPoundsPerSquareFoot: 32 * 3.348 * 1000 ** -0.8189
};

export const ONE_MILE_PER_HOUR = 0.44704;

type FuelCell = {
  loadPoundsPerSquareFoot?: number;
  moisture?: number;
  windFeetPerMinute?: readonly [number, number];
  slopeGradient?: readonly [number, number];
};

type ReferenceFuelBed = Pick<
  typeof REFERENCE_FUEL_BED,
  'depthFeet' | 'surfaceAreaPerFoot' | 'extinctionMoisture'
>;

/** Float64 oracle using the original imperial input units and unsimplified heat-source/heat-sink balance.
 * Equations from Andrews (2018), RMRS-GTR-371, Tables 3 and 26, with algebraic inversion of wind.
 * The caller supplies valid rows. GPU no-data cases are tested with independently specified flags.
 */
export function calculateReferenceFireFuel(
  cell: FuelCell = {},
  bed: ReferenceFuelBed = REFERENCE_FUEL_BED
) {
  const {
    loadPoundsPerSquareFoot = REFERENCE_FUEL_BED.loadPoundsPerSquareFoot,
    moisture = 0,
    windFeetPerMinute = [0, 0],
    slopeGradient = [0, 0]
  } = cell;
  const {depthFeet, surfaceAreaPerFoot, extinctionMoisture} = bed;
  if (loadPoundsPerSquareFoot === 0 || moisture >= extinctionMoisture) {
    return {headRate: 0, lengthToBreadth: 1, headDirectionRadians: 0};
  }

  const bulkDensity = loadPoundsPerSquareFoot / depthFeet;
  const packingRatio = bulkDensity / 32;
  const packingRelativeToOptimum = packingRatio / (3.348 / surfaceAreaPerFoot ** 0.8189);
  const maximumReactionVelocity = 1 / (495 / surfaceAreaPerFoot ** 1.5 + 0.0594);
  const reactionShape = 133 / surfaceAreaPerFoot ** 0.7913;
  const reactionVelocity =
    maximumReactionVelocity *
    packingRelativeToOptimum ** reactionShape *
    Math.exp(reactionShape * (1 - packingRelativeToOptimum));
  const moistureRatio = moisture / extinctionMoisture;
  const moistureDamping =
    1 - 2.59 * moistureRatio + 5.11 * moistureRatio ** 2 - 3.52 * moistureRatio ** 3;
  const mineralDamping = 0.174 / 0.01 ** 0.19;
  const netLoad = loadPoundsPerSquareFoot * 0.9445;
  const reactionIntensity = reactionVelocity * netLoad * 8000 * moistureDamping * mineralDamping;
  const flux =
    Math.exp((0.792 + 0.681 * Math.sqrt(surfaceAreaPerFoot)) * (packingRatio + 0.1)) /
    (192 + 0.2595 * surfaceAreaPerFoot);
  const heatSink = bulkDensity * Math.exp(-138 / surfaceAreaPerFoot) * (250 + 1116 * moisture);
  const calmRateFeetPerMinute = (reactionIntensity * flux) / heatSink;

  const windMagnitude = Math.hypot(...windFeetPerMinute);
  const slopeMagnitude = Math.hypot(...slopeGradient);
  const windExponent = 0.02526 * surfaceAreaPerFoot ** 0.54;
  const windCoefficient =
    7.47 /
    (Math.exp(0.133 * surfaceAreaPerFoot ** 0.55) *
      packingRelativeToOptimum ** (0.715 * Math.exp(-0.000359 * surfaceAreaPerFoot)));
  const windSpread = windCoefficient * windMagnitude ** windExponent;
  const slopeSpread = (5.275 * slopeMagnitude ** 2) / packingRatio ** 0.3;
  const windAngle = Math.atan2(windFeetPerMinute[1], windFeetPerMinute[0]);
  const slopeAngle = Math.atan2(slopeGradient[1], slopeGradient[0]);
  const spreadColumn = windSpread * Math.cos(windAngle) + slopeSpread * Math.cos(slopeAngle);
  const spreadRow = windSpread * Math.sin(windAngle) + slopeSpread * Math.sin(slopeAngle);
  const effectiveWind = Math.min(
    (Math.hypot(spreadColumn, spreadRow) / windCoefficient) ** (1 / windExponent),
    0.9 * reactionIntensity
  );
  const headRate = calmRateFeetPerMinute * (1 + windCoefficient * effectiveWind ** windExponent);
  return {
    headRate: headRate * 0.00508,
    lengthToBreadth: Math.min(16, 1 + effectiveWind / 352),
    headDirectionRadians: Math.atan2(spreadRow, spreadColumn)
  };
}
