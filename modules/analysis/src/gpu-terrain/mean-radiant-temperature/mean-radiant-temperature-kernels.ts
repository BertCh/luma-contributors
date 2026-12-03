// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  MAXIMUM_IRRADIANCE,
  MEAN_RADIANT_TEMPERATURE_FIELDS
} from './mean-radiant-temperature-parameters';

export const MEAN_RADIANT_TEMPERATURE_DECLARATIONS = /* wgsl */ `
${GET_QUIET_NAN_SEEDED_WGSL}
${IS_FINITE_VALUE_WGSL}

const PI: f32 = 3.141592653589793;
const DEGREES_TO_RADIANS: f32 = PI / 180.0;
const STEFAN_BOLTZMANN: f32 = 5.670374419e-8;
const HUMAN_EMISSIVITY: f32 = 0.97;
const HUMAN_SHORTWAVE_ABSORPTION: f32 = 0.70;
const VERTICAL_WEIGHT: f32 = 0.06;
const CARDINAL_WEIGHT: f32 = 0.22;

fn thermalEmission(temperature: f32, emissivity: f32) -> f32 {
  let temperatureSquared = temperature * temperature;
  return emissivity * STEFAN_BOLTZMANN * temperatureSquared * temperatureSquared;
}

fn isInRange(value: f32, minimum: f32, maximum: f32) -> bool {
  return isFiniteValue(value) && value >= minimum && value <= maximum;
}

// The upper quarter-sphere contribution of the sky to a side plane, normalized to the
// plane's full incident hemisphere. Integrate cos²(elevation) above a uniform horizon.
// The horizontal projected sky fraction for that equivalent horizon is cos²(horizon).
fn getSideSkyFraction(horizontalSkyFraction: f32) -> f32 {
  let sineHorizon = sqrt(1.0 - horizontalSkyFraction);
  let cosineHorizon = sqrt(horizontalSkyFraction);
  let horizon = asin(sineHorizon);
  return clamp(0.5 - (horizon + sineHorizon * cosineHorizon) / PI, 0.0, 0.5);
}

fn storeTemperature(index: u32, temperature: f32, validity: u32) {
  temperatureValues[temperatureValuesOffset + index] = temperature;
  validityValues[validityValuesOffset + index] = validity;
}
`;

export function getMeanRadiantTemperatureBody(
  hasHorizontalIrradiance: boolean,
  hasMaskValidity: boolean,
  maskNoDataValue: number | undefined,
  terrainOnly: boolean
): string {
  const fields = MEAN_RADIANT_TEMPERATURE_FIELDS.flatMap(([name, minimum, maximum], lane) =>
    terrainOnly && name.startsWith('wall') ? [] : [{name, minimum, maximum, lane}]
  );
  const readSettings = fields
    .map(({name, lane}) => `let ${name} = settings[settingsOffset + ${lane}u];`)
    .join('\n  ');
  const checkSettings = fields
    .map(({name, minimum, maximum}) => `!isInRange(${name}, ${minimum}.0, ${maximum}.0)`)
    .join(' ||\n      ');
  return /* wgsl */ `
  let invalidTemperature = getQuietNaN(index);
  let building = buildingValues[buildingValuesOffset + index];
  if (building != 0u${
    maskNoDataValue === undefined ? '' : ` || building == ${maskNoDataValue}u`
  }${hasMaskValidity ? ' || buildingValidity[buildingValidityOffset + index] == 0u' : ''}) {
    storeTemperature(index, invalidTemperature, 0u);
    return;
  }

  let skyFraction = skyFractions[skyFractionsOffset + index];
  let visibility = sunFractions[sunFractionsOffset + index];
  ${readSettings}
  if (!isInRange(skyFraction, 0.0, 1.0) || !isInRange(visibility, 0.0, 1.0) ||
      ${checkSettings}) {
    storeTemperature(index, invalidTemperature, 0u);
    return;
  }

  let sideSkyFraction = getSideSkyFraction(skyFraction);
  let sideObstructionFraction = 0.5 - sideSkyFraction;
  let skyLongwave = thermalEmission(skyTemperatureKelvin, skyEmissivity);
  let groundLongwave = thermalEmission(groundTemperatureKelvin, groundEmissivity);
  let obstructionLongwave = ${
    terrainOnly
      ? 'groundLongwave'
      : 'thermalEmission(wallTemperatureKelvin, wallEmissivity) + (1.0 - wallEmissivity) * skyLongwave'
  };
  let longwaveFromAbove = mix(obstructionLongwave, skyLongwave, skyFraction);
  let longwaveFromSide = sideSkyFraction * skyLongwave +
    sideObstructionFraction * obstructionLongwave + 0.5 * groundLongwave;
  let weightedLongwave = VERTICAL_WEIGHT * (longwaveFromAbove + groundLongwave) +
    4.0 * CARDINAL_WEIGHT * longwaveFromSide;

  let altitude = altitudeDegrees * DEGREES_TO_RADIANS;
  let azimuth = azimuthDegrees * DEGREES_TO_RADIANS;
  let horizontalSun = select(max(cos(altitude), 0.0), 0.0, abs(altitudeDegrees) == 90.0);
  // The four cardinal planes have equal body weights. Sum the positive beam projections
  // as |east| + |north|. Visibility includes a partially risen disk.
  let cardinalBeam = directNormalIrradiance * visibility * horizontalSun *
    (abs(sin(azimuth)) + abs(cos(azimuth)));
  var weightedShortwave = CARDINAL_WEIGHT * cardinalBeam;
  if (altitudeDegrees > 0.0) {
    let horizontalShortwave = ${
      hasHorizontalIrradiance
        ? 'horizontalValues[horizontalValuesOffset + index]'
        : 'directNormalIrradiance * visibility * max(sin(altitude), 0.0) + diffuseHorizontalIrradiance * skyFraction'
    };
    if (!isInRange(horizontalShortwave, 0.0, ${2 * MAXIMUM_IRRADIANCE}.0)) {
      storeTemperature(index, invalidTemperature, 0u);
      return;
    }
    // Isotropic diffuse and azimuth-mean direct illumination of an equivalent vertical surface.
    let obstructionShortwave = ${terrainOnly ? 'groundAlbedo' : 'wallAlbedo'} *
      (0.5 * diffuseHorizontalIrradiance + directNormalIrradiance * horizontalSun / PI);
    let shortwaveFromAbove = horizontalShortwave + (1.0 - skyFraction) * obstructionShortwave;
    // Eq. (4): ground reflects total downwelling shortwave, including the obstruction reflection.
    let shortwaveFromBelow = groundAlbedo * shortwaveFromAbove;
    let diffuseFromSide = sideSkyFraction * diffuseHorizontalIrradiance +
      sideObstructionFraction * obstructionShortwave + 0.5 * shortwaveFromBelow;
    weightedShortwave += VERTICAL_WEIGHT * (shortwaveFromAbove + shortwaveFromBelow) +
      4.0 * CARDINAL_WEIGHT * diffuseFromSide;
  }

  // Lindberg, Holmer and Thorsson (2008), Eqs. (1)–(2), DOI 10.1007/s00484-008-0162-7.
  let absorbed = HUMAN_SHORTWAVE_ABSORPTION * weightedShortwave + HUMAN_EMISSIVITY * weightedLongwave;
  let temperature = sqrt(sqrt(absorbed / (HUMAN_EMISSIVITY * STEFAN_BOLTZMANN))) - 273.15;
  storeTemperature(index, temperature, 1u);
`;
}
