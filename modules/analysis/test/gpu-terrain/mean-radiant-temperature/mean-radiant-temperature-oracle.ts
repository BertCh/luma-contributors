// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUMeanRadiantTemperatureSettings} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters';

export type RadiantTemperatureOracleCell = {
  skyFraction: number;
  sunVisibility: number;
  building?: number;
  maskValid?: boolean;
};

const STEFAN_BOLTZMANN = 5.670374419e-8;

/**
 * Float64 panel reference for valid meteorological settings. Evaluates each cardinal normal
 * explicitly, then combines six separately computed fluxes (Lindberg et al. Eqs. 1–2).
 */
export function computeRadiantTemperatureOracle(
  settings: GPUMeanRadiantTemperatureSettings,
  cell: RadiantTemperatureOracleCell,
  obstructionModel: 'urban' | 'terrain-only' = 'urban'
): number {
  const {skyFraction, sunVisibility} = cell;
  if (
    cell.building ||
    cell.maskValid === false ||
    !(skyFraction >= 0 && skyFraction <= 1) ||
    !(sunVisibility >= 0 && sunVisibility <= 1)
  ) {
    return Number.NaN;
  }
  const {
    skyTemperatureKelvin,
    groundTemperatureKelvin,
    wallTemperatureKelvin,
    skyEmissivity = 1,
    groundEmissivity = 0.95,
    wallEmissivity = 0.95,
    groundAlbedo = 0.15,
    wallAlbedo = 0.15
  } = settings;
  const altitude = (settings.altitudeDegrees * Math.PI) / 180;
  const azimuth = (settings.azimuthDegrees * Math.PI) / 180;
  const daylight = settings.altitudeDegrees > 0;
  const beamAtReceiver = settings.directNormalIrradiance * sunVisibility;
  const diffuse = daylight ? settings.diffuseHorizontalIrradiance : 0;
  const skyRadiance = skyEmissivity * STEFAN_BOLTZMANN * skyTemperatureKelvin ** 4;
  const groundRadiance = groundEmissivity * STEFAN_BOLTZMANN * groundTemperatureKelvin ** 4;
  const obstructionRadiance =
    obstructionModel === 'terrain-only'
      ? groundRadiance
      : wallEmissivity * STEFAN_BOLTZMANN * wallTemperatureKelvin ** 4 +
        (1 - wallEmissivity) * skyRadiance;
  const obstructionAlbedo = obstructionModel === 'terrain-only' ? groundAlbedo : wallAlbedo;
  const obstructionAltitude = Math.acos(Math.sqrt(skyFraction));
  const obstructionIncidentBeam = daylight
    ? settings.directNormalIrradiance * Math.cos(altitude)
    : 0;
  const obstructionShortwave =
    obstructionAlbedo * (diffuse / 2 + obstructionIncidentBeam / Math.PI);
  const above = {
    longwave: skyFraction * skyRadiance + (1 - skyFraction) * obstructionRadiance,
    shortwave:
      beamAtReceiver * Math.max(0, Math.sin(altitude)) +
      skyFraction * diffuse +
      (1 - skyFraction) * obstructionShortwave,
    weight: 0.06
  };
  const below = {
    longwave: groundRadiance,
    shortwave: groundAlbedo * above.shortwave,
    weight: 0.06
  };
  // Integral of cos(elevation)² over the blocked elevation band, divided by pi.
  const obstructionFraction =
    (obstructionAltitude / 2 + Math.sin(2 * obstructionAltitude) / 4) * (2 / Math.PI);
  const skySideFraction = 0.5 - obstructionFraction;
  const cardinalPanels = [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2].map(heading => ({
    longwave:
      skySideFraction * skyRadiance +
      obstructionFraction * obstructionRadiance +
      groundRadiance / 2,
    shortwave:
      beamAtReceiver * Math.max(0, Math.cos(altitude) * Math.cos(heading - azimuth)) +
      skySideFraction * diffuse +
      obstructionFraction * obstructionShortwave +
      below.shortwave / 2,
    weight: 0.22
  }));
  const absorbed = [above, below, ...cardinalPanels].reduce(
    (sum, {shortwave, longwave, weight}) => sum + weight * (0.7 * shortwave + 0.97 * longwave),
    0
  );
  return (absorbed / (0.97 * STEFAN_BOLTZMANN)) ** 0.25 - 273.15;
}

export const BLACK_SURROUNDINGS_WEATHER: GPUMeanRadiantTemperatureSettings = {
  azimuthDegrees: 0,
  altitudeDegrees: -10,
  directNormalIrradiance: 0,
  diffuseHorizontalIrradiance: 0,
  skyTemperatureKelvin: 300,
  groundTemperatureKelvin: 300,
  wallTemperatureKelvin: 300,
  skyEmissivity: 1,
  groundEmissivity: 1,
  wallEmissivity: 1,
  groundAlbedo: 0,
  wallAlbedo: 0
};
