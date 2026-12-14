// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {OctaveBandValues, SurfaceMaterial} from './room-types';

function createSurfaceMaterial(
  name: string,
  absorption: OctaveBandValues,
  scattering: number
): Readonly<SurfaceMaterial> {
  return Object.freeze({name, absorption: Object.freeze(absorption), scattering});
}

// Typical values as tabulated in F. A. Everest and K. C. Pohlmann, Master Handbook of Acoustics
// (absorption-coefficient appendix), and L. L. Beranek, Concert Halls and Opera Houses (2004) for
// seated audience. Individual products differ; treat as representative.
/**
 * Representative surface energy absorption fractions at 125 through 4000 Hz.
 * Scattering fractions are representative and redistribute reflected energy into the diffuse field.
 */
export const ROOM_SURFACE_MATERIALS = Object.freeze({
  concrete: createSurfaceMaterial(
    'Smooth unpainted concrete',
    [0.01, 0.01, 0.02, 0.02, 0.02, 0.05],
    0.1
  ),
  brick: createSurfaceMaterial('Unglazed brick', [0.03, 0.03, 0.03, 0.04, 0.05, 0.07], 0.2),
  plaster: createSurfaceMaterial(
    'Gypsum plaster on masonry',
    [0.01, 0.02, 0.02, 0.03, 0.04, 0.05],
    0.1
  ),
  woodPanel: createSurfaceMaterial(
    'Wood panelling on studs',
    [0.28, 0.22, 0.17, 0.09, 0.1, 0.11],
    0.3
  ),
  heavyCurtain: createSurfaceMaterial(
    'Heavy velour curtain, draped',
    [0.14, 0.35, 0.55, 0.72, 0.7, 0.65],
    0.5
  ),
  glass: createSurfaceMaterial('Heavy plate glass', [0.18, 0.06, 0.04, 0.03, 0.02, 0.02], 0.1),
  carpet: createSurfaceMaterial(
    'Heavy carpet on concrete',
    [0.02, 0.06, 0.14, 0.37, 0.6, 0.65],
    0.2
  ),
  audienceSeated: createSurfaceMaterial(
    'Audience in upholstered seats',
    [0.39, 0.57, 0.8, 0.94, 0.92, 0.87],
    0.7
  ),
  marble: createSurfaceMaterial('Marble or glazed stone', [0.01, 0.01, 0.01, 0.01, 0.02, 0.02], 0.1)
});

/** Atmospheric conditions for ISO 9613-1. */
export interface AirAbsorptionOptions {
  /** Air temperature in degrees Celsius. Defaults to 20. */
  temperature?: number;
  /** Relative humidity in percent (0–100). Defaults to 50. */
  relativeHumidity?: number;
  /** Absolute air pressure in kilopascals. Defaults to 101.325. */
  pressure?: number;
}

const REFERENCE_TEMPERATURE = 293.15;
const REFERENCE_PRESSURE = 101.325;

/** Returns pure-tone atmospheric attenuation in dB/km at frequency in Hz, per ISO 9613-1:1993. */
export function computeAirAbsorption(
  frequency: number,
  {
    temperature = 20,
    relativeHumidity = 50,
    pressure = REFERENCE_PRESSURE
  }: AirAbsorptionOptions = {}
): number {
  const absoluteTemperature = temperature + 273.15;
  if (!(Number.isFinite(frequency) && frequency >= 0)) {
    throw new RangeError('frequency must be finite and non-negative in Hz');
  }
  if (!(Number.isFinite(absoluteTemperature) && absoluteTemperature > 0)) {
    throw new RangeError('temperature must be finite and above absolute zero in degrees Celsius');
  }
  if (!(relativeHumidity >= 0 && relativeHumidity <= 100)) {
    throw new RangeError('relativeHumidity must be in [0, 100] percent');
  }
  if (!(Number.isFinite(pressure) && pressure > 0)) {
    throw new RangeError('pressure must be finite and positive in kilopascals');
  }
  const temperatureRatio = absoluteTemperature / REFERENCE_TEMPERATURE;
  const pressureRatio = pressure / REFERENCE_PRESSURE;
  // ISO 9613-1 equations (3)–(5): molar concentration and molecular relaxation.
  const saturationPressureRatio = 10 ** (4.6151 - 6.8346 * (273.16 / absoluteTemperature) ** 1.261);
  const waterConcentration = (relativeHumidity * saturationPressureRatio) / pressureRatio;
  const oxygenRelaxation =
    pressureRatio *
    (24 +
      (40400 * waterConcentration * (0.02 + waterConcentration)) / (0.391 + waterConcentration));
  const nitrogenRelaxation =
    (pressureRatio / Math.sqrt(temperatureRatio)) *
    (9 + 280 * waterConcentration * Math.exp(-4.17 * (temperatureRatio ** (-1 / 3) - 1)));
  const squaredFrequency = frequency ** 2;
  const classicalAttenuation = (1.84e-11 * Math.sqrt(temperatureRatio)) / pressureRatio;
  const oxygenAttenuation =
    (0.01275 * Math.exp(-2239.1 / absoluteTemperature)) /
    (oxygenRelaxation + squaredFrequency / oxygenRelaxation);
  const nitrogenAttenuation =
    (0.1068 * Math.exp(-3352 / absoluteTemperature)) /
    (nitrogenRelaxation + squaredFrequency / nitrogenRelaxation);
  return (
    1000 *
    8.686 *
    squaredFrequency *
    (classicalAttenuation + temperatureRatio ** -2.5 * (oxygenAttenuation + nitrogenAttenuation))
  );
}

/** Atmospheric absorption in dB/km (ISO 9613-1:1993, 20 °C, 50% RH, 101.325 kPa). */
export const AIR_ABSORPTION_DECIBELS_PER_KILOMETRE: OctaveBandValues = Object.freeze([
  computeAirAbsorption(125),
  computeAirAbsorption(250),
  computeAirAbsorption(500),
  computeAirAbsorption(1000),
  computeAirAbsorption(2000),
  computeAirAbsorption(4000)
]);

const ENERGY_DECIBELS_PER_NAT = 10 * Math.LOG10E;
const AIR_ATTENUATION_COEFFICIENTS = AIR_ABSORPTION_DECIBELS_PER_KILOMETRE.map(
  decibels => decibels / (1000 * ENERGY_DECIBELS_PER_NAT)
);

/** Returns octave-band energy attenuation coefficients in inverse metres, for energy loss exp(-m × distance). */
export function getAirAttenuationCoefficients(): OctaveBandValues {
  const [lowest, low, lowMid, mid, highMid, highest] = AIR_ATTENUATION_COEFFICIENTS;
  return [lowest, low, lowMid, mid, highMid, highest];
}
