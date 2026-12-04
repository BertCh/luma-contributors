// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUMeanRadiantTemperatureSettings} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters';

type UpperPanel = readonly [
  terrainFraction: number,
  buildingFraction: number,
  terrainTemperatureKelvin: number,
  buildingTemperatureKelvin: number
];

export type DirectionalSurfaceCell = {
  up: UpperPanel;
  north: UpperPanel;
  east: UpperPanel;
  south: UpperPanel;
  west: UpperPanel;
  groundTemperatureKelvin: number;
};

const OPEN_PANEL: UpperPanel = [0, 0, Number.NaN, Number.NaN];
const ENCLOSED_SIDE: UpperPanel = [0.25, 0.25, 300, 300];

export const OPEN_SKY: DirectionalSurfaceCell = {
  up: OPEN_PANEL,
  north: OPEN_PANEL,
  east: OPEN_PANEL,
  south: OPEN_PANEL,
  west: OPEN_PANEL,
  groundTemperatureKelvin: 300
};

export const ENCLOSURE: DirectionalSurfaceCell = {
  up: [0.5, 0.5, 300, 300],
  north: ENCLOSED_SIDE,
  east: ENCLOSED_SIDE,
  south: ENCLOSED_SIDE,
  west: ENCLOSED_SIDE,
  groundTemperatureKelvin: 300
};

const WALLED_SIDE: UpperPanel = [0, 0.5, Number.NaN, 300];

export const WALLED_ENCLOSURE: DirectionalSurfaceCell = {
  up: [0, 1, Number.NaN, 300],
  north: WALLED_SIDE,
  east: WALLED_SIDE,
  south: WALLED_SIDE,
  west: WALLED_SIDE,
  groundTemperatureKelvin: 300
};

export const WARM_EAST: DirectionalSurfaceCell = {
  ...ENCLOSURE,
  east: [0, 0.5, Number.NaN, 340]
};

export const MIXED_SURFACES: DirectionalSurfaceCell = {
  up: [0.25, 0.5, 305, 335],
  north: [0, 0.375, Number.NaN, 320],
  east: [0.125, 0.25, 280, 340],
  south: OPEN_PANEL,
  west: [0.25, 0, 290, Number.NaN],
  groundTemperatureKelvin: 315
};

/** Test fixture encoder. A sentinel row precedes the data to exercise the binding offset. */
export function packDirectionalSurfaceCells(
  cells: readonly DirectionalSurfaceCell[]
): Float32Array {
  return new Float32Array([
    -1,
    -1,
    -1,
    -1,
    ...cells.flatMap(cell => [
      ...cell.up,
      ...cell.north,
      ...cell.east,
      ...cell.south,
      ...cell.west,
      cell.groundTemperatureKelvin,
      Number.NaN,
      Number.NaN,
      Number.NaN
    ])
  ]);
}

/** Calculate flux on each of the six panels independently, then take the fourth root. */
export function computeDirectionalTemperatureOracle(
  weather: GPUMeanRadiantTemperatureSettings,
  cell: DirectionalSurfaceCell,
  sunVisibility: number
): number {
  const {
    skyEmissivity = 1,
    groundEmissivity = 0.95,
    wallEmissivity = 0.95,
    groundAlbedo = 0.15,
    wallAlbedo = 0.15
  } = weather;
  const stefanBoltzmann = 5.670374419e-8;
  const skyRadiance = skyEmissivity * stefanBoltzmann * weather.skyTemperatureKelvin ** 4;
  const groundRadiance = groundEmissivity * stefanBoltzmann * cell.groundTemperatureKelvin ** 4;
  const altitude = (weather.altitudeDegrees * Math.PI) / 180;
  const azimuth = (weather.azimuthDegrees * Math.PI) / 180;
  const horizontalSun = Math.abs(weather.altitudeDegrees) === 90 ? 0 : Math.cos(altitude);
  const diffuse = weather.altitudeDegrees > 0 ? weather.diffuseHorizontalIrradiance : 0;
  const obstructionIllumination =
    weather.altitudeDegrees > 0
      ? diffuse / 2 + (weather.directNormalIrradiance * horizontalSun) / Math.PI
      : 0;
  const visibleBeam = weather.directNormalIrradiance * sunVisibility;

  function getUpperFlux(
    [terrainFraction, buildingFraction, terrainTemperature, buildingTemperature]: UpperPanel,
    upperFraction: number,
    beamProjection: number
  ) {
    const skyFraction = upperFraction - terrainFraction - buildingFraction;
    const terrainRadiance = terrainFraction
      ? groundEmissivity * stefanBoltzmann * terrainTemperature ** 4
      : 0;
    // The model uses open-sky longwave for wall reflection in every direction.
    const buildingRadiance = buildingFraction
      ? wallEmissivity * stefanBoltzmann * buildingTemperature ** 4 +
        (1 - wallEmissivity) * skyRadiance
      : 0;
    return {
      longwave:
        skyFraction * skyRadiance +
        terrainFraction * terrainRadiance +
        buildingFraction * buildingRadiance,
      shortwave:
        visibleBeam * Math.max(0, beamProjection) +
        diffuse * skyFraction +
        terrainFraction * groundAlbedo * obstructionIllumination +
        buildingFraction * wallAlbedo * obstructionIllumination
    };
  }

  const upwardFlux = getUpperFlux(cell.up, 1, Math.sin(altitude));
  const downwardFlux = {longwave: groundRadiance, shortwave: groundAlbedo * upwardFlux.shortwave};
  const cardinalFluxes = [cell.north, cell.east, cell.south, cell.west].map((panel, direction) => {
    const compassAngle = (direction * Math.PI) / 2;
    const flux = getUpperFlux(panel, 0.5, horizontalSun * Math.cos(azimuth - compassAngle));
    return {
      longwave: flux.longwave + downwardFlux.longwave / 2,
      shortwave: flux.shortwave + downwardFlux.shortwave / 2
    };
  });
  const absorbed = [upwardFlux, downwardFlux, ...cardinalFluxes].reduce(
    (sum, flux, panelIndex) =>
      sum + (panelIndex < 2 ? 0.06 : 0.22) * (0.97 * flux.longwave + 0.7 * flux.shortwave),
    0
  );
  return (absorbed / (0.97 * stefanBoltzmann)) ** 0.25 - 273.15;
}
