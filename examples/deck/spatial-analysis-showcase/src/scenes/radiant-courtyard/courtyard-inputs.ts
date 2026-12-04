// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUMeanRadiantTemperatureSettings} from '@luma-contributors/analysis/gpu-terrain';

export const COURTYARD = {
  widthMeters: 8,
  depthMeters: 6,
  skylineHeightMeters: 3,
  receiverHeightMeters: 1.5
} as const;

export const COURTYARD_WEATHER = {
  azimuthDegrees: 270,
  altitudeDegrees: 30,
  directNormalIrradiance: 720,
  diffuseHorizontalIrradiance: 96,
  skyTemperatureKelvin: 276,
  // Required by the weather packer. Directional mode takes both from the panels.
  groundTemperatureKelvin: 300,
  wallTemperatureKelvin: 312,
  skyEmissivity: 1,
  groundEmissivity: 0.95,
  wallEmissivity: 0.9,
  groundAlbedo: 0.2,
  wallAlbedo: 0.35
} as const satisfies GPUMeanRadiantTemperatureSettings;

export const UPPER_PANEL_DIRECTIONS = ['up', 'north', 'east', 'south', 'west'] as const;

type UpperPanelDirection = (typeof UPPER_PANEL_DIRECTIONS)[number];
type UpperPanel = readonly [
  terrainFraction: number,
  buildingFraction: number,
  terrainTemperatureKelvin: number,
  buildingTemperatureKelvin: number
];

type ReceiverSurfaces = Readonly<
  Record<UpperPanelDirection, UpperPanel> & {groundTemperatureKelvin: number}
>;

const COURTYARD_SKYLINE = [
  {
    start: [0, COURTYARD.depthMeters],
    end: [COURTYARD.widthMeters, COURTYARD.depthMeters],
    material: 'terrain',
    temperatureKelvin: 296
  },
  {
    start: [COURTYARD.widthMeters, 0],
    end: [COURTYARD.widthMeters, COURTYARD.depthMeters],
    material: 'building',
    temperatureKelvin: 319
  },
  {
    start: [0, 0],
    end: [COURTYARD.widthMeters, 0],
    material: 'terrain',
    temperatureKelvin: 306
  },
  {
    start: [0, 0],
    end: [0, COURTYARD.depthMeters],
    material: 'building',
    temperatureKelvin: 305
  }
] as const;

// Fixed midpoint grid on each rectangular face of this synthetic skyline.
const WALL_SUBDIVISIONS = 64;

/**
 * Project the four inside faces above the receiver onto its five upper panels.
 * Each face is directly visible from the interior of the rectangular courtyard.
 */
function getReceiverSurfaces(
  eastMeters: number,
  groundTemperatureKelvin: number
): ReceiverSurfaces {
  const northMeters = COURTYARD.depthMeters / 2;
  const exposedHeight = COURTYARD.skylineHeightMeters - COURTYARD.receiverHeightMeters;
  const fractions = {
    terrain: new Float64Array(UPPER_PANEL_DIRECTIONS.length),
    building: new Float64Array(UPPER_PANEL_DIRECTIONS.length)
  };
  const thermalMoments = {
    terrain: new Float64Array(UPPER_PANEL_DIRECTIONS.length),
    building: new Float64Array(UPPER_PANEL_DIRECTIONS.length)
  };

  for (const {start, end, material, temperatureKelvin} of COURTYARD_SKYLINE) {
    const startEast = start[0] - eastMeters;
    const startNorth = start[1] - northMeters;
    const eastStep = (end[0] - start[0]) / WALL_SUBDIVISIONS;
    const northStep = (end[1] - start[1]) / WALL_SUBDIVISIONS;
    const heightStep = exposedHeight / WALL_SUBDIVISIONS;
    // The cross product of the horizontal ray and edge step gives the
    // perpendicular distance times the patch width. dΩ = dA * distance / |ray|³.
    const solidAngleNumerator =
      Math.abs(startEast * northStep - startNorth * eastStep) * heightStep;
    const projected = new Float64Array(UPPER_PANEL_DIRECTIONS.length);
    for (let column = 0; column < WALL_SUBDIVISIONS; column++) {
      const eastOffset = startEast + (column + 0.5) * eastStep;
      const northOffset = startNorth + (column + 0.5) * northStep;
      for (let row = 0; row < WALL_SUBDIVISIONS; row++) {
        const upOffset = (row + 0.5) * heightStep;
        const distanceSquared = eastOffset ** 2 + northOffset ** 2 + upOffset ** 2;
        // Project by the positive panel cosine and normalize to the full panel's π.
        const weight = solidAngleNumerator / (Math.PI * distanceSquared ** 2);
        projected[0] += upOffset * weight;
        projected[1] += Math.max(0, northOffset) * weight;
        projected[2] += Math.max(0, eastOffset) * weight;
        projected[3] += Math.max(0, -northOffset) * weight;
        projected[4] += Math.max(0, -eastOffset) * weight;
      }
    }
    for (const [panelIndex, fraction] of projected.entries()) {
      fractions[material][panelIndex] += fraction;
      thermalMoments[material][panelIndex] += fraction * temperatureKelvin ** 4;
    }
  }

  function getPanel(panelIndex: number): UpperPanel {
    const terrainFraction = fractions.terrain[panelIndex];
    const buildingFraction = fractions.building[panelIndex];
    // Equivalent temperatures preserve the projected longwave emission from each material.
    return [
      terrainFraction,
      buildingFraction,
      terrainFraction > 0
        ? (thermalMoments.terrain[panelIndex] / terrainFraction) ** 0.25
        : Number.NaN,
      buildingFraction > 0
        ? (thermalMoments.building[panelIndex] / buildingFraction) ** 0.25
        : Number.NaN
    ];
  }

  return {
    up: getPanel(0),
    north: getPanel(1),
    east: getPanel(2),
    south: getPanel(3),
    west: getPanel(4),
    groundTemperatureKelvin
  };
}

/** One west-to-east raster cell per receiver at the two cell centers. */
export const COURTYARD_RECEIVERS = [
  {
    id: 'shaded',
    label: 'Shaded receiver',
    eastMeters: COURTYARD.widthMeters / 4,
    surfaces: getReceiverSurfaces(COURTYARD.widthMeters / 4, 297)
  },
  {
    id: 'sunlit',
    label: 'Sunlit receiver',
    eastMeters: (3 * COURTYARD.widthMeters) / 4,
    surfaces: getReceiverSurfaces((3 * COURTYARD.widthMeters) / 4, 318)
  }
] as const satisfies readonly {
  id: string;
  label: string;
  eastMeters: number;
  surfaces: ReceiverSurfaces;
}[];

export const RECEIVER_PLANE_SHADOW_LENGTH_METERS =
  (COURTYARD.skylineHeightMeters - COURTYARD.receiverHeightMeters) /
  Math.tan((COURTYARD_WEATHER.altitudeDegrees * Math.PI) / 180);

/** Binary center-ray visibility for the fixed due-west sun. */
export function getCourtyardSunVisibility(eastMeters: number): 0 | 1 {
  return eastMeters > RECEIVER_PLANE_SHADOW_LENGTH_METERS ? 1 : 0;
}

export function getCourtyardPanelSkyFraction(
  surfaces: ReceiverSurfaces,
  direction: UpperPanelDirection
): number {
  const [terrainFraction, buildingFraction] = surfaces[direction];
  return (direction === 'up' ? 1 : 0.5) - terrainFraction - buildingFraction;
}

/** Packs six float32x4 rows per cell, with no padding between cells. */
export function packCourtyardDirectionalSurfaces(
  surfaces: readonly ReceiverSurfaces[]
): Float32Array {
  return Float32Array.from(
    surfaces.flatMap(cell => [
      ...UPPER_PANEL_DIRECTIONS.flatMap(direction => cell[direction]),
      cell.groundTemperatureKelvin,
      Number.NaN,
      Number.NaN,
      Number.NaN
    ])
  );
}
