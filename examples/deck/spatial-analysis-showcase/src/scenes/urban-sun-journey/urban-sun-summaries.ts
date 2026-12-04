// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  summarizeTerrainExposureAlongLine,
  type TerrainExposureRaster
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getUrbanSunCellBounds,
  getUrbanSunRectangle,
  URBAN_SUN_CELL_COUNT,
  URBAN_SUN_GRID,
  URBAN_SUN_ROOFS,
  URBAN_SUN_STREETS,
  type UrbanSunPosition
} from './urban-sun-data';

/** The authored roofs are grid-aligned and disjoint in this fixture. */
export function getUrbanSunRoofZones(): Uint32Array {
  const zones = new Uint32Array(URBAN_SUN_CELL_COUNT).fill(0xffffffff);
  for (const [roofIndex, {bounds}] of URBAN_SUN_ROOFS.entries()) {
    const [roofWest, roofSouth, roofEast, roofNorth] = bounds;
    for (let cell = 0; cell < zones.length; cell++) {
      const [west, south, east, north] = getUrbanSunCellBounds(cell);
      if (west >= roofWest && east <= roofEast && south >= roofSouth && north <= roofNorth) {
        zones[cell] = roofIndex;
      }
    }
  }
  return zones;
}

export function materializeUrbanSunRoofs(
  roofHeights: Float32Array,
  validCount: Uint32Array,
  shadowSums: Float32Array,
  insolationSums: Float32Array,
  skyViewMeans: Float32Array
) {
  const [eastStep, , , , northStep] = URBAN_SUN_GRID.affine;
  const cellArea = Math.abs(eastStep * northStep);
  return URBAN_SUN_ROOFS.map((roof, roofIndex) => {
    const [west, south, east, north] = roof.bounds;
    const count = validCount[roofIndex];
    const shadowSum = count === 0 ? 0 : shadowSums[roofIndex];
    const insolationSum = count === 0 ? 0 : insolationSums[roofIndex];
    return {
      ...roof,
      heightMeters: roofHeights[roofIndex],
      polygon: getUrbanSunRectangle(roof.bounds),
      areaMetersSquared: (east - west) * (north - south),
      validAreaMetersSquared: cellArea * count,
      shadowSquareMeterHours: cellArea * shadowSum,
      energyWattHours: cellArea * insolationSum,
      shadowHours: shadowSum / count,
      insolation: insolationSum / count,
      skyViewFactor: skyViewMeans[roofIndex],
      validity: Number(count > 0)
    };
  });
}

export function materializeUrbanSunStreets(raster: TerrainExposureRaster) {
  return URBAN_SUN_STREETS.map(street => {
    const {start, end} = street;
    const path: readonly UrbanSunPosition[] = [start, end];
    return {
      ...street,
      path,
      ...summarizeTerrainExposureAlongLine(URBAN_SUN_GRID, start, end, raster)
    };
  });
}
