// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {Device} from '@luma.gl/core/api';
import {computeLidarJourneyCanopy} from './lidar-journey-canopy';
import {LIDAR_JOURNEY_ID, type LidarJourneyInput} from './lidar-journey-input';
import {computeLidarJourneyRoofs} from './lidar-journey-roofs';

/** Run one bounded LiDAR plot. Returned columns are owned host arrays and survive GPU cleanup. */
export async function runLidarJourney(
  device: Device,
  input: LidarJourneyInput,
  signal?: AbortSignal
) {
  signal?.throwIfAborted();
  const plot = {
    ...input,
    positions: input.positions.slice(),
    classifications: input.classifications.slice(),
    sourceRows: input.sourceRows.slice(),
    returnNumber: input.returnNumber?.slice(),
    rasterPositions: input.rasterPositions.slice(),
    cellRows: input.cellRows.slice()
  };
  const sourceFrame = structuredClone({
    lasFrame: plot.lasFrame,
    projectionOrigin: plot.projectionOrigin,
    verticalDatum: plot.verticalDatum
  });
  const canopy = await computeLidarJourneyCanopy(device, plot, signal);
  const roofWindows = await computeLidarJourneyRoofs(device, plot, canopy.points, signal);
  signal?.throwIfAborted();
  const project = plot.projectToLongitudeLatitude;
  const roofs = roofWindows.flatMap(({roof}) => {
    if (!roof) return [];
    const exportRing = roof.ring.map(([east, north]): [number, number] => {
      if (!project) return [east, north];
      const [longitude, latitude] = project(east, north);
      validateRequirement(
        LIDAR_JOURNEY_ID,
        Math.abs(longitude) <= 180 && Math.abs(latitude) <= 90,
        'projectToLongitudeLatitude must return finite longitude and latitude within CRS84 bounds'
      );
      return [longitude, latitude];
    });
    return [{...roof, exportRing}];
  });
  return {
    sourceId: plot.sourceId,
    sourcePointCount: plot.sourcePointCount,
    sourceFrame,
    grid: plot.grid,
    geometryCRS: project ? ('OGC:CRS84' as const) : null,
    ...canopy,
    points: {
      ...canopy.points,
      positions: plot.positions,
      sourceRows: plot.sourceRows,
      sourceClassifications: plot.classifications,
      cellRows: plot.cellRows,
      returnNumber: plot.returnNumber
    },
    roofWindows,
    roofs
  };
}

export type LidarJourneyResult = Awaited<ReturnType<typeof runLidarJourney>>;
