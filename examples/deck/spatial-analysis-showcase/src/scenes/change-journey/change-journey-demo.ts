// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CHANGE_JOURNEY_NO_ZONE, type ChangeJourneyInput} from './change-journey-input';

export const CHANGE_JOURNEY_DEMO_WIDTH = 6;
export const CHANGE_JOURNEY_DEMO_HEIGHT = 4;
export const CHANGE_JOURNEY_DEMO_AFFINE = [10, 0, 500000, 0, -10, 4200000] as const;

export function makeChangeJourneyDemo(
  west: string | Blob,
  east: string | Blob
): ChangeJourneyInput {
  const width = CHANGE_JOURNEY_DEMO_WIDTH;
  const height = CHANGE_JOURNEY_DEMO_HEIGHT;
  const dates = [3, 9, 16, 24, 32, 43, 53];
  const rows = Uint32Array.from({length: width * height}, (_, cell) =>
    Math.floor((cell % width) / 2)
  );
  rows[0] = CHANGE_JOURNEY_NO_ZONE;
  return {
    grid: {
      width,
      height,
      affine: CHANGE_JOURNEY_DEMO_AFFINE,
      pixelInterpretation: 'area',
      coordinateReferenceSystem: {authority: 'EPSG:32610'}
    },
    historySliceCount: 4,
    bandwidth: 0.25,
    criticalValue: 2,
    zones: {
      datasetId: 'change-journey:administrative-grids',
      ids: ['West', 'Central', 'East', 'Outside window'],
      rows
    },
    periods: dates.map((day, band) => {
      const timeMilliseconds = Date.UTC(2026, 0, day);
      return {
        timeMilliseconds,
        acquisitions: [
          {
            datasetId: 'change-journey:west-cog',
            source: west,
            window: [0, 0, width, height],
            band,
            timeMilliseconds
          },
          {
            datasetId: 'change-journey:east-cog',
            source: east,
            window: [0, 0, width - 1, height],
            band,
            timeMilliseconds
          }
        ]
      };
    })
  };
}

/** Load the two original, generated COGs as Blobs so static hosts need no range configuration. */
export async function loadChangeJourneyDemo(signal?: AbortSignal): Promise<ChangeJourneyInput> {
  // Vite delivers the files, while the story checker can bundle this module without a TIFF loader.
  const urls = [
    new URL('./change-journey-west.tif?no-inline', import.meta.url),
    new URL('./change-journey-east.tif?no-inline', import.meta.url)
  ];
  const [west, east] = await Promise.all(
    urls.map(async url => {
      const response = await fetch(url, {signal});
      if (!response.ok)
        throw new Error(`change-journey demo COG request failed with HTTP ${response.status}`);
      return response.blob();
    })
  );
  return makeChangeJourneyDemo(west, east);
}
