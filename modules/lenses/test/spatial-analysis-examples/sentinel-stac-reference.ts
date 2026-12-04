// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ProjectedGrid} from '../../../../examples/deck/spatial-analysis-showcase/src/data/remote/sentinel';
import recording from './sentinel-stac-recording.json';

export const SENTINEL_REPLAY_ROOT = 'https://earth-search.aws.element84.com/v1';
export const SENTINEL_REPLAY_SEARCH = `${SENTINEL_REPLAY_ROOT}/search`;

const [west, south, east, north] = recording.query.bbox;
export const SENTINEL_REPLAY_QUERY = {
  ids: recording.query.ids,
  bbox: [west, south, east, north] as const,
  datetime: recording.query.datetime,
  limit: recording.query.limit
};

// The crop excludes the leftmost column of both 3 × 2 TIFFs.
export const SENTINEL_REPLAY_GRID: ProjectedGrid = {
  bounds: [600010, 4499980, 600030, 4500000],
  width: 2,
  height: 2,
  cellSize: 10
};

// The first scene's calibrated 0.25 vs 0.05 gives ±2/3. The second gives ±1/2.
// Equal 4,000 samples give zero. One raw zero is no-data even with a nonzero offset.
export const SENTINEL_NDVI_REFERENCE = [
  [2 / 3, -2 / 3, 0, Number.NaN],
  [-0.5, 0.5, 0, Number.NaN]
];
export const SENTINEL_NDVI_VALIDITY = [1, 1, 1, 0];

export function getSentinelReplayResponse(destination: URL): Response | undefined {
  if (destination.href === SENTINEL_REPLAY_ROOT) return Response.json(recording.root);
  if (`${destination.origin}${destination.pathname}` === SENTINEL_REPLAY_SEARCH) {
    const page = destination.searchParams.has('next') ? 1 : 0;
    return Response.json(recording.pages[page]);
  }
  return undefined;
}
