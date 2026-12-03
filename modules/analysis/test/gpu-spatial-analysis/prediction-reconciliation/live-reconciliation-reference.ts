// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  referenceReconciliation,
  type ReconciliationScene,
  type Rectangle
} from './prediction-reconciliation-reference';

export const LIVE_RECONCILIATION_GRID = {
  width: 9,
  height: 3,
  affine: [1, 0, 0, 0, 1, 0],
  pixelInterpretation: 'area'
} as const;
// The x origin straddles column edge 1 for an inactive centroid at (0, 0). The live
// half-integer centroids stay safely inside their cells, one column right of the image grid.
export const LIVE_RECONCILIATION_ZONE_GRID = {
  ...LIVE_RECONCILIATION_GRID,
  affine: [1, 0, -(1 + 2 ** -25), 0, 1, -0.25]
} as const;
export const LIVE_RECONCILIATION_CAPACITY = 4;
export const LIVE_RECONCILIATION_ZONE_COUNT = 2;
export const LIVE_RECONCILIATION_ZONE_POLYGONS: readonly Rectangle[] = [
  [0, 0, 4, 3],
  [4, 0, 9, 3]
];
export const LIVE_RECONCILIATION_ZONE_LABELS = Uint32Array.from(
  {length: LIVE_RECONCILIATION_GRID.width * LIVE_RECONCILIATION_GRID.height},
  (_, index) => Number(index % LIVE_RECONCILIATION_GRID.width >= 5)
);

// Only row 1 contains foreground pixels. Columns are separated by background, so each lit
// pixel independently yields the unit square [column, 1] to [column + 1, 2].
export const LIVE_RECONCILIATION_FRAMES = [[1], [1, 3, 5], [5], [], [3, 5]] as const;
const REFERENCE_COLUMNS = [1, 3, 7];

function pixelFootprint(column: number): Rectangle {
  return [column, 1, column + 1, 2];
}

export function getLiveReconciliationScene(columns: readonly number[]): ReconciliationScene {
  return {
    prediction: columns.map(pixelFootprint),
    reference: REFERENCE_COLUMNS.map(pixelFootprint),
    predictionForReference: REFERENCE_COLUMNS.map(column => {
      const row = columns.indexOf(column);
      return row < 0 ? undefined : row;
    })
  };
}

export function getLiveReconciliationReference(columns: readonly number[]) {
  return referenceReconciliation(getLiveReconciliationScene(columns), {
    getZone: ([centerX]) => Number(centerX >= 4),
    zoneCount: LIVE_RECONCILIATION_ZONE_COUNT
  });
}
