// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Rectangle = readonly [left: number, bottom: number, right: number, top: number];
type Point = readonly [number, number];

export type ReconciliationScene = {
  prediction: readonly Rectangle[];
  reference: readonly Rectangle[];
  /** Independently identified pairs, indexed by reference row. */
  predictionForReference: readonly (number | undefined)[];
};

export const RECONCILIATION_SCENE: ReconciliationScene = {
  prediction: [
    [40, 0, 42, 2],
    [11, 0, 13, 4],
    [1, 0, 5, 2],
    [19, 0, 25, 6],
    [50, 0, 54, 4],
    [61, 0, 63, 2]
  ],
  reference: [
    [0, 0, 4, 2],
    [10, 0, 14, 4],
    [20, 0, 24, 4],
    [30, 0, 34, 4],
    [50, 0, 54, 4]
  ],
  predictionForReference: [2, 1, 3, undefined, 4]
};

export const POLYGON_ZONES: readonly Rectangle[] = [
  [-1, -2, 2.5, 8],
  [2.5, -2, 18, 8],
  [18, -2, 35, 8],
  [39, -2, 45, 8],
  [11, -1, 13, 5]
];

export const RASTER_GRID = {
  width: 18,
  height: 3,
  affine: [4, 1, -3.5, 0, -2, 5],
  pixelInterpretation: 'area'
} as const;

export const RASTER_ZONE_COUNT = 5;
export const RASTER_NO_DATA = 4;
export const RASTER_ZONE_LABELS = new Uint32Array(RASTER_GRID.width * RASTER_GRID.height).fill(1);
RASTER_ZONE_LABELS[2 * RASTER_GRID.width] = 0;
RASTER_ZONE_LABELS[RASTER_GRID.width + 6] = 2;
RASTER_ZONE_LABELS[RASTER_GRID.width + 8] = 2;
RASTER_ZONE_LABELS[2 * RASTER_GRID.width + 10] = RASTER_NO_DATA;
RASTER_ZONE_LABELS[2 * RASTER_GRID.width + 15] = 3;
RASTER_ZONE_LABELS[RASTER_GRID.width + 13] = 5;
export const RASTER_VALIDITY = new Uint32Array(RASTER_ZONE_LABELS.length).fill(1);
RASTER_VALIDITY[2 * RASTER_GRID.width + 15] = 0;

export const NO_ROW = 0xffffffff;

function center([left, bottom, right, top]: Rectangle): Point {
  return [(left + right) / 2, (bottom + top) / 2];
}

function area([left, bottom, right, top]: Rectangle): number {
  return (right - left) * (top - bottom);
}

function aligned(rectangle: Rectangle): Rectangle {
  const [centerX, centerY] = center(rectangle);
  return [
    rectangle[0] - centerX,
    rectangle[1] - centerY,
    rectangle[2] - centerX,
    rectangle[3] - centerY
  ];
}

function vertices([left, bottom, right, top]: Rectangle): Point[] {
  return [
    [left, bottom],
    [right, bottom],
    [right, top],
    [left, top]
  ];
}

function boundaryDistance([x, y]: Point, [left, bottom, right, top]: Rectangle): number {
  const outsideX = Math.max(left - x, x - right, 0);
  const outsideY = Math.max(bottom - y, y - top, 0);
  if (outsideX || outsideY) return Math.hypot(outsideX, outsideY);
  return Math.min(x - left, right - x, y - bottom, top - y);
}

function measurePair(prediction: Rectangle, reference: Rectangle) {
  const [predictionX, predictionY] = center(prediction);
  const [referenceX, referenceY] = center(reference);
  const shifted = Math.hypot(predictionX - referenceX, predictionY - referenceY);
  const alignedPrediction = aligned(prediction);
  const alignedReference = aligned(reference);
  const reshaped = Math.max(
    ...vertices(alignedPrediction).map(point => boundaryDistance(point, alignedReference)),
    ...vertices(alignedReference).map(point => boundaryDistance(point, alignedPrediction))
  );
  const intersection =
    Math.max(0, Math.min(prediction[2], reference[2]) - Math.max(prediction[0], reference[0])) *
    Math.max(0, Math.min(prediction[3], reference[3]) - Math.max(prediction[1], reference[1]));
  return {
    distances: [shifted, reshaped],
    metrics: [
      intersection / area(reference),
      intersection / area(prediction),
      intersection / (area(reference) + area(prediction) - intersection)
    ]
  };
}

export function polygonZone([x, y]: Point): number {
  const zone = POLYGON_ZONES.findIndex(
    ([left, bottom, right, top]) => x >= left && x <= right && y >= bottom && y <= top
  );
  return zone === -1 ? NO_ROW : zone;
}

export function rasterZone([x, y]: Point, interpretation: 'area' | 'point' = 'area'): number {
  // Inversion for this fixture follows directly from y = 5 - 2*row, x = 4*column + row - 3.5.
  const row = (5 - y) / 2;
  const column = (x - row + 3.5) / 4;
  const shift = interpretation === 'point' ? 0.5 : 0;
  const cellRow = Math.floor(row + shift);
  const cellColumn = Math.floor(column + shift);
  if (
    cellRow < 0 ||
    cellRow >= RASTER_GRID.height ||
    cellColumn < 0 ||
    cellColumn >= RASTER_GRID.width
  )
    return NO_ROW;
  const index = cellRow * RASTER_GRID.width + cellColumn;
  const label = RASTER_ZONE_LABELS[index];
  return RASTER_VALIDITY[index] && label < RASTER_ZONE_COUNT && label !== RASTER_NO_DATA
    ? label
    : NO_ROW;
}

function summarize(events: readonly {event: 'matched' | 'missing' | 'extra'; flags: number}[]) {
  const matched = events.filter(event => event.event === 'matched').length;
  const missing = events.filter(event => event.event === 'missing').length;
  const extra = events.filter(event => event.event === 'extra').length;
  return {
    counts: [matched, missing, extra],
    changeCounts: [
      events.filter(event => (event.flags & 4) !== 0).length,
      events.filter(event => (event.flags & 8) !== 0).length
    ],
    metrics: [
      matched / (matched + missing),
      matched / (matched + extra),
      matched / (matched + extra + missing)
    ]
  };
}

export function referenceReconciliation(
  scene: ReconciliationScene,
  {
    shiftDistance = 0.25,
    shapeDistance = 0.25,
    getZone = () => NO_ROW,
    zoneCount = 0
  }: {
    shiftDistance?: number;
    shapeDistance?: number;
    getZone?: (point: Point) => number;
    zoneCount?: number;
  } = {}
) {
  const prediction = scene.prediction.map(rectangle => ({
    matchRow: NO_ROW,
    flags: 2,
    distances: [NaN, NaN],
    metrics: [NaN, 0, 0],
    zone: getZone(center(rectangle))
  }));
  const reference = scene.reference.map((rectangle, row) => {
    const zone = getZone(center(rectangle));
    const predictionRow = scene.predictionForReference[row];
    if (predictionRow === undefined) {
      return {
        matchRow: NO_ROW,
        flags: 1,
        distances: [NaN, NaN],
        metrics: [0, NaN, 0],
        zone
      };
    }
    const pair = measurePair(scene.prediction[predictionRow], rectangle);
    const flags =
      (pair.distances[0] > shiftDistance ? 4 : 0) + (pair.distances[1] > shapeDistance ? 8 : 0);
    prediction[predictionRow] = {matchRow: row, flags, zone, ...pair};
    return {matchRow: predictionRow, flags, zone, ...pair};
  });
  const events = [
    ...reference.map(({matchRow, flags, zone}) => ({
      event: matchRow === NO_ROW ? ('missing' as const) : ('matched' as const),
      flags,
      zone
    })),
    ...prediction
      .filter(row => row.matchRow === NO_ROW)
      .map(({flags, zone}) => ({
        event: 'extra' as const,
        flags,
        zone
      }))
  ];
  return {
    prediction,
    reference,
    summary: summarize(events),
    zones: Array.from({length: zoneCount}, (_, zone) =>
      summarize(events.filter(event => event.zone === zone))
    )
  };
}
