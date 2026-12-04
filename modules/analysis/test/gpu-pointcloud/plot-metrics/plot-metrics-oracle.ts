// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = readonly [number, number, number];
type Rectangle = readonly [number, number, number, number];

export const PROBABILITIES = [0, 0.25, 0.5, 0.75, 1] as const;
export const HEIGHT_THRESHOLD = 2;
export const NO_CELL = 0xffffffff;

export const CELL_GRID = {
  width: 3,
  height: 2,
  affine: [2, 0, 10, 0, -1, 6],
  pixelInterpretation: 'area'
} as const;
export const CELL_POINTS = [
  [10, 6, -4],
  [10.5, 5.5, 2],
  [11, 5.5, 2],
  [11.5, 5.5, 10],
  [12, 5.5, 4],
  [12.5, 5.5, -3],
  [10.5, 5, 8],
  [16, 5.5, 90],
  [11, 4, 99],
  [13, 5.5, NaN],
  [14.5, 5.5, 31],
  [12.5, 4.25, 3]
] as const satisfies readonly Point[];
export const CELL_RETURN_NUMBERS = [1, 2, 0, 15, 2, 0xffffffff, 3, 1, 1, 1, 1, 16];
export const CELL_MASK = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1];
export const CELL_AREAS = [2, 2, 2, 2, 0, 2];

export const PLOT_RECTANGLES = [
  [0, 0, 4, 4],
  [2, 0, 6, 4],
  [9, 9, 10, 10]
] as const satisfies readonly Rectangle[];
export const PLOT_POINTS = [
  [1, 1, 2],
  [3, 1, 2],
  [4, 1, 10],
  [5, 1, -2],
  [3, 2, NaN],
  [3, 3, 22],
  [7, 1, 8],
  [2, 3, 6],
  [2, 1, -0]
] as const satisfies readonly Point[];
export const PLOT_RETURN_NUMBERS = [1, 2, 0xffffffff, 2, 1, 1, 1, 15, 0];
export const PLOT_MASK = [1, 1, 1, 1, 1, 0, 1, 1, 1];
export const PLOT_AREAS = [16, 16, 1];

/** Original fixture only: an axis-aligned, half-open raster in affine storage order. */
export function cellRowOf([horizontal, vertical]: Point): number {
  const column = Math.floor((horizontal - 10) / 2);
  const row = Math.floor(6 - vertical);
  return column >= 0 && column < 3 && row >= 0 && row < 2 ? row * 3 + column : NO_CELL;
}

export function pointInRectangle(
  [horizontal, vertical]: Point,
  [west, south, east, north]: Rectangle
): boolean {
  return west <= horizontal && horizontal <= east && south <= vertical && vertical <= north;
}

export type PlotMetricsOracleInput = {
  elevations: readonly number[];
  returnNumbers?: readonly number[];
  mask?: readonly number[];
  /** Source rows by group, independently enumerated from the input geometry. */
  members: readonly (readonly number[])[];
  areas: readonly number[];
  heightThreshold: number;
  probabilities: readonly number[];
};

/**
 * Dense equivalent of applying a metric function to each lidR pixel_metrics/plot_metrics group.
 * Uses numeric comparison and a local sort per group, independent of GPU key and offset layout.
 */
export function computePlotMetricsReference(input: PlotMetricsOracleInput) {
  const pointCount: number[] = [];
  const validity: number[] = [];
  const canopyCover: number[] = [];
  const pointDensity: number[] = [];
  const heightPercentile: number[] = [];
  const returnRatio: number[] = [];
  for (const [groupRow, rows] of input.members.entries()) {
    const admitted = rows.filter(
      sourceRow =>
        Number.isFinite(input.elevations[sourceRow]) && (input.mask?.[sourceRow] ?? 1) !== 0
    );
    const heights = admitted.map(sourceRow => input.elevations[sourceRow] || 0);
    heights.sort((left, right) => left - right);
    const count = heights.length;
    pointCount.push(count);
    validity.push(Number(count > 0));
    const area = input.areas[groupRow];
    const density = Math.fround(count / area);
    pointDensity.push(
      area > 0 && Number.isFinite(area) && Number.isFinite(density) ? density : NaN
    );
    canopyCover.push(
      count && Number.isFinite(input.heightThreshold)
        ? heights.filter(height => height > input.heightThreshold).length / count
        : NaN
    );
    for (const probability of input.probabilities) {
      if (!count || !(0 <= probability && probability <= 1)) {
        heightPercentile.push(NaN);
        continue;
      }
      const rank = (count - 1) * probability;
      const lowerRank = Math.floor(rank);
      const fraction = rank - lowerRank;
      const lower = heights[lowerRank];
      const upper = heights[Math.ceil(rank)];
      heightPercentile.push((1 - fraction) * lower + fraction * upper);
    }
    for (let returnNumber = 1; returnNumber <= 15; returnNumber++) {
      returnRatio.push(
        count && input.returnNumbers
          ? admitted.filter(sourceRow => input.returnNumbers![sourceRow] === returnNumber).length /
              count
          : NaN
      );
    }
  }
  return {pointCount, validity, canopyCover, pointDensity, heightPercentile, returnRatio};
}

export function makeCellReferenceInput(): PlotMetricsOracleInput {
  return {
    elevations: CELL_POINTS.map(point => point[2]),
    returnNumbers: CELL_RETURN_NUMBERS,
    mask: CELL_MASK,
    members: CELL_AREAS.map((_, groupRow) =>
      CELL_POINTS.flatMap((point, sourceRow) => (cellRowOf(point) === groupRow ? [sourceRow] : []))
    ),
    areas: CELL_AREAS,
    heightThreshold: HEIGHT_THRESHOLD,
    probabilities: PROBABILITIES
  };
}

export function makePolygonReferenceInput(): PlotMetricsOracleInput {
  return {
    elevations: PLOT_POINTS.map(point => point[2]),
    returnNumbers: PLOT_RETURN_NUMBERS,
    mask: PLOT_MASK,
    members: PLOT_RECTANGLES.map(rectangle =>
      PLOT_POINTS.flatMap((point, sourceRow) =>
        pointInRectangle(point, rectangle) ? [sourceRow] : []
      )
    ),
    areas: PLOT_AREAS,
    heightThreshold: HEIGHT_THRESHOLD,
    probabilities: PROBABILITIES
  };
}
