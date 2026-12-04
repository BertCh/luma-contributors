// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_CROWN = 0xffffffff;
export const CROWN_GRID = {origin: [20, 30] as const, cellSize: 1, width: 14, height: 5};
export const CROWN_SETTINGS = {minimumHeight: 2, radius: 1.25, minimumDrop: 0};
export const CROWN_ROW = 1;

export type CrownPlot = {
  grid: {
    origin: readonly [number, number];
    cellSize: number;
    width: number;
    height: number;
  };
  positions: Float32Array;
  classifications: Uint32Array;
};

export function makeCrownPlot(bridge: boolean, diagonalSpur = false): CrownPlot {
  const heights = [0, 2, 4, 14, 14, 4, 2, 0, 2, 4, 10, 4, 2, 0];
  if (bridge) heights[7] = 2;
  const positions: number[] = [];
  const classifications: number[] = [];
  const add = (x: number, y: number, height: number, classification: number) => {
    positions.push(x, y, height);
    classifications.push(classification);
  };
  // Reverse cell order relative to the raster, and put each top return before its ground return.
  for (let column = heights.length - 1; column >= 0; column--) {
    if (heights[column] === 0) continue;
    const ground = 100 + column;
    add(20.5 + column, 33.5, ground + heights[column], 5);
    add(20.5 + column, 33.5, ground, 2);
  }
  if (!bridge) add(27.5, 33.5, 120, 5); // High return in the moat, but no classified ground.
  add(23, 33, 105, 5); // Both interior faces, height exactly two. The point-cloud grid owns face ties.
  add(23.5, 33.5, 104, 5); // Below the tree-height cutoff in an assigned cell.
  add(23.5, 33.5, 106, 2); // Classified ground, even though it is three metres above the cell minimum.
  add(34, 33.5, 150, 5); // Upper X boundary is outside.
  add(23.5, 35, 150, 5); // Upper Y boundary is outside.
  add(23.5, 33.5, Infinity, 5);
  add(20.5, 33.5, 100, 2);
  add(20.5, 33.5, 101, 5); // Supported ground, but canopy below the cutoff.
  if (diagonalSpur) {
    add(20.5, 34.5, 100, 2);
    add(20.5, 34.5, 102, 5);
  }
  return {
    grid: CROWN_GRID,
    positions: Float32Array.from(positions),
    classifications: Uint32Array.from(classifications)
  };
}

/** Builds southward raster cells from deliberately specified ground and canopy returns. */
function makeCellPlot(
  grid: CrownPlot['grid'],
  cells: readonly (readonly [cell: number, ground: number, canopy: number])[],
  otherReturns: readonly (readonly [cell: number, elevation: number, classification: number])[] = []
): CrownPlot {
  const returns = [
    ...cells.flatMap(
      ([cell, ground, canopy]) =>
        [
          [cell, ground, 2],
          [cell, canopy, 5]
        ] as const
    ),
    ...otherReturns
  ];
  const {width, height, origin, cellSize} = grid;
  return {
    grid,
    positions: Float32Array.from(
      returns.flatMap(([cell, elevation]) => [
        origin[0] + ((cell % width) + 0.5) * cellSize,
        origin[1] + (height - Math.floor(cell / width) - 0.5) * cellSize,
        elevation
      ])
    ),
    classifications: Uint32Array.from(returns, ([, , classification]) => classification)
  };
}

export function makeIndentedPlateauPlot() {
  return makeCellPlot(
    {origin: [20, 30], cellSize: 1, width: 3, height: 2},
    [0, 2, 3, 4, 5].map(cell => [cell, 0, 8] as const)
  );
}

export function makeHeightCutoffPlot() {
  const maximum = Math.fround(3.4028234663852886e38);
  return makeCellPlot({origin: [20, 30], cellSize: 1, width: 2, height: 1}, [
    [0, 0.3, 2.3],
    [1, -maximum, maximum]
  ]);
}

export function makeVerticalCrownPlot() {
  return makeCellPlot(
    {origin: [10, 20], cellSize: 2, width: 3, height: 3},
    [
      [1, 1, 15],
      [4, 1, 9],
      [7, 1, 3],
      [5, 1, 3]
    ],
    [
      [1, 5, 8],
      [4, 3, 8],
      [1, 8, 8]
    ]
  );
}

function getNeighbors(cell: number, width: number, height: number): number[] {
  const column = cell % width;
  const row = Math.floor(cell / width);
  const neighbors: number[] = [];
  if (row > 0) neighbors.push(cell - width);
  if (column > 0) neighbors.push(cell - 1);
  if (column + 1 < width) neighbors.push(cell + 1);
  if (row + 1 < height) neighbors.push(cell + width);
  return neighbors;
}

/** Independent frontier scan ordered by descending bottleneck height and FIFO insertion order. */
export function floodCrownMarkers(
  heights: readonly number[],
  markers: readonly number[],
  width: number,
  height: number,
  maximumSteps = heights.length
) {
  const labels = heights.map((value, cell) =>
    Number.isFinite(value) && markers[cell] > 0 ? markers[cell] : MISSING_CROWN
  );
  const frontier = markers.flatMap((marker, cell) =>
    marker > 0 && Number.isFinite(heights[cell]) ? [{cell, bottleneck: heights[cell]}] : []
  );
  for (let step = 0; step < maximumSteps && frontier.length > 0; step++) {
    // A strict inequality retains the oldest entry on a tie, without modeling a heap.
    const next = frontier.reduce(
      (best, current, index) => (current.bottleneck > frontier[best].bottleneck ? index : best),
      0
    );
    const [entry] = frontier.splice(next, 1);
    for (const neighbor of getNeighbors(entry.cell, width, height)) {
      if (!Number.isFinite(heights[neighbor]) || labels[neighbor] !== MISSING_CROWN) continue;
      labels[neighbor] = labels[entry.cell];
      frontier.push({cell: neighbor, bottleneck: Math.min(entry.bottleneck, heights[neighbor])});
    }
  }
  const converged = frontier.length === 0;
  return {
    converged,
    labels: converged
      ? labels
      : labels.map((label, cell) => (markers[cell] > 0 ? label : MISSING_CROWN))
  };
}

/** Simple plot implementation with float32 heights at each elevation-difference cutoff. */
export function computeCrownPlot(
  plot: CrownPlot,
  rowDirection: 'south' | 'north' = 'south',
  settings = CROWN_SETTINGS,
  maximumSteps?: number,
  groundClass = 2
) {
  const {
    grid: {width, height, origin, cellSize},
    positions,
    classifications
  } = plot;
  const cells = Array.from({length: width * height}, (_, cell) => cell);
  const cellOfPoint = Array.from(classifications, (_, pointRow) => {
    const [x, y, z] = positions.subarray(3 * pointRow, 3 * pointRow + 3);
    const column = Math.floor((x - origin[0]) / cellSize);
    const northRow = Math.floor((y - origin[1]) / cellSize);
    if (
      !Number.isFinite(z) ||
      !(column >= 0 && column < width && northRow >= 0 && northRow < height)
    ) {
      return -1;
    }
    const row = rowDirection === 'south' ? height - 1 - northRow : northRow;
    return row * width + column;
  });
  const minimum = cells.map(() => Infinity);
  const maximum = cells.map(() => -Infinity);
  cellOfPoint.forEach((cell, pointRow) => {
    if (cell < 0) return;
    const elevation = positions[3 * pointRow + 2];
    maximum[cell] = Math.max(maximum[cell], elevation);
    if (classifications[pointRow] === groundClass)
      minimum[cell] = Math.min(minimum[cell], elevation);
  });
  const canopy = cells.map(cell => {
    const value = Math.fround(maximum[cell] - minimum[cell]);
    return Number.isFinite(value) && value >= settings.minimumHeight ? value : NaN;
  });
  const smoothed = canopy.map((value, cell) => {
    if (!Number.isFinite(value)) return NaN;
    const heights = [cell, ...getNeighbors(cell, width, height)]
      .map(neighbor => canopy[neighbor])
      .filter(Number.isFinite);
    return Math.fround(heights.reduce((total, value) => total + value, 0) / heights.length);
  });
  const radiusSquared = settings.radius ** 2;
  const markers = smoothed.map((value, cell) => {
    if (!Number.isFinite(value)) return 0;
    const centerColumn = cell % width;
    const centerRow = Math.floor(cell / width);
    const ring = [];
    for (const candidate of cells) {
      if (candidate === cell || !Number.isFinite(smoothed[candidate])) continue;
      const columnOffset = (candidate % width) - centerColumn;
      const rowOffset = Math.floor(candidate / width) - centerRow;
      if ((columnOffset ** 2 + rowOffset ** 2) * cellSize ** 2 > radiusSquared) continue;
      if (smoothed[candidate] > value || (smoothed[candidate] === value && candidate < cell))
        return 0;
      // With this disc a point is at the ring if its farthest adjacent corner is outside.
      if (
        ((Math.abs(columnOffset) + 1) ** 2 + (Math.abs(rowOffset) + 1) ** 2) * cellSize ** 2 >
        radiusSquared
      ) {
        ring.push(smoothed[candidate]);
      }
    }
    return value - Math.max(...ring) >= settings.minimumDrop ? cell + 1 : 0;
  });
  const {converged, labels: crowns} = floodCrownMarkers(
    smoothed,
    markers,
    width,
    height,
    maximumSteps
  );
  const points = cellOfPoint.map((cell, pointRow) => {
    if (cell < 0 || classifications[pointRow] === groundClass) return MISSING_CROWN;
    const height = Math.fround(positions[3 * pointRow + 2] - minimum[cell]);
    return Number.isFinite(height) && height >= settings.minimumHeight
      ? crowns[cell]
      : MISSING_CROWN;
  });
  const trees = markers.flatMap((marker, cell) => {
    if (!marker) return [];
    const row = Math.floor(cell / width);
    const northRow = rowDirection === 'south' ? height - 1 - row : row;
    const crownCells = cells.filter(candidate => crowns[candidate] === marker);
    return [
      {
        id: marker,
        position: [
          Math.fround(origin[0] + ((cell % width) + 0.5) * cellSize),
          Math.fround(origin[1] + (northRow + 0.5) * cellSize),
          smoothed[cell]
        ],
        cellCount: crownCells.length,
        pointCount: points.filter(label => label === marker).length,
        maximum: Math.max(...crownCells.map(candidate => canopy[candidate]))
      }
    ];
  });
  return {canopy, smoothed, markers, crowns, points, trees, converged};
}

export function crownIntersectionOverUnion(
  first: readonly number[],
  firstLabel: number,
  second: readonly number[],
  secondLabel: number
): number {
  let insideBoth = 0;
  let insideEither = 0;
  first.forEach((label, cell) => {
    const inFirst = label === firstLabel;
    const inSecond = second[cell] === secondLabel;
    insideBoth += Number(inFirst && inSecond);
    insideEither += Number(inFirst || inSecond);
  });
  return insideBoth / insideEither;
}
