// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import fixture from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/flood-journey/flood-journey-fixture.json';

const WIDTH = fixture.elevation[0].length;
const HEIGHT = fixture.elevation.length;

export function referenceRainfall() {
  // The two channel columns have a common level bed and identical forcing. The high west
  // bank and levee never overtop; the perimeter is closed. With zero net face flow, each
  // rained-on cell stores exactly rainfall rate times elapsed time. Elsewhere depth stays zero.
  const maximumDepth = fixture.elevation.flatMap((row, rowIndex) =>
    row.map((_, column) =>
      rowIndex >= fixture.rainStartRow && fixture.rainColumns.includes(column)
        ? fixture.rainfallRate * fixture.rainStepCount * fixture.timeStepSeconds
        : 0
    )
  );
  const infiltrationDepth = fixture.drawdownInfiltrationRate * fixture.timeStepSeconds;
  const depth = maximumDepth.map(value => Math.max(0, value - infiltrationDepth));
  const firstWetSample = Math.floor(
    fixture.wetDepthThreshold / (fixture.rainfallRate * fixture.timeStepSeconds)
  );
  const wetExtent = maximumDepth.map(value => Number(value > fixture.wetDepthThreshold));
  const rainedOnCount = (HEIGHT - fixture.rainStartRow) * fixture.rainColumns.length;
  const rainPerStep =
    rainedOnCount * fixture.cellSize ** 2 * fixture.rainfallRate * fixture.timeStepSeconds;
  return {
    depth,
    maximumDepth,
    wetExtent,
    validity: depth.map(() => 1),
    firstArrivalStep: wetExtent.map(wet => (wet ? firstWetSample : 0xffffffff)),
    durationSteps: wetExtent.map((wet, cell) =>
      wet
        ? fixture.rainStepCount - firstWetSample + Number(depth[cell] > fixture.wetDepthThreshold)
        : 0
    ),
    rainPerStep,
    drawdownLoss: rainedOnCount * fixture.cellSize ** 2 * infiltrationDepth
  };
}

export function referenceHand() {
  // The west-side drainage is the channel bed at z=0. Every east-side cell drains
  // to the ditch outlet at z=-2. The levee drains west and is a known dry barrier.
  const depth = fixture.elevation.flatMap(row =>
    row.map((elevation, column) => {
      if (column === fixture.leveeColumn) return 0;
      const drainageElevation = column < fixture.leveeColumn ? 0 : -2;
      return Math.max(0, fixture.staticStageMeters - (elevation - drainageElevation));
    })
  );
  return {
    depth,
    wetExtent: depth.map(value => Number(value > 0)),
    validity: depth.map(value => Number(Number.isFinite(value)))
  };
}

function getCellBounds(cell: number) {
  const column = cell % WIDTH;
  const row = Math.floor(cell / WIDTH);
  const west = column * fixture.cellSize;
  const north = (HEIGHT - row) * fixture.cellSize;
  return [west, north - fixture.cellSize, west + fixture.cellSize, north];
}

/** Independent join against closed raster rectangles. No polygon tracing or GPU predicate code. */
export function referenceBuildingExposure(wetExtent: readonly number[]) {
  const cells = wetExtent.flatMap((wet, cell) => (wet ? [getCellBounds(cell)] : []));
  return fixture.buildings.flatMap(({bounds: [west, south, east, north]}, row) =>
    cells.some(
      ([cellWest, cellSouth, cellEast, cellNorth]) =>
        west <= cellEast && east >= cellWest && south <= cellNorth && north >= cellSouth
    )
      ? [row]
      : []
  );
}

function intersectsCell(
  start: readonly number[],
  end: readonly number[],
  bounds: readonly number[]
) {
  let entering = 0;
  let exiting = 1;
  for (let axis = 0; axis < 2; axis++) {
    const delta = end[axis] - start[axis];
    const lower = bounds[axis];
    const upper = bounds[axis + 2];
    if (delta === 0) {
      if (start[axis] < lower || start[axis] > upper) return false;
    } else {
      const first = (lower - start[axis]) / delta;
      const second = (upper - start[axis]) / delta;
      entering = Math.max(entering, Math.min(first, second));
      exiting = Math.min(exiting, Math.max(first, second));
    }
  }
  return entering <= exiting;
}

export function referenceRoadCells(roadRow: number) {
  const {from, to} = fixture.roads[roadRow];
  const start = fixture.nodes[from];
  const end = fixture.nodes[to];
  if (
    [start, end].some(
      ([x, y]) => x < 0 || x > WIDTH * fixture.cellSize || y < 0 || y > HEIGHT * fixture.cellSize
    )
  )
    throw new Error(`Road ${roadRow} extends outside the assessed raster`);
  return Array.from({length: WIDTH * HEIGHT}, (_, cell) => cell).filter(cell =>
    intersectsCell(start, end, getCellBounds(cell))
  );
}

export function referenceRoadClosures(wetExtent: readonly number[], validity: readonly number[]) {
  return fixture.roads.flatMap((_, roadRow) => {
    const cells = referenceRoadCells(roadRow);
    if (cells.some(cell => validity[cell] !== 1)) {
      throw new Error(`Road ${roadRow} crosses an unassessed cell`);
    }
    return cells.some(cell => wetExtent[cell] === 1) ? [roadRow] : [];
  });
}

/** Floyd–Warshall for the tiny directed fixture. Independent of the GPU's lane-expanded routing. */
export function referenceRoadCosts(closedEdges: readonly number[]) {
  const distances = fixture.nodes.map((_, from) =>
    fixture.nodes.map((_, to) => (from === to ? 0 : Infinity))
  );
  for (const [row, {from, to, minutes}] of fixture.roads.entries()) {
    if (!closedEdges.includes(row)) distances[from][to] = Math.min(distances[from][to], minutes);
  }
  for (const intermediate of fixture.nodes.keys()) {
    for (const from of fixture.nodes.keys()) {
      for (const to of fixture.nodes.keys()) {
        distances[from][to] = Math.min(
          distances[from][to],
          distances[from][intermediate] + distances[intermediate][to]
        );
      }
    }
  }
  return fixture.destinations.map(({node}) => distances[fixture.origin][node]);
}

export function referenceAccessibility(closedEdges: readonly number[]) {
  const baseline = referenceRoadCosts([]);
  const costs = referenceRoadCosts(closedEdges);
  let reachableDemand = 0;
  let reachableDemandDelta = 0;
  let finiteCostDelta = 0;
  let newlyDisconnectedPairs = 0;
  for (const [row, {demand}] of fixture.destinations.entries()) {
    const before = Number.isFinite(baseline[row]);
    const after = Number.isFinite(costs[row]);
    if (after) reachableDemand += demand;
    reachableDemandDelta += (Number(after) - Number(before)) * demand;
    if (before && after) finiteCostDelta += costs[row] - baseline[row];
    if (before && !after) newlyDisconnectedPairs++;
  }
  return {costs, reachableDemand, reachableDemandDelta, finiteCostDelta, newlyDisconnectedPairs};
}
