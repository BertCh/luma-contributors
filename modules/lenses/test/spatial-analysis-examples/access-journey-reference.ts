// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {AccessJourneyResult} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey.compute';
import fixture from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/access-journey/access-journey-fixture.json';

const UNREACHED = Infinity;
// The spur samples 140, 144, 148, 144, 140 m at 40 m intervals.
// Two legs climb at grade +0.10, and two descend at -0.10.
export const NORTH_SPUR_SECONDS = 48 * (Math.exp(0.525) + Math.exp(0.175));

function referenceCellElevation(column: number, row: number): number {
  const relief = fixture.elevationAdjustments.find(
    cell => cell.column === column && cell.row === row
  );
  return (
    fixture.minimumElevationMeters +
    column * fixture.elevationRisePerColumnMeters +
    (relief?.meters ?? 0)
  );
}

function interpolateElevation(column: number, row: number): number {
  const left = Math.floor(column);
  const right = Math.ceil(column);
  const north = Math.floor(row);
  const south = Math.ceil(row);
  const eastFraction = column - left;
  const southFraction = row - north;
  const northHeight =
    (1 - eastFraction) * referenceCellElevation(left, north) +
    eastFraction * referenceCellElevation(right, north);
  const southHeight =
    (1 - eastFraction) * referenceCellElevation(left, south) +
    eastFraction * referenceCellElevation(right, south);
  return (1 - southFraction) * northHeight + southFraction * southHeight;
}

/** WhiteboxTools-style D8 cost accumulation using a binary64 label-setting search. */
export function referenceAccessRaster() {
  const {width, height, rowMeters, columnMeters, stagingCell} = fixture;
  const elevationRange = (width - 1) * fixture.elevationRisePerColumnMeters;
  const scores = fixture.landCoverRows.flatMap((coverRow, row) =>
    coverRow.map((cover, column) => {
      const coverScore = [1, 1 / 2, 1 / 4, NaN][cover];
      const normalizedElevation =
        (referenceCellElevation(column, row) - fixture.minimumElevationMeters) / elevationRange;
      return (1 - normalizedElevation) / 4 + (3 * coverScore) / 4;
    })
  );
  const source = stagingCell.row * width + stagingCell.column;
  const remaining = new Set(scores.keys());
  const costs = Array<number>(width * height).fill(UNREACHED);
  costs[source] = 0;
  while (remaining.size > 0) {
    let nearest = -1;
    let nearestCost = UNREACHED;
    for (const cell of remaining) {
      if (costs[cell] < nearestCost) {
        nearest = cell;
        nearestCost = costs[cell];
      }
    }
    if (nearest === -1) break;
    remaining.delete(nearest);
    const nearestColumn = nearest % width;
    const nearestRow = Math.floor(nearest / width);
    for (const cell of remaining) {
      if (!Number.isFinite(scores[cell])) continue;
      const columnDifference = Math.abs((cell % width) - nearestColumn);
      const rowDifference = Math.abs(Math.floor(cell / width) - nearestRow);
      if (Math.max(columnDifference, rowDifference) !== 1) continue;
      const meters = Math.hypot(columnDifference * columnMeters, rowDifference * rowMeters);
      const meanSlowness = 2 - (scores[cell] + scores[nearest]) / 2;
      costs[cell] = Math.min(costs[cell], nearestCost + meters * meanSlowness);
    }
  }
  return {scores, costs};
}

export function referenceEligibleNodes(raster: ReturnType<typeof referenceAccessRaster>) {
  return fixture.sites
    .filter(({node}) => {
      const {column, row} = fixture.nodes[node];
      const cell = row * fixture.width + column;
      return (
        raster.scores[cell] >= fixture.minimumSuitability &&
        raster.costs[cell] <= fixture.maximumApproachSeconds
      );
    })
    .map(({node}) => node);
}

/** Bilinearly sample the fixture's cell-centre heights and sum leg times in binary64. */
export function referenceEdgeSeconds(from: number, to: number): number {
  const first = fixture.nodes[from];
  const second = fixture.nodes[to];
  const columnDifference = second.column - first.column;
  const rowDifference = second.row - first.row;
  const runMeters = Math.hypot(
    columnDifference * fixture.columnMeters,
    rowDifference * fixture.rowMeters
  );
  const pieceCount = Math.ceil(runMeters / fixture.profileSpacingMeters);
  const legMeters = runMeters / pieceCount;
  let previousHeight = referenceCellElevation(first.column, first.row);
  let seconds = 0;
  for (let piece = 1; piece <= pieceCount; piece++) {
    const fraction = piece / pieceCount;
    const height = interpolateElevation(
      first.column + columnDifference * fraction,
      first.row + rowDifference * fraction
    );
    const grade = (height - previousHeight) / legMeters;
    const kilometersPerHour = 6 * Math.exp(-3.5 * Math.abs(grade + 0.05));
    seconds += (3.6 * legMeters) / kilometersPerHour;
    previousHeight = height;
  }
  return seconds;
}

function encodeAccessOracleNumber(value: number): number | 'NaN' | '+Infinity' | '-Infinity' {
  if (Number.isNaN(value)) return 'NaN';
  if (value === Infinity) return '+Infinity';
  if (value === -Infinity) return '-Infinity';
  return value;
}

type CapturePlan = Pick<
  AccessJourneyResult['plans']['short'],
  'coverageSeconds' | 'selectedNodes' | 'demandTimes' | 'reachableDemand'
>;

type CaptureReadback = {
  eligibleNodes: AccessJourneyResult['eligibleNodes'];
  raster: Pick<AccessJourneyResult['raster'], 'approachSeconds'>;
  matrix: Pick<AccessJourneyResult['matrix'], 'costs' | 'oneWayProbeSeconds'>;
  terrain: Pick<AccessJourneyResult['terrain'], 'forwardCosts' | 'reverseCosts'>;
  plans: {short: CapturePlan; long: CapturePlan};
};

export function serializeAccessOracleReadback(result: CaptureReadback): string {
  return JSON.stringify({
    eligibleNodes: result.eligibleNodes,
    approachSeconds: Array.from(result.raster.approachSeconds, encodeAccessOracleNumber),
    matrix: Array.from(result.matrix.costs, encodeAccessOracleNumber),
    oneWayProbeSeconds: encodeAccessOracleNumber(result.matrix.oneWayProbeSeconds),
    forwardCosts: Array.from(result.terrain.forwardCosts, encodeAccessOracleNumber),
    reverseCosts: Array.from(result.terrain.reverseCosts, encodeAccessOracleNumber),
    plans: [result.plans.short, result.plans.long].map(plan => ({
      coverageSeconds: plan.coverageSeconds,
      selectedNodes: plan.selectedNodes,
      demandTimes: Array.from(plan.demandTimes, encodeAccessOracleNumber),
      reachableDemand: encodeAccessOracleNumber(plan.reachableDemand)
    }))
  });
}

/** All-pairs directed shortest paths by Floyd–Warshall, independently checkable with NetworkX. */
export function referenceRoadTimes(): number[][] {
  const {nodes, roads} = fixture;
  const distances = nodes.map((_, from) => nodes.map((_, to) => (from === to ? 0 : UNREACHED)));
  for (const {from, to, bidirectional} of roads) {
    distances[from][to] = referenceEdgeSeconds(from, to);
    if (bidirectional) distances[to][from] = referenceEdgeSeconds(to, from);
  }
  for (const via of nodes.keys()) {
    for (const from of nodes.keys()) {
      for (const to of nodes.keys()) {
        distances[from][to] = Math.min(
          distances[from][to],
          distances[from][via] + distances[via][to]
        );
      }
    }
  }
  return distances;
}

export function enumerateAccessPairs(
  eligibleNodes: readonly number[],
  distances: number[][],
  cutoff: number
) {
  const pairs = eligibleNodes.flatMap((first, index) =>
    eligibleNodes.slice(index + 1).map(second => {
      const times = fixture.demand.map(({node}) =>
        Math.min(distances[first][node], distances[second][node])
      );
      const covered = times.map(time => time <= cutoff);
      const weight = fixture.demand.reduce(
        (sum, demand, row) => sum + (covered[row] ? demand.weight : 0),
        0
      );
      return {nodes: [first, second], times, covered, weight};
    })
  );
  return pairs.sort(
    (first, second) =>
      second.weight - first.weight ||
      first.nodes[0] - second.nodes[0] ||
      first.nodes[1] - second.nodes[1]
  );
}
