// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import fixture from './access-journey-fixture.json';

export const ACCESS_JOURNEY_ID = 'access-journey';
export const ACCESS_CELL_COUNT = fixture.width * fixture.height;
export const ACCESS_COVERAGE_SECONDS = Object.freeze(fixture.coverageSeconds);
export const ACCESS_FACILITY_BUDGET = fixture.facilityBudget;
export const ACCESS_MINIMUM_SUITABILITY = fixture.minimumSuitability;
export const ACCESS_MAXIMUM_APPROACH_SECONDS = fixture.maximumApproachSeconds;
export const ACCESS_PROFILE_SPACING_METERS = fixture.profileSpacingMeters;
export const ACCESS_SPATIAL_CONTEXT = {
  coordinateSpace: 'planar',
  metric: 'native',
  units: 'meters'
} as const;

export const ACCESS_GRID: GPURasterMetadata = {
  width: fixture.width,
  height: fixture.height,
  affine: [fixture.columnMeters, 0, 0, 0, -fixture.rowMeters, fixture.height * fixture.rowMeters],
  pixelInterpretation: 'area'
};

export type AccessJourneyOptions = {
  surface: 'suitability' | 'approach';
  serviceCutoff: keyof typeof ACCESS_COVERAGE_SECONDS;
};

type AccessPosition = [number, number];
type RasterCell = {column: number; row: number};

function getCellIndex({column, row}: RasterCell): number {
  return row * fixture.width + column;
}

export function getAccessCellCenter({column, row}: RasterCell): AccessPosition {
  const [columnStep, , originX, , rowStep, originY] = ACCESS_GRID.affine;
  return [originX + (column + 0.5) * columnStep, originY + (row + 0.5) * rowStep];
}

export function createAccessJourneyInputs() {
  const nodes = fixture.nodes.map(getAccessCellCenter);
  const edges = fixture.roads
    .flatMap(({from, to, bidirectional}) =>
      bidirectional
        ? [
            {from, to},
            {from: to, to: from}
          ]
        : [{from, to}]
    )
    .sort((first, second) => first.from - second.from || first.to - second.to);
  const offsets = new Uint32Array(nodes.length + 1);
  for (const {from} of edges) offsets[from + 1]++;
  for (let node = 1; node < offsets.length; node++) offsets[node] += offsets[node - 1];

  const elevation = Float32Array.from(
    {length: ACCESS_CELL_COUNT},
    (_, cell) =>
      fixture.minimumElevationMeters + (cell % fixture.width) * fixture.elevationRisePerColumnMeters
  );
  for (const adjustment of fixture.elevationAdjustments) {
    elevation[getCellIndex(adjustment)] += adjustment.meters;
  }

  return {
    elevation,
    landCover: Float32Array.from(fixture.landCoverRows.flat()),
    stagingCell: getCellIndex(fixture.stagingCell),
    stagingPosition: getAccessCellCenter(fixture.stagingCell),
    nodes,
    edges,
    oneWayProbe: {...fixture.oneWayProbe},
    roads: fixture.roads.map(road => ({
      ...road,
      path: [nodes[road.from], nodes[road.to]]
    })),
    sites: fixture.sites.map(site => ({
      ...site,
      cell: getCellIndex(fixture.nodes[site.node]),
      position: nodes[site.node]
    })),
    demand: fixture.demand.map(demand => ({...demand, position: nodes[demand.node]})),
    offsets,
    neighbors: Uint32Array.from(edges, ({to}) => to),
    edgePositions: Float32Array.from(edges.flatMap(({from, to}) => [...nodes[from], ...nodes[to]])),
    lineOffsets: Uint32Array.from({length: edges.length + 1}, (_, row) => 2 * row)
  };
}

export type AccessJourneyInputs = ReturnType<typeof createAccessJourneyInputs>;

/** Apply the two fixed site thresholds to one completed raster result. Rows retain site identity. */
export function screenAccessCandidates(
  scores: Float32Array,
  validity: Uint32Array,
  approachSeconds: Float32Array
) {
  for (const [name, values] of [
    ['scores', scores],
    ['validity', validity],
    ['approachSeconds', approachSeconds]
  ] as const) {
    validateRequirement(
      ACCESS_JOURNEY_ID,
      values.length === ACCESS_CELL_COUNT,
      `${name} must contain exactly ${ACCESS_CELL_COUNT} raster cells`
    );
  }

  return fixture.sites.map(({node, name}) => {
    const cell = getCellIndex(fixture.nodes[node]);
    const score = scores[cell];
    const seconds = approachSeconds[cell];
    const eligible =
      validity[cell] !== 0 &&
      Number.isFinite(score) &&
      score >= Math.fround(ACCESS_MINIMUM_SUITABILITY) &&
      Number.isFinite(seconds) &&
      seconds >= 0 &&
      seconds <= ACCESS_MAXIMUM_APPROACH_SECONDS;
    return {node, name, cell, score, approachSeconds: seconds, eligible};
  });
}
