// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  prepareGPUTrajectoryObservations,
  prepareTrajectoryObservationsFromArrow
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import * as arrow from 'apache-arrow';
import fixture from './trace-flow-fixture.json';

export const TRACE_FLOW_JOURNEY_ID = 'trace-flow-journey';
export const TRACE_FLOW_MAXIMUM_SPEED = 4;
export const TRACE_FLOW_COEFFICIENTS = [-3, -1.75, 0] as const;
export const TRACE_FLOW_ORIGINS = [3, 1] as const;
export const TRACE_FLOW_DESTINATIONS = [4, 5] as const;
export const TRACE_FLOW_ZONE_NAMES = ['', 'South', '', 'West', 'East', 'North', ''] as const;

export type TraceFlowFixture = 'all-walks' | 'no-south-north-walk';

const ORIGIN = [0, 0] as const;
const EPOCH_SECONDS = 1_700_000_000;
// WGS84 length per radian due east and north at the equator, respectively.
const EAST_METRES_PER_RADIAN = 6_378_137;
const NORTH_METRES_PER_RADIAN = 6_335_439.327;

export type TraceFlowPosition = [number, number];

function toLongitudeLatitude(east: number, north: number): TraceFlowPosition {
  return [
    (east / EAST_METRES_PER_RADIAN) * (180 / Math.PI),
    (north / NORTH_METRES_PER_RADIAN) * (180 / Math.PI)
  ];
}

/** The example starts with an in-memory decoded Arrow table of original observations. */
export function prepareTraceFlowJourney(scenario: TraceFlowFixture = 'all-walks') {
  const sourceFixes = fixture.walks
    .filter(walk => scenario === 'all-walks' || walk.id !== 'g-south-north')
    .flatMap(walk =>
      walk.fixes.map(([seconds, east, north]) => ({
        walkId: walk.id,
        seconds,
        position: toLongitudeLatitude(east, north)
      }))
    )
    .reverse();
  const table = arrow.tableFromArrays({
    walk: sourceFixes.map(fix => fix.walkId),
    longitude: Float64Array.from(sourceFixes, fix => fix.position[0]),
    latitude: Float64Array.from(sourceFixes, fix => fix.position[1]),
    timestamp: Float64Array.from(sourceFixes, fix => EPOCH_SECONDS + fix.seconds)
  });
  const observations = prepareTrajectoryObservationsFromArrow({
    table,
    trackIdColumn: 'walk',
    longitudeColumn: 'longitude',
    latitudeColumn: 'latitude',
    timestampColumn: 'timestamp',
    timestampUnit: 'second',
    origin: ORIGIN
  });

  const nodeCoordinates = fixture.nodes.map(([east, north]) => toLongitudeLatitude(east, north));
  const {positions: nodePositions} = prepareGPUTrajectoryObservations({
    longitudeLatitude: nodeCoordinates.flat(),
    timestamps: fixture.nodes.map(() => 0n),
    epoch: 0n,
    unitsPerSecond: 1n,
    origin: ORIGIN
  });
  const edgeSourceRows = Uint32Array.from(fixture.edges.keys()).sort(
    (left, right) => fixture.edges[left].from - fixture.edges[right].from
  );
  const offsets = new Uint32Array(fixture.nodes.length + 1);
  for (const edge of fixture.edges) offsets[edge.from + 1]++;
  for (let node = 1; node < offsets.length; node++) offsets[node] += offsets[node - 1];
  return {
    sourceFixes,
    observations,
    nodeCoordinates,
    originalEdges: fixture.edges.map(edge => ({...edge})),
    edgeSourceRows,
    nodePositions,
    topology: {
      offsets,
      neighbors: Uint32Array.from(edgeSourceRows, row => fixture.edges[row].to),
      weights: Float32Array.from(edgeSourceRows, row => fixture.edges[row].cost)
    }
  };
}
