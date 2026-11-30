// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatProfileStations,
  GPU_SPLAT_ELEVATION_PROFILE_STATUS
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import type {RunRule} from '../../../text';
import {addSplatDisplayKernel} from './display';
import {createSplatSceneData, getWorldOfMap, type SplatSceneData} from './scene';

export const PROFILE_STATION_COUNT = 241;
export const PROFILE_RECTANGLE = [0.06, 0.31, 0.95, 0.76] as const;
export const PROFILE_ELEVATION_RANGE = [-50, 500] as const;
export const PROFILE_PROBE_HEADER_LENGTH = 5;

const MAP_SCALE = 0.26;
const MAP_LEFT = 0.69;
const MAP_BOTTOM = 0.7;
const TRANSECT_HALF_WIDTH = 0.92;

type World = {width: number; height: number};

/** Masks chart gaps and copies each sample together with the inputs that produced it. */
export function addProfileDisplay(
  builder: RunBuilder,
  sources: {
    elevations: RunBuffer<'float32'>;
    rowStatus: RunBuffer<'uint32'>;
    stations: RunBuffer<'float32x2'>;
    settings: RunBuffer<'float32'>;
    validCount: RunBuffer<'uint32'>;
    candidateOverflow: RunBuffer<'uint32'>;
  }
) {
  const {elevations, rowStatus, stations, settings, validCount, candidateOverflow} = sources;
  const profile = builder.allocate('profile-chart', 'float32', elevations.length);
  const probe = builder.allocate(
    'profile-probe',
    'float32',
    PROFILE_PROBE_HEADER_LENGTH + 2 * elevations.length
  );
  addSplatDisplayKernel(builder, {
    id: 'profile-display',
    count: elevations.length,
    bindings: {
      elevations: {buffer: elevations, type: 'f32', access: 'read'},
      rowStatus: {buffer: rowStatus, type: 'u32', access: 'read'},
      stations: {buffer: stations, type: 'f32', access: 'read'},
      settings: {buffer: settings, type: 'f32', access: 'read'},
      validCount: {buffer: validCount, type: 'u32', access: 'read'},
      candidateOverflow: {buffer: candidateOverflow, type: 'u32', access: 'read'},
      profile: {buffer: profile, type: 'f32', access: 'read_write'},
      probe: {buffer: probe, type: 'f32', access: 'read_write'}
    },
    body: `if (index == 0u) {
  probe[probeOffset] = stations[stationsOffset + 1u];
  probe[probeOffset + 1u] = settings[settingsOffset];
  probe[probeOffset + 2u] = settings[settingsOffset + 2u];
  probe[probeOffset + 3u] = f32(candidateOverflow[candidateOverflowOffset]);
  probe[probeOffset + 4u] = f32(validCount[validCountOffset]);
}
let elevation = elevations[elevationsOffset + index];
let code = rowStatus[rowStatusOffset + index];
let sampleWord = probeOffset + ${PROFILE_PROBE_HEADER_LENGTH}u + 2u * index;
probe[sampleWord] = elevation;
probe[sampleWord + 1u] = f32(code);
// The chart treats magnitudes of 1e20 and above as invalid.
profile[profileOffset + index] =
  select(1.0e30, elevation, code == ${GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID}u);`
  });
  return {profile, probe};
}

/** Keeps the usual axis range and extends it to fit any valid outlying elevations. */
export function getProfileElevationRange(
  result: ArrayLike<number> | null
): readonly [number, number] {
  let lower: number = PROFILE_ELEVATION_RANGE[0];
  let upper: number = PROFILE_ELEVATION_RANGE[1];
  if (result) {
    for (let word = PROFILE_PROBE_HEADER_LENGTH; word < result.length; word += 2) {
      if (result[word + 1] === GPU_SPLAT_ELEVATION_PROFILE_STATUS.VALID) {
        lower = Math.min(lower, 50 * Math.floor((result[word] - 1) / 50));
        upper = Math.max(upper, 50 * Math.ceil(result[word] / 50));
      }
    }
  }
  return [lower, upper];
}

/** Fits the north-up scene into the chart's upper-right inset. */
export function getInsetPosition(
  data: SplatSceneData,
  world: World,
  east: number,
  north: number
): [number, number] {
  const [mapEast, mapNorth] = getWorldOfMap(data, east, north);
  const [mapWidth, mapHeight] = getWorldOfMap(data, data.extent.halfEast, data.extent.halfNorth);
  return [
    world.width * (MAP_LEFT + MAP_SCALE * (mapEast / mapWidth)),
    world.height * (MAP_BOTTOM + MAP_SCALE * (mapNorth / mapHeight))
  ];
}

export function createProfileInputs({aspect, world}: {aspect: number; world: World}) {
  const data = createSplatSceneData(aspect);
  const halfWidth = data.extent.halfEast * TRANSECT_HALF_WIDTH;
  const north = 0;
  const stations = getSplatProfileStations([-halfWidth, north, halfWidth, north], {
    stationCount: PROFILE_STATION_COUNT
  });

  // The inset is just input context, drawn from a subset of the unmodified scene centres.
  const stride = 11;
  const pointCount = Math.ceil(data.count / stride);
  const contextPositions = new Float32Array(pointCount * 2);
  const contextElevations = new Float32Array(pointCount);
  for (let point = 0; point < pointCount; point++) {
    const word = 3 * point * stride;
    contextPositions.set(
      getInsetPosition(data, world, data.positions[word], data.positions[word + 1]),
      2 * point
    );
    contextElevations[point] = data.positions[word + 2];
  }

  const left = MAP_LEFT * world.width;
  const right = (MAP_LEFT + MAP_SCALE) * world.width;
  const bottom = MAP_BOTTOM * world.height;
  const top = (MAP_BOTTOM + MAP_SCALE) * world.height;
  const contextBorder: RunRule[] = [
    {from: [left, bottom], to: [right, bottom]},
    {from: [right, bottom], to: [right, top]},
    {from: [right, top], to: [left, top]},
    {from: [left, top], to: [left, bottom]}
  ];
  return {
    data,
    halfWidth,
    north,
    stations,
    contextPositions,
    contextElevations,
    contextBorder
  };
}
