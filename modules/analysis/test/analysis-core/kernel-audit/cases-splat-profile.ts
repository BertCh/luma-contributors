// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatTileLayout,
  GPUSplatElevationProfile,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH,
  GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT,
  GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT} from '../../../src/splat-analysis/operations/splat-frame-nodes';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const IMAGE_AXIS = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
const TILE_SIZE = GPU_SPLAT_MAXIMUM_TILE_SIZE;
const STATION_COUNT = GPU_SPLAT_ELEVATION_PROFILE_MAXIMUM_STATION_COUNT;

function buildProfile(
  context: KernelAuditContext,
  overrides: {
    width?: number;
    height?: number;
    tileSize?: number;
    rowCount?: number;
    stationCount?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const {tileCount} = getSplatTileLayout(IMAGE_AXIS, IMAGE_AXIS, TILE_SIZE);
  const rowCount = GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT;
  const profile = context.construct(GPUSplatElevationProfile, {
    frame: {
      cameraKind: 'orthographic',
      width: overrides.width ?? IMAGE_AXIS,
      height: overrides.height ?? IMAGE_AXIS,
      tileSize: overrides.tileSize ?? TILE_SIZE,
      rowCount: overrides.rowCount ?? rowCount,
      records: view('float32', rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('uint32', tileCount + 1),
      sceneRows: view('uint32', maximumRows(4)),
      cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        precisionCullCount: view('uint32', 1),
        overflow: view('uint32', 1)
      }
    },
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount)
    },
    stations: view('float32x2', overrides.stationCount ?? STATION_COUNT),
    parameters: view('float32', GPU_SPLAT_ELEVATION_PROFILE_PARAMETER_LENGTH),
    stationCount: view('uint32', 1),
    stationStatus: {
      overflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      complete: view('uint32', 1)
    },
    gridBounds: view('float32', GPU_SPLAT_ELEVATION_PROFILE_GRID_BOUNDS_LENGTH),
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    output: {
      elevations: view('float32', STATION_COUNT),
      opacity: view('float32', STATION_COUNT),
      dispersion: view('float32', STATION_COUNT),
      rowStatus: view('uint32', STATION_COUNT),
      status: {
        validCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        stationOverflow: view('uint32', 1)
      }
    }
  });
  graph.add(profile);
}

/** Ray-maximum profiles at the maximum accepted shape, with one refusal per shape cap. */
export const SPLAT_PROFILE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'ray-maximum profile at station and frame caps',
    build: context => buildProfile(context)
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'width one above 8192',
    build: context => buildProfile(context, {width: IMAGE_AXIS + 1})
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'height one above 8192',
    build: context => buildProfile(context, {height: IMAGE_AXIS + 1})
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'tile edge one above 64',
    build: context => buildProfile(context, {tileSize: TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'walk cap one above 65536',
    build: context => buildProfile(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'row count one above 4194304',
    build: context => buildProfile(context, {rowCount: GPU_SPLAT_FRAME_MAXIMUM_ROW_COUNT + 1})
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'station count one above 1048576',
    build: context => buildProfile(context, {stationCount: STATION_COUNT + 1})
  }
];
