// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatLookAtCamera,
  GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED,
  GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED,
  GPU_SPLAT_VIEWSHED_STATUS_VISIBLE
} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {addSplatDisplayKernel} from './display';
import {getSplatImageSize, getSplatMapGrid, type SplatRunFrame} from './graph';
import {createSplatSceneData, type SplatSceneData} from './scene';

const TARGET_HEIGHT = 2;
const OBSERVER_NEAR = 32;
const VERTICAL_FIELD_OF_VIEW = 64;
const DOWNWARD_PITCH = (25 * Math.PI) / 180;
export const VIEWSHED_FRAME_SIZE = {width: 192, height: 108} as const;
export const VIEWSHED_TILE_SIZE = 16;
export const VIEWSHED_PAIRS_PER_ROW = 4;
export const VIEWSHED_WALK_CAP = 2048;
export const VIEWSHED_REST_BEARING = 115;

// The lower corners give the widest plan-view angle of the pitched image.
const VERTICAL_HALF_TANGENT = Math.tan((VERTICAL_FIELD_OF_VIEW * Math.PI) / 360);
const HORIZONTAL_HALF_TANGENT =
  (VERTICAL_HALF_TANGENT * VIEWSHED_FRAME_SIZE.width) / VIEWSHED_FRAME_SIZE.height;
export const VIEWSHED_HALF_WEDGE =
  (Math.atan2(
    HORIZONTAL_HALF_TANGENT,
    Math.cos(DOWNWARD_PITCH) - VERTICAL_HALF_TANGENT * Math.sin(DOWNWARD_PITCH)
  ) *
    180) /
  Math.PI;

export const VIEWSHED_READOUT = {
  submission: 0,
  visible: 1,
  inFrame: 2,
  truncated: 3,
  frameOverflow: 4,
  candidateOverflow: 5,
  pairCount: 6,
  precisionCullCount: 7,
  largestTile: 8
} as const;

export function createViewshedInputs(aspect: number, world: {width: number; height: number}) {
  const data = createSplatSceneData(aspect);
  const grid = getSplatMapGrid(data, 54);
  const reliefSize = getSplatImageSize(grid.width / grid.height, 96);
  const relief = new Float32Array(reliefSize.width * reliefSize.height);
  const reliefCellSize = (grid.height * grid.cellSize) / reliefSize.height;
  const mapWidth = grid.width * grid.cellSize;
  for (let row = 0; row < reliefSize.height; row++) {
    const north = grid.northEdge - (row + 0.5) * reliefCellSize;
    for (let column = 0; column < reliefSize.width; column++) {
      const east = grid.westEdge + ((column + 0.5) * mapWidth) / reliefSize.width;
      relief[row * reliefSize.width + column] = data.getGroundElevation(east, north);
    }
  }
  const targetCount = grid.width * grid.height;
  const targets = new Float32Array(targetCount * 3);
  for (let row = 0; row < grid.height; row++) {
    for (let column = 0; column < grid.width; column++) {
      const index = row * grid.width + column;
      const east = grid.westEdge + (column + 0.5) * grid.cellSize;
      const north = grid.northEdge - (row + 0.5) * grid.cellSize;
      const elevation = data.getGroundElevation(east, north);
      targets.set([east, north, elevation + TARGET_HEIGHT], index * 3);
    }
  }

  // Use the drawn grid's extents, including the rounded number of map columns.
  const metresPerWorldX = mapWidth / world.width;
  const metresPerWorldY = (grid.height * grid.cellSize) / world.height;
  const station = [
    (data.station[0] - grid.westEdge) / metresPerWorldX,
    world.height - (grid.northEdge - data.station[1]) / metresPerWorldY
  ] as const;
  return {
    data,
    grid,
    relief,
    reliefSize,
    reliefCellSize,
    targets,
    station,
    metresPerWorldX,
    metresPerWorldY,
    bearing: VIEWSHED_REST_BEARING,
    targetCount
  };
}

/** World position along a compass ray, clipped to the edge of the displayed map. */
export function getViewshedAimPoint(
  inputs: ReturnType<typeof createViewshedInputs>,
  world: {width: number; height: number},
  bearing: number,
  fraction: number = 1
): [number, number] {
  const {station, metresPerWorldX, metresPerWorldY} = inputs;
  const angle = (bearing * Math.PI) / 180;
  const east = Math.sin(angle) / metresPerWorldX;
  const north = Math.cos(angle) / metresPerWorldY;
  const eastLimit = east === 0 ? Infinity : ((east > 0 ? world.width : 0) - station[0]) / east;
  const northLimit = north === 0 ? Infinity : ((north > 0 ? world.height : 0) - station[1]) / north;
  const distance = fraction * Math.min(eastLimit, northLimit);
  return [station[0] + east * distance, station[1] + north * distance];
}

/** Rotate the perspective camera about the fixed summit station. */
export function getViewshedCamera(data: SplatSceneData, bearing: number) {
  const eye = data.station;
  const heading = (bearing * Math.PI) / 180;
  const horizontal = Math.cos(DOWNWARD_PITCH);
  return getSplatLookAtCamera({
    ...VIEWSHED_FRAME_SIZE,
    eye,
    target: [
      eye[0] + horizontal * Math.sin(heading),
      eye[1] + horizontal * Math.cos(heading),
      eye[2] - Math.sin(DOWNWARD_PITCH)
    ],
    verticalFieldOfViewDegrees: VERTICAL_FIELD_OF_VIEW,
    near: OBSERVER_NEAR,
    far: 5 * Math.max(data.extent.halfEast, data.extent.halfNorth)
  });
}

/** Snapshot the submission tag and its operation outputs together for a single peek. */
export function addViewshedReadout(
  builder: RunBuilder,
  frame: SplatRunFrame,
  targetStatus: RunBuffer<'uint32'>,
  status: Record<'visibleCount' | 'candidateOverflow', RunBuffer<'uint32'>>,
  submission: RunBuffer<'uint32'>
): RunBuffer<'uint32'> {
  const words = VIEWSHED_READOUT;
  const tileCount = frame.tileOffsets.length - 1;
  const readout = builder.allocate('viewshed-readout', 'uint32', Object.keys(words).length);
  addSplatDisplayKernel(builder, {
    id: 'viewshed-readout-snapshot',
    count: 1,
    bindings: {
      submission: {buffer: submission, type: 'u32', access: 'read'},
      classifications: {buffer: targetStatus, type: 'u32', access: 'read'},
      visibleCount: {buffer: status.visibleCount, type: 'u32', access: 'read'},
      frameOverflow: {buffer: frame.status.overflow, type: 'u32', access: 'read'},
      candidateOverflow: {buffer: status.candidateOverflow, type: 'u32', access: 'read'},
      precisionCullCount: {buffer: frame.status.precisionCullCount, type: 'u32', access: 'read'},
      tileOffsets: {buffer: frame.tileOffsets, type: 'u32', access: 'read'},
      readout: {buffer: readout, type: 'u32', access: 'read_write'}
    },
    body: /* wgsl */ `
var inFrame = 0u;
var truncated = 0u;
for (var targetRow = 0u; targetRow < ${targetStatus.length}u; targetRow++) {
  let code = classifications[classificationsOffset + targetRow];
  let isTruncated = code == ${GPU_SPLAT_VIEWSHED_STATUS_TRUNCATED}u;
  let isInFrame = code == ${GPU_SPLAT_VIEWSHED_STATUS_VISIBLE}u ||
    code == ${GPU_SPLAT_VIEWSHED_STATUS_OCCLUDED}u || isTruncated;
  inFrame += u32(isInFrame);
  truncated += u32(isTruncated);
}
var largestTile = 0u;
var pairCount = tileOffsets[tileOffsetsOffset];
for (var tile = 0u; tile < ${tileCount}u; tile++) {
  let end = tileOffsets[tileOffsetsOffset + tile + 1u];
  largestTile = max(largestTile, end - pairCount);
  pairCount = end;
}
readout[readoutOffset + ${words.submission}u] = submission[submissionOffset];
readout[readoutOffset + ${words.visible}u] = visibleCount[visibleCountOffset];
readout[readoutOffset + ${words.inFrame}u] = inFrame;
readout[readoutOffset + ${words.truncated}u] = truncated;
readout[readoutOffset + ${words.frameOverflow}u] = frameOverflow[frameOverflowOffset];
readout[readoutOffset + ${words.candidateOverflow}u] = candidateOverflow[candidateOverflowOffset];
readout[readoutOffset + ${words.pairCount}u] = pairCount;
readout[readoutOffset + ${words.precisionCullCount}u] = precisionCullCount[precisionCullCountOffset];
readout[readoutOffset + ${words.largestTile}u] = largestTile;`
  });
  return readout;
}
