// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getRasterGroundScaleWGSL,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT,
  SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT
} from './skeleton-network-parameters';

export const SKELETON_NETWORK_OPERATION = 'GPURasterSkeletonNetwork';
export const SKELETON_NETWORK_COMPONENT_ROUNDS = 64;
export const SKELETON_NETWORK_SCAN_NODE_ALLOWANCE = 16;

export const SKELETON_ARC_WGSL = /* wgsl */ `
const MISSING: u32 = 0xffffffffu;
const TERMINAL: u32 = 0x80000000u;
const SIDE_COUNT: u32 = 8u;
const RECORD_WORDS: u32 = 3u;
const COLUMN_STEPS = array<i32, 8>(0, 1, 1, 1, 0, -1, -1, -1);
const ROW_STEPS = array<i32, 8>(-1, -1, 0, 1, 1, 1, 0, -1);

fn opposite(side: u32) -> u32 { return (side + 4u) % SIDE_COUNT; }
fn arc(cell: u32, side: u32) -> u32 { return cell * SIDE_COUNT + side; }
fn arcCell(directedArc: u32) -> u32 { return directedArc / SIDE_COUNT; }
fn isTerminal(pointer: u32) -> bool { return (pointer & TERMINAL) != 0u; }
fn terminalArc(pointer: u32) -> u32 { return pointer & ~TERMINAL; }
fn hasSide(neighbours: u32, side: u32) -> bool { return (neighbours & (1u << side)) != 0u; }
`;

export const SKELETON_NEIGHBOUR_WGSL = /* wgsl */ `
fn neighbour(cell: u32, side: u32) -> u32 {
  let column = i32(cell % WIDTH) + COLUMN_STEPS[side];
  let row = i32(cell / WIDTH) + ROW_STEPS[side];
  if (column < 0 || row < 0 || column >= i32(WIDTH) || row >= i32(HEIGHT)) {
    return MISSING;
  }
  return u32(row) * WIDTH + u32(column);
}
`;

export const SKELETON_WORLD_WGSL = /* wgsl */ `
fn cellCentre(cell: u32) -> vec2<f32> {
  let column = f32(cell % WIDTH) + PIXEL_SHIFT;
  let row = f32(cell / WIDTH) + PIXEL_SHIFT;
  let origin = vec2<f32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  return origin + column * columnAxis + row * rowAxis;
}
`;

export function getSkeletonStepLengthWGSL(mode: GPURasterCellSizeMode): string {
  return /* wgsl */ `
fn stepLength(cell: u32, side: u32) -> f32 {
  let columnStep = f32(COLUMN_STEPS[side]);
  let rowStep = f32(ROW_STEPS[side]);
  let columnAxis = vec2<f32>(parameters[parametersOffset + 2u], parameters[parametersOffset + 4u]);
  let rowAxis = vec2<f32>(parameters[parametersOffset + 3u], parameters[parametersOffset + 5u]);
  let delta = columnStep * columnAxis + rowStep * rowAxis;
  ${
    mode === 'uniform'
      ? 'let groundDelta = delta;'
      : `
  let middleRow = f32(cell / WIDTH) + PIXEL_SHIFT + 0.5 * rowStep;
  let edge = parameters[parametersOffset + ${SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT}u] + middleRow * rowAxis.y;
  ${getRasterGroundScaleWGSL(mode)}
  ${
    mode === 'geographic'
      ? `var longitudeScale = groundScale.x;
  // Form co-latitude in degrees before converting to radians to keep the polar zero exact.
  if (abs(edge) >= 89.0) {
    let coLatitude = max(0.0, 90.0 - abs(edge));
    longitudeScale = select(0.0, primeVertical * sin(radians(coLatitude)), coLatitude > 0.0);
  }
  let groundDelta = delta * vec2<f32>(longitudeScale, groundScale.y);`
      : 'let groundDelta = delta * groundScale;'
  }`
  }
  let magnitude = max(abs(groundDelta.x), abs(groundDelta.y));
  if (magnitude == 0.0) { return 0.0; }
  return magnitude * length(groundDelta / magnitude);
}
`;
}

export const SKELETON_PATH_WGSL = /* wgsl */ `
// A degree-two cell has two path summaries, ordered by its outgoing sides.
fn getPathSlot(cell: u32, side: u32, neighbours: u32) -> u32 {
  return cell * 2u + u32(side != firstTrailingBit(neighbours));
}
fn getStep(cell: u32, side: u32) -> vec3<u32> {
  let nextCell = neighbour(cell, side);
  let back = opposite(side);
  let distance = bitcast<u32>(stepLength(cell, side));
  if (nodeCells[nodeCellsOffset + nextCell] != MISSING) {
    return vec3<u32>(TERMINAL | arc(nextCell, back), 1u, distance);
  }
  let neighbours = adjacency[adjacencyOffset + nextCell];
  let onward = firstTrailingBit(neighbours & ~(1u << back));
  return vec3<u32>(getPathSlot(nextCell, onward, neighbours), 1u, distance);
}
`;

export const SKELETON_READ_PATH_WGSL = /* wgsl */ `
fn loadPath(slot: u32) -> vec3<u32> {
  let base = pathsOffset + slot * RECORD_WORDS;
  return vec3<u32>(paths[base], paths[base + 1u], paths[base + 2u]);
}
fn appendPath(first: vec3<u32>, second: vec3<u32>) -> vec3<u32> {
  return vec3<u32>(second.x, first.y + second.y, bitcast<u32>(
    bitcast<f32>(first.z) + bitcast<f32>(second.z)
  ));
}
`;

export const SKELETON_WRITE_PATH_WGSL = /* wgsl */ `
fn storePath(slot: u32, data: vec3<u32>) {
  let base = nextPathsOffset + slot * RECORD_WORDS;
  nextPaths[base] = data.x;
  nextPaths[base + 1u] = data.y;
  nextPaths[base + 2u] = data.z;
}
`;

export const SKELETON_REPRESENTATIVES_WGSL = /* wgsl */ `
fn edgeRepresentatives(startArc: u32, endArc: u32) -> vec2<u32> {
  return vec2<u32>(
    nodeCells[nodeCellsOffset + arcCell(startArc)],
    nodeCells[nodeCellsOffset + arcCell(endArc)]
  );
}
`;

export const SKELETON_SPUR_WGSL = /* wgsl */ `
fn isShortSpur(startArc: u32, endArc: u32, distance: f32) -> bool {
  if (!(distance < parameters[parametersOffset + ${SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT}u])) {
    return false;
  }
  let representatives = edgeRepresentatives(startArc, endArc);
  let startDegree = degrees[degreesOffset + representatives.x];
  let endDegree = degrees[degreesOffset + representatives.y];
  // A standalone segment is a component. A self-edge contributes two incidences.
  return (startDegree == 1u && endDegree > 1u) || (endDegree == 1u && startDegree > 1u);
}
`;
