// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  STREET_PARCEL_MAXIMUM_COORDINATE,
  STREET_PARCEL_MINIMUM_NONZERO_COORDINATE
} from './street-parcel-parameters';

export const STREET_PARCEL_NONE_WGSL = 'const NONE: u32 = 0xffffffffu;';

export const STREET_PARCEL_COORDINATE_WGSL = /* wgsl */ `
fn supportedCoordinate(value: f32) -> bool {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  let minimum = bitcast<u32>(${getWGSLFloatLiteral(STREET_PARCEL_MINIMUM_NONZERO_COORDINATE)}f);
  let maximum = bitcast<u32>(${getWGSLFloatLiteral(STREET_PARCEL_MAXIMUM_COORDINATE)}f);
  return magnitude == 0u || (magnitude >= minimum && magnitude <= maximum);
}
fn supportedPoint(point: vec2f) -> bool {
  return supportedCoordinate(point.x) && supportedCoordinate(point.y);
}
`;

export const STREET_PARCEL_NODE_POSITION_WGSL = /* wgsl */ `
fn nodePosition(row: u32) -> vec2f {
  let address = nodePositionsOffset + 2u * row;
  return vec2f(nodePositions[address], nodePositions[address + 1u]);
}
`;

export const STREET_PARCEL_SEGMENTS_WGSL = /* wgsl */ `
fn writeHalfEdge(row: u32, first: vec2f, last: vec2f) {
  let address = endpointsOffset + 4u * row;
  endpoints[address] = first.x;
  endpoints[address + 1u] = first.y;
  endpoints[address + 2u] = last.x;
  endpoints[address + 3u] = last.y;
}
fn piecePosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`;

export const STREET_PARCEL_BUILD_SEGMENTS_WGSL = /* wgsl */ `
  let forward = 2u * index;
  let reverse = forward + 1u;
  writeHalfEdge(forward, vec2f(0.0), vec2f(0.0));
  writeHalfEdge(reverse, vec2f(0.0), vec2f(0.0));
  edgeRows[edgeRowsOffset + index] = NONE;
  if (forward >= halfEdgeCount[halfEdgeCountOffset]) { return; }
  let edge = upperBoundPieceOffsets(0u, source[sourceOffset], index) - 1u;
  let first = pieceOffsets[pieceOffsetsOffset + edge];
  let terminal = pieceOffsets[pieceOffsetsOffset + edge + 1u];
  if (index + 1u == terminal) { return; }
  var start = piecePosition(index);
  var end = piecePosition(index + 1u);
  if (index == first) { start = nodePosition(edgeNodes[edgeNodesOffset + 2u * edge]); }
  if (index + 2u == terminal) { end = nodePosition(edgeNodes[edgeNodesOffset + 2u * edge + 1u]); }
  if (all(start == end)) { return; }
  writeHalfEdge(forward, start, end);
  writeHalfEdge(reverse, end, start);
  edgeRows[edgeRowsOffset + index] = edge;
`;

export const STREET_PARCEL_READ_HALF_EDGE_WGSL = /* wgsl */ `
fn firstPoint(row: u32) -> vec2f {
  let address = endpointsOffset + 4u * row;
  return vec2f(endpoints[address], endpoints[address + 1u]);
}
fn lastPoint(row: u32) -> vec2f {
  let address = endpointsOffset + 4u * row + 2u;
  return vec2f(endpoints[address], endpoints[address + 1u]);
}
`;

export const STREET_PARCEL_FIT_PREFIX_WGSL = /* wgsl */ `
fn ringEndForParcelCount(parcelCount: u32, requiredCount: u32, requiredRingCount: u32) -> u32 {
  if (parcelCount == requiredCount) { return requiredRingCount; }
  return polygonStarts[polygonStartsOffset + parcelCount];
}
fn vertexEndForRingCount(ringCount: u32) -> u32 {
  if (ringCount == 0u) { return 0u; }
  return vertexScan[vertexScanOffset + ringCount - 1u];
}
`;
