// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUCartogramQualityGeometry} from './gpu-cartogram-quality-report';

// Area, local origin, centroid displacement, and two centroid-relative box corners.
export const CARTOGRAM_MOMENT_WORDS = 9;

export const CARTOGRAM_QUALITY_NUMERICS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}
${GET_NAN_WGSL}
fn cross2(first: vec2f, second: vec2f) -> f32 {
  return first.x * second.y - first.y * second.x;
}
`;

export function getCartogramGeometryWGSL(
  geometry: GPUCartogramQualityGeometry,
  includePositions = true
): string {
  return /* wgsl */ `
const REGION_COUNT: u32 = ${geometry.featureOffsets.length - 1}u;
const POLYGON_COUNT: u32 = ${geometry.polygonOffsets.length - 1}u;
const RING_COUNT: u32 = ${geometry.ringOffsets.length - 1}u;
const VERTEX_COUNT: u32 = ${geometry.positions.length}u;
fn featureOffset(row: u32) -> u32 { return featureOffsets[featureOffsetsOffset + row]; }
fn polygonOffset(row: u32) -> u32 { return polygonOffsets[polygonOffsetsOffset + row]; }
fn ringOffset(row: u32) -> u32 { return ringOffsets[ringOffsetsOffset + row]; }
${
  includePositions
    ? `fn vertexAt(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}`
    : ''
}
`;
}

// For each region the normalized footprint is sampled on the union of the two aligned boxes.
export const CARTOGRAM_SHAPE_WGSL = /* wgsl */ `
fn insidePolygons(firstPolygon: u32, endPolygon: u32, point: vec2f, origin: vec2f, center: vec2f, areaScale: f32) -> bool {
  for (var polygon = firstPolygon; polygon < endPolygon; polygon++) {
    var inside = false;
    let firstRing = polygonOffset(polygon);
    let endRing = polygonOffset(polygon + 1u);
    for (var ring = firstRing; ring < endRing; ring++) {
      let firstVertex = ringOffset(ring);
      let endVertex = ringOffset(ring + 1u);
      var previous = (vertexAt(endVertex - 1u) - origin - center) * areaScale;
      for (var vertex = firstVertex; vertex < endVertex; vertex++) {
        let current = (vertexAt(vertex) - origin - center) * areaScale;
        if ((previous.y > point.y) != (current.y > point.y)) {
          let atX = previous.x + (point.y - previous.y) / (current.y - previous.y) *
            (current.x - previous.x);
          if (point.x < atX) { inside = !inside; }
        }
        previous = current;
      }
    }
    if (inside) { return true; }
  }
  return false;
}
`;

/** Refine contacts owned by the incoming edge at each vertex. */
export const CARTOGRAM_CROSSING_CONTACT_WGSL = /* wgsl */ `
fn samePoint(first: vec2f, second: vec2f) -> bool { return all(first == second); }

fn rayHalf(center: vec2f, point: vec2f) -> bool {
  return point.y > center.y || (point.y == center.y && point.x > center.x);
}

// Angular comparison without subtracting or normalizing the ray vectors.
// -1/1 order directions, 0 means coincident rays, and 2 means unresolved.
fn compareRays(center: vec2f, first: vec2f, second: vec2f) -> i32 {
  let firstHalf = rayHalf(center, first);
  let secondHalf = rayHalf(center, second);
  if (firstHalf != secondHalf) { return select(1, -1, firstHalf); }
  let turn = orientSign(center, first, second);
  if (turn == 2) { return 2; }
  return -turn;
}

fn inOpenSector(rayOrder: i32, startOrder: i32, endOrder: i32) -> bool {
  if (rayOrder < 0) { return startOrder < 0 && endOrder < 0; }
  return startOrder < 0 || endOrder < 0;
}

fn classifyContact(left: u32, right: u32, point: vec2f) -> u32 {
  let firstStart = edgeStart(left);
  let secondStart = edgeStart(right);
  // A start endpoint is owned by the preceding nonzero edge. It shares this contact
  // and therefore visits the same or an adjacent grid cell of the other incoming edge.
  if (samePoint(firstStart, point) || samePoint(secondStart, point)) { return KIND_NONE; }
  var firstEnd = edgeEnd(left);
  var secondEnd = edgeEnd(right);
  if (samePoint(firstEnd, point)) {
    let next = edgeSuccessor(left);
    if (next == right || next == left) { return KIND_NONE; }
    if (next == SEGMENT_NONE) { return KIND_UNCERTAIN; }
    firstEnd = edgeEnd(next);
  }
  if (samePoint(secondEnd, point)) {
    let next = edgeSuccessor(right);
    if (next == left || next == right) { return KIND_NONE; }
    if (next == SEGMENT_NONE) { return KIND_UNCERTAIN; }
    secondEnd = edgeEnd(next);
  }
  let rayOrder = compareRays(point, firstStart, firstEnd);
  let startToSecondStart = compareRays(point, firstStart, secondStart);
  let secondStartToEnd = compareRays(point, secondStart, firstEnd);
  let startToSecondEnd = compareRays(point, firstStart, secondEnd);
  let secondEndToEnd = compareRays(point, secondEnd, firstEnd);
  let secondOrder = compareRays(point, secondStart, secondEnd);
  if (rayOrder == 2 || secondOrder == 2 || startToSecondStart == 2 || secondStartToEnd == 2 ||
      startToSecondEnd == 2 || secondEndToEnd == 2) { return KIND_UNCERTAIN; }
  // Folded-back rays and shared border rays do not alternate strictly.
  if (rayOrder == 0 || secondOrder == 0 || startToSecondStart == 0 || secondStartToEnd == 0 ||
      startToSecondEnd == 0 || secondEndToEnd == 0) { return KIND_NONE; }
  let firstInside = inOpenSector(rayOrder, startToSecondStart, secondStartToEnd);
  let secondInside = inOpenSector(rayOrder, startToSecondEnd, secondEndToEnd);
  return select(KIND_NONE, KIND_PROPER, firstInside != secondInside);
}
`;
