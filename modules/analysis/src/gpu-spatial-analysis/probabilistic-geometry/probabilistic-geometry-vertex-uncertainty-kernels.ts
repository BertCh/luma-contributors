// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PROBABILISTIC_GEOMETRY_ROW_WGSL} from './probabilistic-geometry-kernels';

export const POLYGON_DRAW_STATE_WGSL = /* wgsl */ `
// Ordered so a max reduction over the operands gives the draw state.
const DRAW_FIXED: u32 = 0u;
const DRAW_RANDOM: u32 = 1u;
const DRAW_UNRESOLVED: u32 = 2u;
const DRAW_INVALID: u32 = 3u;
`;

export const POLYGON_DRAW_VALIDATION_WGSL = /* wgsl */ `
${PROBABILISTIC_GEOMETRY_ROW_WGSL}
${POLYGON_DRAW_STATE_WGSL}

fn polygonDrawState(mean: vec2f, deviation: vec2f) -> u32 {
  let moving = deviation > vec2f(0.0);
  // A fixed coordinate needs no spacing guard. For a moving coordinate, require at least
  // 64 conservative f32 spacings per marginal standard deviation, just as for point draws.
  let tooCoarse = abs(mean) * 1.1920928955078125e-7 > deviation / 64.0;
  if ((moving.x && tooCoarse.x) || (moving.y && tooCoarse.y)) { return DRAW_UNRESOLVED; }
  return select(DRAW_FIXED, DRAW_RANDOM, any(moving));
}
`;

export const POLYGON_BOUNDARY_CERTIFICATION_WGSL = /* wgsl */ `
fn drawCoordinatesEqual(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}

fn drawOrderIsCertain(upper: f32, lower: f32, errorBound: f32) -> bool {
  if (errorBound == 0.0) { return upper > lower || drawCoordinatesEqual(upper, lower); }
  return upper - lower > 2.0 * errorBound;
}

fn drawEdgeBrackets(coordinate: f32, first: f32, second: f32, firstError: f32, secondError: f32) -> bool {
  return (drawOrderIsCertain(coordinate, first, firstError) &&
      drawOrderIsCertain(second, coordinate, secondError)) ||
    (drawOrderIsCertain(coordinate, second, secondError) &&
      drawOrderIsCertain(first, coordinate, firstError));
}

fn drawEdgeCertifiesContact(query: vec2f, first: vec2f, second: vec2f,
    firstError: vec2f, secondError: vec2f) -> bool {
  let firstMatchesX = firstError.x == 0.0 && drawCoordinatesEqual(first.x, query.x);
  let firstMatchesY = firstError.y == 0.0 && drawCoordinatesEqual(first.y, query.y);
  let secondMatchesX = secondError.x == 0.0 && drawCoordinatesEqual(second.x, query.x);
  let secondMatchesY = secondError.y == 0.0 && drawCoordinatesEqual(second.y, query.y);
  if ((firstMatchesX && firstMatchesY) || (secondMatchesX && secondMatchesY)) { return true; }
  // Exact agreement on the stationary axis and a bracket on the other axis certify contact.
  if (firstMatchesX && secondMatchesX) {
    return drawEdgeBrackets(query.y, first.y, second.y, firstError.y, secondError.y);
  }
  if (firstMatchesY && secondMatchesY) {
    return drawEdgeBrackets(query.x, first.x, second.x, firstError.x, secondError.x);
  }
  return false;
}
`;
