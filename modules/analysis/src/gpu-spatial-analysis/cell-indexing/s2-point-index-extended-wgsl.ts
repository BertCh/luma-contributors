// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {S2_POINT_INDEX_BOUNDARY_TOLERANCE} from './cell-precision';

/** Concatenate after S2_INDEX_WGSL and assemble with the published fp64 shader module. @internal */
export const S2_POINT_INDEX_EXTENDED_WGSL = /* wgsl */ `
const S2_POINT_INDEX_BOUNDARY_TOLERANCE: f32 = ${getWGSLFloatLiteral(S2_POINT_INDEX_BOUNDARY_TOLERANCE)};
const S2_POINT_INDEX_UNRESOLVED: u32 = 0xffffffffu;

fn cellIndexS2ExtendedSinCos(angle: f32) -> Fp64SinCos {
  // Reduce in degrees before converting to radians. At large magnitudes the shared reducer
  // uses the input bits so the low degrees survive. The nearest quarter-turn is integral and
  // its product with 90 is exactly representable, including just above 2^24 (it is even).
  let degrees = cellIndexS2ReduceDegrees(angle);
  let quadrant = round(degrees / 90.0);
  let remainder = degrees - quadrant * 90.0;
  let trigonometry = fp64_sincos(radians_fp64(vec2f(remainder, 0.0)));
  switch (u32(i32(quadrant)) & 3u) {
    case 1u: { return Fp64SinCos(trigonometry.cosine, -trigonometry.sine); }
    case 2u: { return Fp64SinCos(-trigonometry.sine, -trigonometry.cosine); }
    case 3u: { return Fp64SinCos(-trigonometry.cosine, trigonometry.sine); }
    default: { return trigonometry; }
  }
}

fn cellIndexS2ExtendedAbs(value: vec2f) -> vec2f {
  return select(value, -value, sign_fp64(value) < 0);
}

fn cellIndexS2ExtendedCoordinate(ratio: vec2f, level: u32) -> u32 {
  if (!is_finite_fp64(ratio)) { return S2_POINT_INDEX_UNRESOLVED; }
  // Rationalize s - 1/2 as 3u / (2 * (sqrt(1 + 3|u|) + 1)). Keep it centered until
  // the edge test and floor are finished so displacement near the central edge survives.
  let one = vec2f(1.0, 0.0);
  let tripleRatio = mul_fp64(vec2f(3.0, 0.0), ratio);
  let root = sqrt_fp64(sum_fp64(one, cellIndexS2ExtendedAbs(tripleRatio)));
  let centered = div_fp64(fp64_scale_fp64(tripleRatio, -1), sum_fp64(root, one));
  let scaled = fp64_scale_fp64(centered, i32(level));
  // The high limb can be integral and differ from the nearest true integer by several cells.
  // Round only the small residual, then compare against that integer in double-single. Either
  // nearest integer works at a half-cell tie: subtract one exactly when the residual is negative.
  let coarse = i32(scaled.x);
  let correction = round((scaled.x - f32(coarse)) + scaled.y);
  let nearest = sum_fp64(vec2f(f32(coarse), 0.0), vec2f(correction, 0.0));
  let difference = sub_fp64(scaled, nearest);
  let tolerance = S2_POINT_INDEX_BOUNDARY_TOLERANCE * f32(1u << level);
  // The high limb of the subtraction rounds the edge residual to f32, as in the CPU guard.
  if (abs(difference.x) <= tolerance) {
    return S2_POINT_INDEX_UNRESOLVED;
  }
  let coordinate = i32(1u << (level - 1u)) + coarse + i32(correction) - select(0, 1, difference.x < 0.0);
  return u32(clamp(coordinate, 0, i32((1u << level) - 1u)));
}

fn cellIndexS2ExtendedFromLngLat(longitude: f32, latitude: f32, level: u32) -> vec2u {
  let longitudeTrig = cellIndexS2ExtendedSinCos(longitude);
  let latitudeTrig = cellIndexS2ExtendedSinCos(clamp(latitude, -90.0, 90.0));
  let cartesianX = mul_fp64(latitudeTrig.cosine, longitudeTrig.cosine);
  let cartesianY = mul_fp64(latitudeTrig.cosine, longitudeTrig.sine);
  let cartesianZ = latitudeTrig.sine;
  let point = array<vec2f, 3>(cartesianX, cartesianY, cartesianZ);
  let magnitudes = array<vec2f, 3>(cellIndexS2ExtendedAbs(cartesianX),
    cellIndexS2ExtendedAbs(cartesianY), cellIndexS2ExtendedAbs(cartesianZ));
  var axis = select(1u, 0u, compare_fp64(magnitudes[0], magnitudes[1]) > 0);
  if (compare_fp64(magnitudes[axis], magnitudes[2]) <= 0) { axis = 2u; }
  let firstGap = sub_fp64(magnitudes[axis], magnitudes[(axis + 1u) % 3u]);
  let secondGap = sub_fp64(magnitudes[axis], magnitudes[(axis + 2u) % 3u]);
  if (firstGap.x <= S2_POINT_INDEX_BOUNDARY_TOLERANCE ||
      secondGap.x <= S2_POINT_INDEX_BOUNDARY_TOLERANCE) {
    return vec2u(0u);
  }

  let dominant = point[axis];
  let face = axis + select(0u, 3u, sign_fp64(dominant) < 0);
  var horizontal = cartesianY;
  var vertical = cartesianZ;
  switch (face) {
    case 1u: { horizontal = -cartesianX; }
    case 2u: { horizontal = -cartesianX; vertical = -cartesianY; }
    case 3u: { horizontal = cartesianZ; vertical = cartesianY; }
    case 4u: { horizontal = cartesianZ; vertical = -cartesianX; }
    case 5u: { horizontal = -cartesianY; vertical = -cartesianX; }
    default: {}
  }
  let column = cellIndexS2ExtendedCoordinate(div_fp64(horizontal, dominant), level);
  let row = cellIndexS2ExtendedCoordinate(div_fp64(vertical, dominant), level);
  if (column == S2_POINT_INDEX_UNRESOLVED || row == S2_POINT_INDEX_UNRESOLVED) {
    return vec2u(0u);
  }
  let leafShift = 30u - level;
  return cellIndexS2Encode(face, column << leafShift, row << leafShift, level);
}
`;
