// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/**
 * The A5 0.8 forward projection in local face coordinates. The equal-area mapping uses
 * Snyder's radial height and one spherical subtriangle area. See the pinned A5 projection:
 * https://github.com/felixpalmer/a5/tree/v0.8.0/modules/projections
 */
export const A5_POINT_TO_CELL_PROJECTION_WGSL = /* wgsl */ `
struct A5Cartesian {
  longitudeX: vec2f,
  longitudeY: vec2f,
  vertical: vec2f,
};

struct A5FacePoint {
  face: u32,
  quintant: u32,
  tangent: A5Cartesian,
  resolved: bool,
};

// Bound face selection using f32 normals and dot products. Their components are rounded
// from the same binary64 constants used by the split projection.
const A5_FACE_SCORE_MARGIN = 0.000002;
// Guard split-precision projection and spherical sector tests in unscaled coordinates.
// The projection uses well-conditioned square roots and a bounded small-angle area series.
const A5_PROJECTION_MARGIN = 0.00000000002;

fn a5UnitPoint(coordinates: vec2f) -> A5Cartesian {
  let geodetic = radians_fp64(vec2f(coordinates.y, 0.0));
  let latitudeSeries = fp64_sincos(mul_fp64(geodetic, vec2f(2.0, 0.0)));
  let twiceCosine = mul_fp64(latitudeSeries.cosine, vec2f(2.0, 0.0));
  var previous = vec2f(0.0);
  var current = vec2f(0.0);
  // Clenshaw's recurrence for the six sin(2n * latitude) terms.
  for (var coefficient = 5; coefficient >= 0; coefficient -= 1) {
    let next = sum_fp64(A5_AUTHALIC_COEFFICIENTS[coefficient],
      sub_fp64(mul_fp64(twiceCosine, current), previous));
    previous = current;
    current = next;
  }
  let latitude = fp64_sincos(sum_fp64(geodetic, mul_fp64(latitudeSeries.sine, current)));
  let shiftedLongitude = sum_fp64(vec2f(coordinates.x, 0.0), vec2f(93.0, 0.0));
  let longitude = fp64_sincos(radians_fp64(shiftedLongitude));
  return A5Cartesian(
    mul_fp64(latitude.cosine, longitude.cosine),
    mul_fp64(latitude.cosine, longitude.sine),
    latitude.sine
  );
}

fn a5FrameDot(sphere: A5Cartesian, offset: u32) -> vec2f {
  return sum_fp64(
    sum_fp64(mul_fp64(sphere.longitudeX, A5_FACE_FRAMES[offset]),
      mul_fp64(sphere.longitudeY, A5_FACE_FRAMES[offset + 1u])),
    mul_fp64(sphere.vertical, A5_FACE_FRAMES[offset + 2u]));
}

fn a5NearestFacePoint(sphere: A5Cartesian) -> A5FacePoint {
  let direction = vec3f(sphere.longitudeX.x, sphere.longitudeY.x, sphere.vertical.x);
  var face = 0u;
  var best = -2.0;
  var second = -2.0;
  for (var candidate = 0u; candidate < 12u; candidate += 1u) {
    let offset = 9u * candidate;
    let normal = vec3f(A5_FACE_FRAMES[offset].x, A5_FACE_FRAMES[offset + 1u].x,
      A5_FACE_FRAMES[offset + 2u].x);
    let score = dot(direction, normal);
    if (score > best) {
      second = best;
      best = score;
      face = candidate;
    } else {
      second = max(second, score);
    }
  }
  var result: A5FacePoint;
  result.face = face;
  result.resolved = best - second > A5_FACE_SCORE_MARGIN;
  if (!result.resolved || A5_RESOLUTION == 0u) { return result; }

  let longitudeX = a5FrameDot(sphere, 9u * face + 3u);
  let longitudeY = a5FrameDot(sphere, 9u * face + 6u);
  var quintantScore = -2.0;
  var secondQuintantScore = -2.0;
  for (var candidate = 0u; candidate < 5u; candidate += 1u) {
    let axis = vec2f(A5_QUINTANT_COSINES[candidate].x, A5_QUINTANT_SINES[candidate].x);
    let score = dot(vec2f(longitudeX.x, longitudeY.x), axis);
    if (score > quintantScore) {
      secondQuintantScore = quintantScore;
      quintantScore = score;
      result.quintant = candidate;
    } else {
      secondQuintantScore = max(secondQuintantScore, score);
    }
  }

  let cosine = A5_QUINTANT_COSINES[result.quintant];
  let sine = A5_QUINTANT_SINES[result.quintant];
  let rotatedX = sum_fp64(mul_fp64(longitudeX, cosine), mul_fp64(longitudeY, sine));
  let rotatedY = sub_fp64(mul_fp64(longitudeY, cosine), mul_fp64(longitudeX, sine));
  let vertical = a5FrameDot(sphere, 9u * face);
  // Candidate selection uses f32, then this narrower split-precision half-plane test
  // checks the actual chosen sector. The coarse gap rejects tied scores and the origin.
  let edge = sub_fp64(mul_fp64(rotatedX, A5_CORNER_HEIGHT),
    mul_fp64(select(rotatedY, -rotatedY, rotatedY.x < 0.0), A5_EDGE));
  result.resolved = quintantScore > A5_PROJECTION_MARGIN &&
    quintantScore > secondQuintantScore && edge.x > A5_PROJECTION_MARGIN;
  result.tangent = A5Cartesian(rotatedX, rotatedY, vertical);
  return result;
}

// A is the face normal and B is the edge midpoint, with B.y = 0. The
// half-solid-angle tangent for triangle ABQ is det(A,B,Q)/(1+A·B+B·Q+Q·A).
fn a5SignedAreaRatio(edgeY: vec2f, edgeLength: vec2f) -> vec2f {
  let numerator = mul_fp64(A5_MIDPOINT_X, edgeY);
  let denominator = sum_fp64(
    mul_fp64(A5_MIDPOINT_ONE_PLUS_Z, sum_fp64(edgeLength, vec2f(1.0, 0.0))),
    mul_fp64(A5_MIDPOINT_X, A5_EDGE));
  let areaTangent = div_fp64(numerator, denominator);
  let square = mul_fp64(areaTangent, areaTangent);
  var polynomial = A5_AREA_COEFFICIENTS[5];
  for (var coefficient = 4; coefficient >= 0; coefficient -= 1) {
    polynomial = sum_fp64(A5_AREA_COEFFICIENTS[coefficient], mul_fp64(square, polynomial));
  }
  return mul_fp64(mul_fp64(areaTangent, polynomial), A5_HALF_TRIANGLE_INV_HALF_AREA);
}

struct A5LatticePoint {
  first: vec2f,
  second: vec2f,
};

fn a5ProjectToLattice(tangent: A5Cartesian) -> A5LatticePoint {
  // The ray from the face center meets the face edge at gnomonic x = A5_EDGE.
  // Its y follows from the azimuth; the normalized spherical edge point is Q.
  let edgeY = mul_fp64(A5_EDGE, div_fp64(tangent.longitudeY, tangent.longitudeX));
  let edgeRadiusSquared = sum_fp64(mul_fp64(A5_EDGE, A5_EDGE), mul_fp64(edgeY, edgeY));
  let edgeLength = sqrt_fp64(sum_fp64(vec2f(1.0, 0.0), edgeRadiusSquared));
  let radialSquared = sum_fp64(mul_fp64(tangent.longitudeX, tangent.longitudeX),
    mul_fp64(tangent.longitudeY, tangent.longitudeY));
  // h = sin(colatitude(P)/2) / sin(colatitude(Q)/2). Compute with squared
  // transverse lengths to avoid 1 - cos(colatitude) cancellation near the center.
  let height = sqrt_fp64(div_fp64(
    mul_fp64(mul_fp64(radialSquared, edgeLength), sum_fp64(edgeLength, vec2f(1.0, 0.0))),
    mul_fp64(edgeRadiusSquared, sum_fp64(tangent.vertical, vec2f(1.0, 0.0)))));
  let transverse = mul_fp64(height, a5SignedAreaRatio(edgeY, edgeLength));
  // x / edge = h and y / cornerHeight = transverse. The inverse lattice basis
  // is their half-sum and half-difference, scaled by 2^curveLevels.
  let scale = vec2f(f32(1u << A5_CURVE_LEVELS) * 0.5, 0.0);
  return A5LatticePoint(
    mul_fp64(sum_fp64(height, transverse), scale),
    mul_fp64(sub_fp64(height, transverse), scale));
}
`;
