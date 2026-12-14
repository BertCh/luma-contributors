// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPUWindingNumber} from '../winding-number/gpu-winding-number';
import {
  GPU_WINDING_NUMBER_DEFAULT_THRESHOLD,
  GPU_WINDING_NUMBER_TILE_SIZE
} from '../winding-number/winding-number-parameters';
import {WINDING_PREDICATES_WGSL} from '../winding-number/winding-number-predicates';
import {SIGNED_DISTANCE_RASTER_WGSL} from '../../raster-analysis/signed-distance-field/signed-distance-field-affine-wgsl';
import type {GPUMeshSignedDistanceFieldProps} from './gpu-mesh-signed-distance-field';
import {
  GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE,
  MESH_FIELD_MINIMUM_NORMAL_FLOAT32
} from './mesh-signed-distance-field-parameters';

const OPERATION = 'GPUMeshSignedDistanceField';
const MESH_FIELD_PUBLICATION_STORAGE_BINDINGS = 8;
// GPUReduction dispatches 256 lanes with three shared 32-bit words per lane.
const MESH_FIELD_REDUCTION_WORKGROUP_SIZE = 256;
const MESH_FIELD_REDUCTION_WORKGROUP_BYTES =
  MESH_FIELD_REDUCTION_WORKGROUP_SIZE * 3 * Uint32Array.BYTES_PER_ELEMENT;

const DISTANCE_STATE_WGSL = /* wgsl */ `
const MAXIMUM_COORDINATE: f32 = ${GPU_MESH_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE}.0;
// Coordinate differences are at most 2^41 per axis, so this exceeds every legitimate distance.
const NO_DISTANCE: f32 = 8796093022208.0; // 2^43
const INVALID_DISTANCE: f32 = -1.0;
// Reserve numeric zero for an uncertified result, such as distance underflow.
const SURFACE_DISTANCE: f32 = -2.0;
`;

const COORDINATE_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

fn meshCoordinateIsValid(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z) &&
    all(abs(point) <= vec3f(MAXIMUM_COORDINATE));
}
`;

const MESH_POSITION_WGSL = /* wgsl */ `
fn meshFieldPosition(row: u32) -> vec3f {
  let address = positionsOffset + 3u * row;
  return vec3f(positions[address], positions[address + 1u], positions[address + 2u]);
}
`;

const TRIANGLE_DISTANCE_COMMON_WGSL = /* wgsl */ `
const MINIMUM_NORMAL: f32 = ${MESH_FIELD_MINIMUM_NORMAL_FLOAT32};
const MESH_PLANE_CANCELLATION_FILTER: f32 = 1.0e-5;

fn metricScale(value: vec3f) -> f32 {
  return max(abs(value.x), max(abs(value.y), abs(value.z)));
}

fn metricLength(value: vec3f) -> f32 {
  // Squaring metric values directly can underflow even for normal coordinate differences.
  let scale = max(metricScale(value), MINIMUM_NORMAL);
  return length(value / scale) * scale;
}

fn meshProject(point: vec3f, axis: u32) -> vec2f {
  if (axis == 0u) { return point.yz; }
  if (axis == 1u) { return point.zx; }
  return point.xy;
}

fn meshOrderedWord(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  if ((bits & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return select(bits ^ 0x80000000u, ~bits, (bits >> 31u) != 0u);
}

fn meshOrderedPoint(value: vec3f) -> vec3u {
  return vec3u(meshOrderedWord(value.x), meshOrderedWord(value.y), meshOrderedWord(value.z));
}

fn meshPointOnClosedSegment(point: vec3f, first: vec3f, second: vec3f) -> bool {
  let query = meshOrderedPoint(point);
  let start = meshOrderedPoint(first);
  let end = meshOrderedPoint(second);
  if (any(query < min(start, end)) || any(query > max(start, end))) { return false; }
  return windingOrientation2D(first.xy, second.xy, point.xy) == 0 &&
    windingOrientation2D(first.yz, second.yz, point.yz) == 0 &&
    windingOrientation2D(first.zx, second.zx, point.zx) == 0;
}

fn meshPointOnTriangleEdges(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> bool {
  return meshPointOnClosedSegment(point, first, second) ||
    meshPointOnClosedSegment(point, second, third) || meshPointOnClosedSegment(point, third, first);
}

fn meshContainsCoplanarPoint(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> bool {
  // The determinant proved coplanarity on the original coordinates. Any nondegenerate
  // coordinate projection preserves closed-triangle membership.
  for (var axis = 0u; axis < 3u; axis++) {
    let projectedFirst = meshProject(first, axis);
    let projectedSecond = meshProject(second, axis);
    let projectedThird = meshProject(third, axis);
    let orientation = windingOrientation2D(projectedFirst, projectedSecond, projectedThird);
    if (orientation == 0) { continue; }
    let query = meshProject(point, axis);
    return windingOrientation2D(projectedFirst, projectedSecond, query) * orientation >= 0 &&
      windingOrientation2D(projectedSecond, projectedThird, query) * orientation >= 0 &&
      windingOrientation2D(projectedThird, projectedFirst, query) * orientation >= 0;
  }
  return meshPointOnTriangleEdges(point, first, second, third);
}

fn meshExactProjectedArea(first: vec2f, second: vec2f, third: vec2f) -> vec2u {
  return windingExactDeterminant(vec3f(first, 1.0), vec3f(second, 1.0), vec3f(third, 1.0), vec3f(0.0));
}

fn meshAreaAtExponent(component: vec2u, exponent: i32) -> f32 {
  if (component.x == 0u || i32(component.y) - exponent < -126) { return 0.0; }
  return ldexp(bitcast<f32>(component.x), i32(component.y) - exponent);
}
`;

const COMPATIBILITY_SEGMENT_WGSL = /* wgsl */ `
fn metricSegmentDistance(
  fromFirst: vec3f, fromSecond: vec3f, direction: vec3f, scale: f32
) -> f32 {
  if (scale < MINIMUM_NORMAL) { return metricLength(fromFirst); }
  let projection = dot(fromFirst, direction);
  let directionSquared = dot(direction, direction);
  if (projection <= 0.0) { return metricLength(fromFirst); }
  if (projection >= scale * directionSquared) { return metricLength(fromSecond); }
  // Interior of the segment: area of the parallelogram divided by the base length.
  return metricLength(cross(fromFirst, direction)) / sqrt(directionSquared);
}
`;

const ROBUST_TRIANGLE_HELPERS_WGSL = /* wgsl */ `
// The smallest nonzero bit of a packed float32 coordinate is 2^-149.
const MESH_COORDINATE_BASE_EXPONENT: i32 = -149;

fn meshExactAreaVector(first: vec3f, second: vec3f, third: vec3f) -> array<vec2u, 3> {
  var areas: array<vec2u, 3>;
  for (var axis = 0u; axis < 3u; axis++) {
    areas[axis] = meshExactProjectedArea(meshProject(first, axis), meshProject(second, axis),
      meshProject(third, axis));
  }
  return areas;
}

fn meshCompareProductSums(
  positive: ptr<function, array<u32, 27>>, negative: ptr<function, array<u32, 27>>
) -> i32 {
  for (var slot = 27u; slot > 0u; slot--) {
    let plus = (*positive)[slot - 1u];
    let minus = (*negative)[slot - 1u];
    if (plus != minus) { return select(-1i, 1i, plus > minus); }
  }
  return 0i;
}

fn meshSegmentProjectionIsPositive(point: vec3f, start: vec3f, end: vec3f) -> bool {
  let pointBits = bitcast<vec3u>(point);
  let startBits = bitcast<vec3u>(start);
  let endBits = bitcast<vec3u>(end);
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var axis = 0u; axis < 3u; axis++) {
    // Expand (end-start)·(point-start) before rounding differences.
    var terms = array<vec2u, 4>(vec2u(endBits[axis], pointBits[axis]),
      vec2u(endBits[axis] ^ 0x80000000u, startBits[axis]),
      vec2u(startBits[axis] ^ 0x80000000u, pointBits[axis]), vec2u(startBits[axis], startBits[axis]));
    for (var term = 0u; term < 4u; term++) {
      let pair = terms[term];
      let firstFactor = windingSignificand(pair.x);
      let secondFactor = windingSignificand(pair.y);
      if (firstFactor == 0u || secondFactor == 0u) { continue; }
      let shift = u32(windingCoordinateExponent(pair.x) + windingCoordinateExponent(pair.y) -
        2 * MESH_COORDINATE_BASE_EXPONENT);
      let product = vec3u(multiply24(firstFactor, secondFactor), 0u);
      if (((pair.x ^ pair.y) >> 31u) == 0u) {
        windingAddProduct(&positive, product, shift);
      } else {
        windingAddProduct(&negative, product, shift);
      }
    }
  }
  return meshCompareProductSums(&positive, &negative) > 0i;
}

fn meshMetricSegmentDistance(
  point: vec3f, first: vec3f, second: vec3f, direction: vec3f, scale: f32
) -> f32 {
  let fromFirst = point - first;
  if (scale < MINIMUM_NORMAL) { return metricLength(fromFirst); }
  let projection = dot(fromFirst, direction);
  let directionSquared = dot(direction, direction);
  if (projection <= 0.0) { return metricLength(fromFirst); }
  let projectionLimit = scale * directionSquared;
  if (projection >= projectionLimit) { return metricLength(point - second); }
  let directionLength = sqrt(directionSquared);
  // Interior of the segment: area of the parallelogram divided by the base length.
  let residual = metricLength(cross(fromFirst, direction));
  let coordinateScale = max(metricScale(point), max(metricScale(first), metricScale(second)));
  let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
  if (residual > cancellationMargin) { return residual / directionLength; }

  let endpoints = array<vec3f, 2>(first, second);
  let endpointProjections = vec2f(projection, projectionLimit - projection);
  for (var endpoint = 0u; endpoint < 2u; endpoint++) {
    if (endpointProjections[endpoint] <= cancellationMargin &&
        !meshSegmentProjectionIsPositive(point, endpoints[endpoint], endpoints[1u - endpoint])) {
      return metricLength(point - endpoints[endpoint]);
    }
  }

  // Rounded offsets or the scaled direction can erase a positive residual. Recover the
  // cross product from the original coordinates and scale before forming its norm.
  let areas = meshExactAreaVector(first, second, point);
  let areaX = areas[0];
  let areaY = areas[1];
  let areaZ = areas[2];
  if ((areaX.x | areaY.x | areaZ.x) == 0u) {
    // Exact collinearity: the closed-segment test distinguishes a hit from an endpoint.
    if (meshPointOnClosedSegment(point, first, second)) { return SURFACE_DISTANCE; }
    return min(metricLength(fromFirst), metricLength(point - second));
  }
  let areaExponent = i32(max(areaX.y, max(areaY.y, areaZ.y)));
  let area = length(vec3f(meshAreaAtExponent(areaX, areaExponent),
    meshAreaAtExponent(areaY, areaExponent), meshAreaAtExponent(areaZ, areaExponent)));
  let scaleBits = bitcast<u32>(scale);
  let scaleSignificand = bitcast<f32>((scaleBits & 0x007fffffu) | 0x3f800000u);
  let exponent = WINDING_DETERMINANT_BASE_EXPONENT + areaExponent - windingUnbiasedExponent(scaleBits);
  if (exponent < -127) { return 0.0; }
  return ldexp(area / (scaleSignificand * directionLength), exponent);
}

fn meshAreaProducts(first: vec2f, second: vec2f, third: vec2f) -> array<vec2u, 6> {
  let start = bitcast<vec2u>(first);
  let next = bitcast<vec2u>(second);
  let last = bitcast<vec2u>(third);
  return array<vec2u, 6>(
    vec2u(start.x, next.y), vec2u(start.y ^ 0x80000000u, next.x),
    vec2u(next.x, last.y), vec2u(next.y ^ 0x80000000u, last.x),
    vec2u(last.x, start.y), vec2u(last.y ^ 0x80000000u, start.x));
}

// Four coordinate factors have a smallest possible bit of 2^-596. The sum of at most
// 108 products of coordinates within ±2^40 lies below 2^167 in either accumulator.
// Reuse winding's 27-word accumulator and its exact three-factor significand product.
fn meshProjectionProduct(factors: vec4u) -> vec3u {
  let product = windingTripleProduct(factors.x, factors.y, factors.z);
  // Multiply the three base-2^24 digits and combine carries before shifting the
  // 96-bit product into the accumulator. This needs only one accumulator walk.
  let low = multiply24(product.x & 0xffffffu, factors.w);
  let middle = multiply24((product.x >> 24u) | ((product.y & 0xffffu) << 8u), factors.w);
  let high = multiply24((product.y >> 16u) | (product.z << 16u), factors.w);
  let secondDigit = (middle.x & 0xffffffu) + ((low.x >> 24u) | (low.y << 8u));
  let thirdDigit = (high.x & 0xffffffu) + ((middle.x >> 24u) | (middle.y << 8u)) +
    (secondDigit >> 24u);
  let fourthDigit = ((high.x >> 24u) | (high.y << 8u)) + (thirdDigit >> 24u);
  return vec3u((low.x & 0xffffffu) | (secondDigit << 24u),
    ((secondDigit & 0xffffffu) >> 8u) | (thirdDigit << 16u),
    ((thirdDigit & 0xffffffu) >> 16u) | (fourthDigit << 8u));
}

fn meshProjectedSideIsInside(start: vec3f, end: vec3f, opposite: vec3f, point: vec3f) -> bool {
  // dot(cross(end-start, point-start), cross(end-start, opposite-start)) is unchanged
  // by projecting point onto the triangle's plane. A nonnegative sign admits this edge.
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var axis = 0u; axis < 3u; axis++) {
    let startPair = meshProject(start, axis);
    let endPair = meshProject(end, axis);
    var normalTerms = meshAreaProducts(startPair, endPair, meshProject(opposite, axis));
    var queryTerms = meshAreaProducts(startPair, endPair, meshProject(point, axis));
    for (var normalTerm = 0u; normalTerm < 6u; normalTerm++) {
      let normalPair = normalTerms[normalTerm];
      let normalFactors = vec2u(windingSignificand(normalPair.x), windingSignificand(normalPair.y));
      if (any(normalFactors == vec2u(0u))) { continue; }
      let normalExponent = windingCoordinateExponent(normalPair.x) + windingCoordinateExponent(normalPair.y);
      for (var queryTerm = 0u; queryTerm < 6u; queryTerm++) {
        let queryPair = queryTerms[queryTerm];
        let queryFactors = vec2u(windingSignificand(queryPair.x), windingSignificand(queryPair.y));
        if (any(queryFactors == vec2u(0u))) { continue; }
        let shift = u32(normalExponent + windingCoordinateExponent(queryPair.x) +
          windingCoordinateExponent(queryPair.y) - 4 * MESH_COORDINATE_BASE_EXPONENT);
        let signWord = normalPair.x ^ normalPair.y ^ queryPair.x ^ queryPair.y;
        let product = meshProjectionProduct(vec4u(normalFactors, queryFactors));
        if ((signWord >> 31u) == 0u) {
          windingAddProduct(&positive, product, shift);
        } else {
          windingAddProduct(&negative, product, shift);
        }
      }
    }
  }
  return meshCompareProductSums(&positive, &negative) >= 0i;
}
`;

const COMPATIBILITY_FACE_WGSL = /* wgsl */ `
    let side = min(dot(fromFirst, cross(normal, firstDirection)),
      min(dot(fromSecond, cross(normal, secondDirection)),
        dot(fromThird, cross(normal, thirdDirection))));
    let coordinateScale = max(max(metricScale(first), metricScale(second)),
      max(metricScale(third), metricScale(point)));
    let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
    let planeDistance = abs(dot(fromFirst, normal));
    if (side * normalScale >= -cancellationMargin) {
      if (planeDistance * normalScale <= cancellationMargin) {
        let determinant = windingExactDeterminant(first, second, third, point);
        if (determinant.x == 0u) {
          if (meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
        } else if (side >= 0.0) {
          return meshExactPlaneDistance(determinant, first, second, third);
        }
      } else if (side >= 0.0) {
        return planeDistance;
      }
    }`;

const ROBUST_FACE_WGSL = /* wgsl */ `
    let sides = vec3f(dot(fromFirst, cross(normal, firstDirection)),
      dot(fromSecond, cross(normal, secondDirection)),
      dot(fromThird, cross(normal, thirdDirection))) * normalScale;
    let coordinateScale = max(max(metricScale(first), metricScale(second)),
      max(metricScale(third), metricScale(point)));
    // The normal factor widens the filter when the scaled cross product is poorly conditioned.
    let cancellationMargin = MESH_PLANE_CANCELLATION_FILTER * coordinateScale;
    let planeDistance = abs(dot(fromFirst, normal));
    if (all(sides >= vec3f(-cancellationMargin))) {
      let exactPlane = planeDistance * normalScale <= cancellationMargin;
      var determinant = vec2u(0u);
      if (exactPlane) {
        determinant = windingExactDeterminant(first, second, third, point);
        if (determinant.x == 0u) {
          if (meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
        }
      }
      if (!exactPlane || determinant.x != 0u) {
        let vertices = array<vec3f, 3>(first, second, third);
        var inside = true;
        // Share the exact predicate across all edges to limit shader compiler inlining.
        for (var edge = 0u; edge < 3u; edge++) {
          if (sides[edge] > cancellationMargin) { continue; }
          if (!meshProjectedSideIsInside(vertices[edge], vertices[(edge + 1u) % 3u],
              vertices[(edge + 2u) % 3u], point)) {
            inside = false;
            break;
          }
        }
        if (inside) {
          if (exactPlane) { return meshExactPlaneDistance(determinant, first, second, third); }
          return planeDistance;
        }
      }
    }`;

function getTriangleDistanceSource(robustNumerics: boolean): string {
  const faceDistance = robustNumerics ? ROBUST_FACE_WGSL : COMPATIBILITY_FACE_WGSL;
  const edgeReduction = robustNumerics
    ? /* wgsl */ `  let vertices = array<vec3f, 3>(first, second, third);
  let directions = array<vec3f, 3>(firstDirection, secondDirection, thirdDirection);
  let scales = vec3f(firstScale, secondScale, thirdScale);
  var distances: vec3f;
  for (var edge = 0u; edge < 3u; edge++) {
    distances[edge] = meshMetricSegmentDistance(point, vertices[edge], vertices[(edge + 1u) % 3u],
      directions[edge], scales[edge]);
  }
  let edgeDistance = min(distances.x, min(distances.y, distances.z));`
    : /* wgsl */ `  let edgeDistance = min(
    metricSegmentDistance(fromFirst, fromSecond, firstDirection, firstScale),
    min(metricSegmentDistance(fromSecond, fromThird, secondDirection, secondScale),
      metricSegmentDistance(fromThird, fromFirst, thirdDirection, thirdScale))
  );`;
  const planeAreas = robustNumerics
    ? /* wgsl */ `  let areas = meshExactAreaVector(first, second, third);
  let areaX = areas[0];
  let areaY = areas[1];
  let areaZ = areas[2];`
    : /* wgsl */ `  let areaX = meshExactProjectedArea(first.yz, second.yz, third.yz);
  let areaY = meshExactProjectedArea(first.zx, second.zx, third.zx);
  let areaZ = meshExactProjectedArea(first.xy, second.xy, third.xy);`;
  return /* wgsl */ `
${TRIANGLE_DISTANCE_COMMON_WGSL}
${robustNumerics ? ROBUST_TRIANGLE_HELPERS_WGSL : COMPATIBILITY_SEGMENT_WGSL}

fn meshExactPlaneDistance(determinant: vec2u, first: vec3f, second: vec3f, third: vec3f) -> f32 {
  // Both the volume determinant and twice projected area use the same base exponent.
  // Scale the exact area components to their largest binade before taking the norm.
${planeAreas}
  let areaExponent = i32(max(areaX.y, max(areaY.y, areaZ.y)));
  let scaledArea = length(vec3f(meshAreaAtExponent(areaX, areaExponent),
    meshAreaAtExponent(areaY, areaExponent), meshAreaAtExponent(areaZ, areaExponent)));
  let distanceExponent = i32(determinant.y) - areaExponent;
  if (distanceExponent < -127) { return 0.0; }
  return ldexp(abs(bitcast<f32>(determinant.x)) / scaledArea, distanceExponent);
}

fn metricTriangleDistance(point: vec3f, first: vec3f, second: vec3f, third: vec3f) -> f32 {
  let firstEdge = second - first;
  let secondEdge = third - second;
  let thirdEdge = first - third;
  let firstScale = metricScale(firstEdge);
  let secondScale = metricScale(secondEdge);
  let thirdScale = metricScale(thirdEdge);
  let firstDirection = firstEdge / max(firstScale, MINIMUM_NORMAL);
  let secondDirection = secondEdge / max(secondScale, MINIMUM_NORMAL);
  let thirdDirection = thirdEdge / max(thirdScale, MINIMUM_NORMAL);

  // Use the two shorter edges. In a thin triangle the longest pair can be nearly parallel,
  // even when the short edge provides a well-conditioned normal. All cyclic products agree
  // in orientation, since the three directed edges sum to zero.
  var normal = cross(firstDirection, secondDirection);
  if (firstScale >= max(secondScale, thirdScale)) {
    normal = cross(secondDirection, thirdDirection);
  } else if (secondScale >= thirdScale) {
    normal = cross(thirdDirection, firstDirection);
  }
  let normalScale = metricScale(normal);
  // Dividing a segment by its largest component can round its direction and give an
  // exact segment hit a positive residual. Check original coordinates before using that
  // distance, including when collinear directions leave a small rounded cross product.
  if (normalScale <= MESH_PLANE_CANCELLATION_FILTER &&
      meshPointOnTriangleEdges(point, first, second, third)) { return SURFACE_DISTANCE; }
  let fromFirst = point - first;
  let fromSecond = point - second;
  let fromThird = point - third;
  if (normalScale >= MINIMUM_NORMAL) {
    normal = normalize(normal / normalScale);
    // The three inward vectors lie in the triangle plane, so testing the query against
    // them is equivalent to testing its orthogonal projection. A foot in the face
    // achieves the plane distance, otherwise a closest point lies on a closed edge.${faceDistance}
  }
${edgeReduction}
  if (edgeDistance == 0.0 && windingExactDeterminant(first, second, third, point).x == 0u &&
      meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
  return edgeDistance;
}

${MESH_POSITION_WGSL}
`;
}

const DISTANCE_TRAVERSAL_STATE_WGSL = /* wgsl */ `
const INVALID_MESH: u32 = 0u;
const DISTANCE_LIMIT_REACHED: u32 = 1u;
`;

const DISTANCE_BOUND_COORDINATES_WGSL = /* wgsl */ `
fn meshCanBoundPosition(point: vec3f) -> bool {
  let magnitude = bitcast<vec3u>(point) & vec3u(0x7fffffffu);
  let minimumNormal = vec3u(0x00800000u);
  return all(select(magnitude, minimumNormal, magnitude == vec3u(0u)) >= minimumNormal);
}
`;

const INDEXED_DISTANCE_WGSL = /* wgsl */ `
override INTERNAL_NODE_COUNT: u32;
override MAXIMUM_ITERATIONS: u32;
override CELL_COUNT: u32;

struct MeshDistanceNode {
  row: u32,
  lowerBound: f32,
}

fn meshDistanceNode(row: u32, point: vec3f) -> MeshDistanceNode {
  let minimumAddress = nodeMinimaOffset + 3u * row;
  let maximumAddress = nodeMaximaOffset + 3u * row;
  let minimum = vec3f(nodeMinima[minimumAddress], nodeMinima[minimumAddress + 1u],
    nodeMinima[minimumAddress + 2u]);
  let maximum = vec3f(nodeMaxima[maximumAddress], nodeMaxima[maximumAddress + 1u],
    nodeMaxima[maximumAddress + 2u]);
  if (any(minimum > maximum)) { return MeshDistanceNode(row, NO_DISTANCE); }
  if (!meshCanBoundPosition(point)) { return MeshDistanceNode(row, 0.0); }
  // The largest nonnegative axis gap is at most the Euclidean distance to the box.
  // Round each possible positive result down by one float32 word, and discard subnormals.
  let gaps = max(vec3f(0.0), max(minimum - point, point - maximum));
  let word = bitcast<u32>(max(gaps.x, max(gaps.y, gaps.z)));
  if (word <= 0x00800000u) { return MeshDistanceNode(row, 0.0); }
  return MeshDistanceNode(row, bitcast<f32>(word - 1u));
}

fn meshRoundDistanceUp(value: f32) -> f32 {
  // A result flushed to zero is still bounded by the smallest normal float32.
  return bitcast<f32>(max(0x00800000u, bitcast<u32>(abs(value)) + 1u));
}

fn meshVertexUpperBound(point: vec3f, vertex: vec3f) -> f32 {
  if (!meshCanBoundPosition(point) || !meshCanBoundPosition(vertex)) { return NO_DISTANCE; }
  // Any vertex is on the triangle. Bound its L1 distance, rounding each gap and sum up.
  let difference = point - vertex;
  let firstPair = meshRoundDistanceUp(meshRoundDistanceUp(difference.x) +
    meshRoundDistanceUp(difference.y));
  return meshRoundDistanceUp(firstPair + meshRoundDistanceUp(difference.z));
}
`;

type MeshFieldDistanceSearch = Readonly<{
  triangleCount: number;
  leafCapacity: number;
  maximumIterations: number;
}>;

function createIndexedDistanceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    cellCount: number;
    distanceSearch: MeshFieldDistanceSearch;
    positions: GraphDataView<'float32x3'>;
    triangles: GraphDataView<'uint32x3'>;
    queries: GraphDataView<'float32x3'>;
    minimum: GraphDataView<'float32'>;
    traversalState: GraphDataView<'uint32'>;
    triangleDistanceSource: string;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    cellCount,
    distanceSearch,
    positions,
    triangles,
    queries,
    minimum,
    traversalState,
    triangleDistanceSource
  } = options;
  const {triangleCount, leafCapacity, maximumIterations} = distanceSearch;
  const nodeCount = 2 * leafCapacity - 1;
  const minima = createTransientView(
    graph,
    `${id}-internal-triangle-minima`,
    'float32x3',
    triangleCount
  );
  const maxima = createTransientView(
    graph,
    `${id}-internal-triangle-maxima`,
    'float32x3',
    triangleCount
  );
  const hierarchy = new GPUBVH({
    id: `${id}-internal-distance-bvh`,
    strategy: 'level',
    minima,
    maxima,
    leafCapacity,
    nodeMinima: createTransientView(graph, `${id}-internal-node-minima`, 'float32x3', nodeCount),
    nodeMaxima: createTransientView(graph, `${id}-internal-node-maxima`, 'float32x3', nodeCount),
    nodeChildren: createTransientView(graph, `${id}-internal-node-children`, 'uint32x2', nodeCount),
    leafIds: createTransientView(graph, `${id}-internal-leaf-ids`, 'uint32', leafCapacity),
    count: createTransientView(graph, `${id}-internal-bvh-count`, 'uint32', 1),
    overflow: createTransientView(graph, `${id}-internal-bvh-overflow`, 'uint32', 1)
  });
  const atomicStateBinding = getWGSLKernelBinding('traversalState', traversalState, 'atomic');
  const geometryBindings = [
    getWGSLKernelBinding('positions', positions),
    getWGSLKernelBinding('triangles', triangles)
  ];
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-distance-bounds`,
      operation: OPERATION,
      variant: 'distance-bounds',
      invocationCount: triangleCount,
      bindings: [
        ...geometryBindings,
        atomicStateBinding,
        getWGSLKernelBinding('minima', minima, 'read_write'),
        getWGSLKernelBinding('maxima', maxima, 'read_write')
      ],
      constants: {POSITION_COUNT: positions.length},
      declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${DISTANCE_TRAVERSAL_STATE_WGSL}
${COORDINATE_WGSL}
${DISTANCE_BOUND_COORDINATES_WGSL}
${MESH_POSITION_WGSL}
override POSITION_COUNT: u32;
`,
      body: /* wgsl */ `
let address = trianglesOffset + 3u * index;
let rows = vec3u(triangles[address], triangles[address + 1u], triangles[address + 2u]);
var valid = false;
// A triangle with subnormal words is still evaluated by the existing predicates. Use the full
// coordinate domain for its bounds to avoid relying on subnormal behavior in the BVH refit.
var minimum = vec3f(-MAXIMUM_COORDINATE);
var maximum = vec3f(MAXIMUM_COORDINATE);
if (all(rows < vec3u(POSITION_COUNT))) {
  let first = meshFieldPosition(rows.x);
  let second = meshFieldPosition(rows.y);
  let third = meshFieldPosition(rows.z);
  valid = meshCoordinateIsValid(first) && meshCoordinateIsValid(second) && meshCoordinateIsValid(third);
  if (valid && meshCanBoundPosition(first) && meshCanBoundPosition(second) && meshCanBoundPosition(third)) {
    minimum = min(first, min(second, third));
    maximum = max(first, max(second, third));
  }
}
if (!valid) { atomicOr(&traversalState[traversalStateOffset + INVALID_MESH], 1u); }
let minimumAddress = minimaOffset + 3u * index;
let maximumAddress = maximaOffset + 3u * index;
minima[minimumAddress] = minimum.x;
minima[minimumAddress + 1u] = minimum.y;
minima[minimumAddress + 2u] = minimum.z;
maxima[maximumAddress] = maximum.x;
maxima[maximumAddress + 1u] = maximum.y;
maxima[maximumAddress + 2u] = maximum.z;
`
    }),
    ...hierarchy.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-distance-query`,
      operation: OPERATION,
      variant: 'distance-query',
      // contract-allow: single-invocation reference-tier distanceSearch.maximumIterations caps each query at 32767 BVH nodes.
      invocationCount: cellCount,
      bindings: [
        ...geometryBindings,
        atomicStateBinding,
        getWGSLKernelBinding('queries', queries),
        getWGSLKernelBinding('minimumDistance', minimum, 'read_write'),
        getWGSLKernelBinding('nodeMinima', hierarchy.nodeMinima),
        getWGSLKernelBinding('nodeMaxima', hierarchy.nodeMaxima),
        getWGSLKernelBinding('leafIds', hierarchy.leafIds)
      ],
      constants: {
        INTERNAL_NODE_COUNT: hierarchy.internalNodeCount,
        MAXIMUM_ITERATIONS: maximumIterations,
        CELL_COUNT: cellCount
      },
      declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${DISTANCE_TRAVERSAL_STATE_WGSL}
${COORDINATE_WGSL}
${WINDING_PREDICATES_WGSL}
${triangleDistanceSource}
${DISTANCE_BOUND_COORDINATES_WGSL}
${INDEXED_DISTANCE_WGSL}
`,
      body: /* wgsl */ `
let distanceAddress = minimumDistanceOffset + index;
let limitAddress = distanceAddress + CELL_COUNT;
minimumDistance[limitAddress] = 0.0;
if (minimumDistance[distanceAddress] == INVALID_DISTANCE) { return; }
if (atomicLoad(&traversalState[traversalStateOffset + INVALID_MESH]) != 0u) {
  minimumDistance[distanceAddress] = INVALID_DISTANCE;
  return;
}
let queryAddress = queriesOffset + 3u * index;
let point = vec3f(queries[queryAddress], queries[queryAddress + 1u], queries[queryAddress + 2u]);
var best = NO_DISTANCE;
var upperBound = NO_DISTANCE;
// Near-first DFS. At most one suspended sibling per depth plus the next node can be pending.
var stack: array<MeshDistanceNode, ${hierarchy.levelCount}>;
stack[0] = meshDistanceNode(0u, point);
var pending = 1u;
for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS && pending > 0u; iteration++) {
  pending -= 1u;
  let node = stack[pending];
  if (node.lowerBound == NO_DISTANCE || node.lowerBound > upperBound) { continue; }
  if (node.row < INTERNAL_NODE_COUNT) {
    let left = meshDistanceNode(2u * node.row + 1u, point);
    let right = meshDistanceNode(2u * node.row + 2u, point);
    if (left.lowerBound <= right.lowerBound) {
      stack[pending] = right;
      stack[pending + 1u] = left;
    } else {
      stack[pending] = left;
      stack[pending + 1u] = right;
    }
    pending += 2u;
    continue;
  }
  let triangle = leafIds[leafIdsOffset + node.row - INTERNAL_NODE_COUNT];
  if (triangle == 0xffffffffu) { continue; }
  let address = trianglesOffset + 3u * triangle;
  let first = meshFieldPosition(triangles[address]);
  let second = meshFieldPosition(triangles[address + 1u]);
  let third = meshFieldPosition(triangles[address + 2u]);
  let distanceValue = metricTriangleDistance(point, first, second, third);
  if (distanceValue != SURFACE_DISTANCE &&
      (!isFiniteValue(distanceValue) || distanceValue < 0.0 || distanceValue >= NO_DISTANCE)) {
    best = INVALID_DISTANCE;
    break;
  }
  best = min(best, distanceValue);
  if (best == SURFACE_DISTANCE) {
    upperBound = 0.0;
  } else {
    upperBound = min(upperBound, min(meshVertexUpperBound(point, first),
      min(meshVertexUpperBound(point, second), meshVertexUpperBound(point, third))));
  }
}
minimumDistance[distanceAddress] = best;
if (pending > 0u && best != INVALID_DISTANCE) {
  minimumDistance[limitAddress] = 1.0;
  atomicOr(&traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED], 1u);
}
`
    })
  ];
}

/** Declares the distance route, winding tile traversal and GPU-only publication. @internal */
export function createMeshSignedDistanceFieldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: Required<
    Pick<GPUMeshSignedDistanceFieldProps, 'id' | 'grid' | 'positions' | 'triangles' | 'output'>
  > & {
    spatialContext: GPUSpatialContext;
    cellCount: number;
    tileCount: number;
    distanceSearch?: MeshFieldDistanceSearch;
    robustNumerics: boolean;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    grid,
    positions,
    triangles,
    output,
    spatialContext,
    cellCount,
    tileCount,
    distanceSearch,
    robustNumerics
  } = options;
  const {status} = output;
  const limits = graph.device.limits;
  validateRequirement(
    id,
    limits.maxStorageBuffersPerShaderStage >= MESH_FIELD_PUBLICATION_STORAGE_BINDINGS,
    `field publication requires ${MESH_FIELD_PUBLICATION_STORAGE_BINDINGS} storage bindings, device maxStorageBuffersPerShaderStage is ${limits.maxStorageBuffersPerShaderStage}`
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupSizeX >= MESH_FIELD_REDUCTION_WORKGROUP_SIZE &&
      limits.maxComputeInvocationsPerWorkgroup >= MESH_FIELD_REDUCTION_WORKGROUP_SIZE,
    `unresolved count requires maxComputeWorkgroupSizeX and maxComputeInvocationsPerWorkgroup of at least ${MESH_FIELD_REDUCTION_WORKGROUP_SIZE}`
  );
  validateRequirement(
    id,
    limits.maxComputeWorkgroupStorageSize >= MESH_FIELD_REDUCTION_WORKGROUP_BYTES,
    `unresolved count requires maxComputeWorkgroupStorageSize of at least ${MESH_FIELD_REDUCTION_WORKGROUP_BYTES} bytes`
  );
  // Cell-wide kernels pack at most 256 invocations per workgroup. The reduction's first
  // level uses 256, its later levels shrink, and scalar publication needs one workgroup.
  preflightWGSLKernelNode(graph, {id, operation: id, bindings: [], invocationCount: cellCount});
  if (distanceSearch) {
    // The public level strategy loads the flat tree with a bounded dispatch and refits
    // one depth at a time with a 1D dispatch. The widest internal level has half the leaves.
    const refitWorkgroups = Math.ceil(
      distanceSearch.leafCapacity / 2 / MESH_FIELD_REDUCTION_WORKGROUP_SIZE
    );
    validateRequirement(
      id,
      refitWorkgroups <= limits.maxComputeWorkgroupsPerDimension,
      `distanceSearch BVH refit requires maxComputeWorkgroupsPerDimension of at least ${refitWorkgroups}`
    );
    preflightWGSLKernelNode(graph, {
      id: `${id}-internal-distance-bvh`,
      operation: OPERATION,
      bindings: [],
      workgroupSize: MESH_FIELD_REDUCTION_WORKGROUP_SIZE,
      invocationCount: 2 * distanceSearch.leafCapacity - 1
    });
  }

  const queries = createTransientView(graph, `${id}-queries`, 'float32x3', cellCount);
  // The indexed route stores per-cell budget flags in a second plane of the same binding.
  const minimum = createTransientView(
    graph,
    `${id}-minimum`,
    'float32',
    cellCount * (distanceSearch ? 2 : 1)
  );
  const traversalState = distanceSearch
    ? createTransientView(graph, `${id}-internal-distance-traversal`, 'uint32', 2)
    : undefined;
  const windingConverged = distanceSearch
    ? createTransientView(graph, `${id}-internal-winding-converged`, 'uint32', 1)
    : status.converged;
  const inside = createTransientView(graph, `${id}-winding-inside`, 'uint32', cellCount);
  const windingValidity = createTransientView(graph, `${id}-winding-validity`, 'uint32', cellCount);
  const unresolved = createTransientView(graph, `${id}-unresolved`, 'uint32', cellCount);
  const winding = new GPUWindingNumber({
    id: `${id}-winding`,
    kind: 'triangle-mesh',
    spatialContext,
    positions,
    triangles,
    queries,
    maximumIterations: tileCount,
    output: {
      windingNumber: output.windingNumber,
      inside,
      validity: windingValidity,
      status: {
        iterationCount: status.iterationCount,
        converged: windingConverged,
        iterationLimitReached: status.iterationLimitReached
      }
    }
  });
  // Keep the packed words as integers until replay validation and affine placement are complete.
  const parametersBinding = {
    ...getWGSLKernelBinding('parameters', grid.parameters),
    type: 'u32'
  } as const;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-grid-queries`,
      operation: OPERATION,
      variant: 'grid-queries',
      invocationCount: cellCount,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('queries', queries, 'read_write'),
        getWGSLKernelBinding('minimumDistance', minimum, 'read_write'),
        ...(traversalState
          ? [getWGSLKernelBinding('traversalState', traversalState, 'read_write')]
          : [])
      ],
      declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${COORDINATE_WGSL}
${GET_NAN_WGSL}
${EXACT_ORIENTATION_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}
${traversalState ? DISTANCE_TRAVERSAL_STATE_WGSL : ''}
override GRID_WIDTH: u32;
override GRID_HEIGHT: u32;

fn meshGridAxisBits(axis: u32, sampleIndex: f32) -> u32 {
  let originWord = parameters[parametersOffset + axis];
  let spacingWord = parameters[parametersOffset + 3u + axis];
  if (!isNormalOrZero(originWord) || (originWord & 0x7fffffffu) > bitcast<u32>(MAXIMUM_COORDINATE) ||
      spacingWord < 0x00800000u || spacingWord > bitcast<u32>(MAXIMUM_COORDINATE)) { return 0x7fc00000u; }
  if (sampleIndex == 0.0) { return originWord; }
  // The nonzero index is in [0.5, 8191.5]. With normal inputs up to 2^40 the two
  // product exponents differ by at most 179, within the affine accumulator's span of 200.
  return getExactAffineAxis(array<AffineProduct, 3>(
    makeAffineProduct(originWord, 0x3f800000u),
    makeAffineProduct(spacingWord, bitcast<u32>(sampleIndex)),
    AffineProduct(vec2u(0u), 0, false)
  ));
}
`,
      constants: {
        GRID_WIDTH: grid.dimensions[0],
        GRID_HEIGHT: grid.dimensions[1],
        PIXEL_SHIFT: grid.sampleLocation === 'cell-center' ? 0.5 : 0
      },
      body: /* wgsl */ `
let toleranceWord = parameters[parametersOffset + 6u];
let cell = vec3u(index % GRID_WIDTH, (index / GRID_WIDTH) % GRID_HEIGHT,
  index / (GRID_WIDTH * GRID_HEIGHT));
var point = vec3f(getNaN());
var distanceState = INVALID_DISTANCE;
if ((toleranceWord & 0x7fffffffu) == 0u ||
    (toleranceWord >= 0x00800000u && toleranceWord < 0x3f000000u)) {
  let sampleIndex = vec3f(cell) + vec3f(PIXEL_SHIFT);
  let samplePoint = bitcast<vec3f>(vec3u(meshGridAxisBits(0u, sampleIndex.x),
    meshGridAxisBits(1u, sampleIndex.y), meshGridAxisBits(2u, sampleIndex.z)));
  if (meshCoordinateIsValid(samplePoint)) {
    point = samplePoint;
    distanceState = NO_DISTANCE;
  }
}
let address = queriesOffset + 3u * index;
queries[address] = point.x;
queries[address + 1u] = point.y;
queries[address + 2u] = point.z;
minimumDistance[minimumDistanceOffset + index] = distanceState;
${
  traversalState
    ? /* wgsl */ `
if (index == 0u) {
  traversalState[traversalStateOffset + INVALID_MESH] = 0u;
  traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED] = 0u;
}`
    : ''
}
`
    })
  ];

  const triangleDistanceSource = getTriangleDistanceSource(robustNumerics);
  if (distanceSearch && traversalState) {
    nodes.push(
      ...createIndexedDistanceNodes(graph, {
        id,
        cellCount,
        positions,
        triangles,
        queries,
        minimum,
        distanceSearch,
        traversalState,
        triangleDistanceSource
      })
    );
  }

  for (let tile = 0; !distanceSearch && tile < tileCount; tile++) {
    const firstTriangle = tile * GPU_WINDING_NUMBER_TILE_SIZE;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-distance-tile-${tile}`,
        operation: OPERATION,
        variant: 'distance-tile',
        // contract-allow: single-invocation distance tile evaluates at most GPU_WINDING_NUMBER_TILE_SIZE = 64 triangles per sample.
        invocationCount: cellCount,
        bindings: [
          getWGSLKernelBinding('queries', queries),
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('triangles', triangles),
          getWGSLKernelBinding('minimumDistance', minimum, 'read_write')
        ],
        declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${COORDINATE_WGSL}
${WINDING_PREDICATES_WGSL}
${triangleDistanceSource}
override POSITION_COUNT: u32;
override FIRST_TRIANGLE: u32;
override TILE_TRIANGLE_COUNT: u32;
`,
        constants: {
          POSITION_COUNT: positions.length,
          FIRST_TRIANGLE: firstTriangle,
          TILE_TRIANGLE_COUNT: Math.min(
            GPU_WINDING_NUMBER_TILE_SIZE,
            triangles.length - firstTriangle
          )
        },
        body: /* wgsl */ `
let distanceAddress = minimumDistanceOffset + index;
var best = minimumDistance[distanceAddress];
if (best == INVALID_DISTANCE) { return; }
let queryAddress = queriesOffset + 3u * index;
let point = vec3f(queries[queryAddress], queries[queryAddress + 1u], queries[queryAddress + 2u]);
for (var triangle = 0u; triangle < ${GPU_WINDING_NUMBER_TILE_SIZE}u; triangle++) {
  if (triangle >= TILE_TRIANGLE_COUNT) { break; }
  let address = trianglesOffset + 3u * (FIRST_TRIANGLE + triangle);
  let rows = vec3u(triangles[address], triangles[address + 1u], triangles[address + 2u]);
  if (any(rows >= vec3u(POSITION_COUNT))) {
    best = INVALID_DISTANCE;
    break;
  }
  let first = meshFieldPosition(rows.x);
  let second = meshFieldPosition(rows.y);
  let third = meshFieldPosition(rows.z);
  if (!meshCoordinateIsValid(first) || !meshCoordinateIsValid(second) || !meshCoordinateIsValid(third)) {
    best = INVALID_DISTANCE;
    break;
  }
  let distanceValue = metricTriangleDistance(point, first, second, third);
  if (distanceValue != SURFACE_DISTANCE &&
      (!isFiniteValue(distanceValue) || distanceValue < 0.0 || distanceValue >= NO_DISTANCE)) {
    best = INVALID_DISTANCE;
    break;
  }
  best = min(best, distanceValue);
}
minimumDistance[distanceAddress] = best;
`
      })
    );
  }

  nodes.push(...winding.getCommandNodes(graph));
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-field`,
      operation: OPERATION,
      variant: 'publish-field',
      invocationCount: cellCount,
      bindings: [
        parametersBinding,
        getWGSLKernelBinding('minimumDistance', minimum),
        getWGSLKernelBinding('winding', output.windingNumber),
        getWGSLKernelBinding('converged', windingConverged),
        getWGSLKernelBinding('distances', output.distances, 'read_write'),
        getWGSLKernelBinding('unsignedDistances', output.unsignedDistances, 'read_write'),
        getWGSLKernelBinding('validity', output.validity, 'read_write'),
        getWGSLKernelBinding('unresolved', unresolved, 'read_write')
      ],
      declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
override TRIANGLE_COUNT: u32;
const WINDING_THRESHOLD: f32 = ${GPU_WINDING_NUMBER_DEFAULT_THRESHOLD};
`,
      constants: {TRIANGLE_COUNT: triangles.length},
      body: /* wgsl */ `
let minimum = minimumDistance[minimumDistanceOffset + index];
let onSurface = minimum == SURFACE_DISTANCE;
let magnitude = select(minimum, 0.0, onSurface);
let hasDistance = onSurface || (minimum >= ${MESH_FIELD_MINIMUM_NORMAL_FLOAT32} && minimum < NO_DISTANCE);
let empty = TRIANGLE_COUNT == 0u && minimum == NO_DISTANCE;
var signedDistance = getNaN();
var valid = false;
if (hasDistance && converged[convergedOffset] == 1u${
        distanceSearch
          ? ` && minimumDistance[minimumDistanceOffset + index + ${cellCount}u] == 0.0`
          : ''
      }) {
  let windingValue = winding[windingOffset + index];
  let tolerance = bitcast<f32>(parameters[parametersOffset + 6u]);
  // The winding producer publishes NaN whenever its per-query validity is zero.
  if (onSurface) {
    signedDistance = 0.0;
    valid = true;
  } else if (isFiniteValue(windingValue)) {
    let difference = windingValue - WINDING_THRESHOLD;${
      robustNumerics
        ? /* wgsl */ `
    var outsideBand = abs(difference) > tolerance;
    if (windingValue < WINDING_THRESHOLD && tolerance >= 0.25) {
      // These two operands are within a factor of two, so the lower endpoint is exact.
      outsideBand = windingValue < WINDING_THRESHOLD - tolerance;
    }`
        : ''
    }
    if (${robustNumerics ? 'outsideBand' : 'abs(difference) > tolerance'}) {
      signedDistance = select(magnitude, -magnitude, difference > 0.0);
      valid = true;
    }
  }
}
distances[distancesOffset + index] = signedDistance;
unsignedDistances[unsignedDistancesOffset + index] = select(getNaN(), magnitude, hasDistance);
validity[validityOffset + index] = u32(valid);
unresolved[unresolvedOffset + index] = u32(!valid && !empty);
`
    }),
    ...new GPUReduction({
      id: `${id}-count-unresolved`,
      input: unresolved,
      output: status.unresolvedCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-complete`,
      operation: OPERATION,
      variant: 'publish-complete',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('unresolvedCount', status.unresolvedCount),
        getWGSLKernelBinding('complete', status.complete, 'read_write'),
        ...(traversalState
          ? [
              getWGSLKernelBinding('traversalState', traversalState),
              getWGSLKernelBinding('windingConverged', windingConverged),
              getWGSLKernelBinding('converged', status.converged, 'read_write'),
              getWGSLKernelBinding(
                'iterationLimitReached',
                status.iterationLimitReached,
                'read_write'
              )
            ]
          : [])
      ],
      declarations: traversalState ? DISTANCE_TRAVERSAL_STATE_WGSL : undefined,
      body: /* wgsl */ `
complete[completeOffset] = u32(unresolvedCount[unresolvedCountOffset] == 0u);
${
  traversalState
    ? /* wgsl */ `
let distanceLimitReached = traversalState[traversalStateOffset + DISTANCE_LIMIT_REACHED] != 0u;
let convergedValue = windingConverged[windingConvergedOffset] == 1u && !distanceLimitReached;
converged[convergedOffset] = u32(convergedValue);
iterationLimitReached[iterationLimitReachedOffset] = u32(!convergedValue);`
    : ''
}
`
    })
  );
  return nodes;
}
