// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode
} from '@luma.gl/graph/gpu-core';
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

const TRIANGLE_DISTANCE_WGSL = /* wgsl */ `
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

fn meshExactPlaneDistance(determinant: vec2u, first: vec3f, second: vec3f, third: vec3f) -> f32 {
  // Both the volume determinant and twice projected area use the same base exponent.
  // Scale the exact area components to their largest binade before taking the norm.
  let areaX = meshExactProjectedArea(first.yz, second.yz, third.yz);
  let areaY = meshExactProjectedArea(first.zx, second.zx, third.zx);
  let areaZ = meshExactProjectedArea(first.xy, second.xy, third.xy);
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
    // achieves the plane distance, otherwise a closest point lies on a closed edge.
    let side = min(dot(fromFirst, cross(normal, firstDirection)),
      min(dot(fromSecond, cross(normal, secondDirection)),
        dot(fromThird, cross(normal, thirdDirection))));
    let coordinateScale = max(max(metricScale(first), metricScale(second)),
      max(metricScale(third), metricScale(point)));
    // The filter includes subtraction at the original coordinate scale. The normal
    // factor widens it when the scaled edge cross product is poorly conditioned.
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
    }
  }
  let edgeDistance = min(
    metricSegmentDistance(fromFirst, fromSecond, firstDirection, firstScale),
    min(metricSegmentDistance(fromSecond, fromThird, secondDirection, secondScale),
      metricSegmentDistance(fromThird, fromFirst, thirdDirection, thirdScale))
  );
  if (edgeDistance == 0.0 && windingExactDeterminant(first, second, third, point).x == 0u &&
      meshContainsCoplanarPoint(point, first, second, third)) { return SURFACE_DISTANCE; }
  return edgeDistance;
}

fn meshFieldPosition(row: u32) -> vec3f {
  let address = positionsOffset + 3u * row;
  return vec3f(positions[address], positions[address + 1u], positions[address + 2u]);
}
`;

/** Declares both tile traversals and GPU-only result publication. @internal */
export function createMeshSignedDistanceFieldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: Required<Pick<GPUMeshSignedDistanceFieldProps, 'id' | 'grid' | 'positions' | 'triangles' | 'output'>> & {
    spatialContext: GPUSpatialContext;
    cellCount: number;
    tileCount: number;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, positions, triangles, output, spatialContext, cellCount, tileCount} = options;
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

  const queries = createTransientView(graph, `${id}-queries`, 'float32x3', cellCount);
  const minimum = createTransientView(graph, `${id}-minimum`, 'float32', cellCount);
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
        converged: status.converged,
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
        getWGSLKernelBinding('minimumDistance', minimum, 'read_write')
      ],
      declarations: /* wgsl */ `
${DISTANCE_STATE_WGSL}
${COORDINATE_WGSL}
${GET_NAN_WGSL}
${EXACT_ORIENTATION_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}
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
`
    })
  ];

  for (let tile = 0; tile < tileCount; tile++) {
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
${TRIANGLE_DISTANCE_WGSL}
override POSITION_COUNT: u32;
override FIRST_TRIANGLE: u32;
override TILE_TRIANGLE_COUNT: u32;
`,
        constants: {
          POSITION_COUNT: positions.length,
          FIRST_TRIANGLE: firstTriangle,
          TILE_TRIANGLE_COUNT: Math.min(GPU_WINDING_NUMBER_TILE_SIZE, triangles.length - firstTriangle)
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
        getWGSLKernelBinding('converged', status.converged),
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
if (hasDistance && converged[convergedOffset] == 1u) {
  let windingValue = winding[windingOffset + index];
  let tolerance = bitcast<f32>(parameters[parametersOffset + 6u]);
  // The winding producer publishes NaN whenever its per-query validity is zero.
  if (onSurface) {
    signedDistance = 0.0;
    valid = true;
  } else if (isFiniteValue(windingValue)) {
    let difference = windingValue - WINDING_THRESHOLD;
    if (abs(difference) > tolerance) {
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
        getWGSLKernelBinding('complete', status.complete, 'read_write')
      ],
      body: 'complete[completeOffset] = u32(unresolvedCount[unresolvedCountOffset] == 0u);'
    })
  );
  return nodes;
}
