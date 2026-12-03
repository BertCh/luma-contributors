// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {
  INVERSE_DETERMINANT_RELATIVE_FLOOR,
  MAXIMUM_DEPTH,
  MAXIMUM_GRID_ORIGIN,
  MAXIMUM_INTRINSIC,
  MAXIMUM_INVERSE_AXIS,
  MINIMUM_DEPTH,
  MINIMUM_DEPTH_RESOLUTION,
  MINIMUM_FOCAL_LENGTH,
  MINIMUM_NORMAL_FLOAT32,
  VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD
} from './virtual-depth-camera-parameters';

// The registered LiDAR purpose uses stage 0 for splats and 1 for point-cloud noise.
export const VIRTUAL_DEPTH_CAMERA_RANDOM_PURPOSE = PHILOX_PURPOSES.splatSimulateLiDAR.id;
export const VIRTUAL_DEPTH_CAMERA_RANDOM_STAGE = 2;

export const VIRTUAL_DEPTH_CAMERA_SURFACE_DECLARATIONS = `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
const MAXIMUM_HEIGHT: f32 = ${getWGSLFloatLiteral(MAXIMUM_DEPTH)};
`;

/** Canonical band validity is authoritative. A missing building sample leaves a hole, as does missing terrain. */
export function getVirtualDepthCameraSurfaceBody(hasBuildings: boolean): string {
  return /* wgsl */ `
  let elevation = elevationValues[elevationValuesOffset + index];
  var height = elevation;
  var usable = elevationValidity[elevationValidityOffset + index] != 0u &&
    isFiniteValue(elevation) && abs(elevation) <= MAXIMUM_HEIGHT;
  ${
    hasBuildings
      ? `
    let building = buildingValues[buildingValuesOffset + index];
    usable = usable && buildingValidity[buildingValidityOffset + index] != 0u &&
      isFiniteValue(building) && building >= 0.0 && building <= MAXIMUM_HEIGHT;
    if (usable) { height += building; }
  `
      : ''
  }
  surfaceHeights[surfaceHeightsOffset + index] =
    select(getNaN(), height, usable && abs(height) <= MAXIMUM_HEIGHT);
`;
}

export function getVirtualDepthCameraTraceDeclarations(
  gridWidth: number,
  gridHeight: number,
  imageWidth: number,
  maximumIterations: number
): string {
  const word = VIRTUAL_DEPTH_CAMERA_PARAMETER_WORD;
  return /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${GUARDED_ATAN2_WGSL}
${PHILOX_WGSL}
const GRID_WIDTH: u32 = ${gridWidth}u;
const GRID_HEIGHT: u32 = ${gridHeight}u;
const IMAGE_WIDTH: u32 = ${imageWidth}u;
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
const MINIMUM_DEPTH: f32 = ${getWGSLFloatLiteral(MINIMUM_DEPTH)};
const MAXIMUM_DEPTH: f32 = ${getWGSLFloatLiteral(MAXIMUM_DEPTH)};
const OUTSIDE_DEPTH: f32 = 2.0 * MAXIMUM_DEPTH;
const MAXIMUM_GRID_ORIGIN: f32 = ${getWGSLFloatLiteral(MAXIMUM_GRID_ORIGIN)};
const MAXIMUM_INVERSE_AXIS: f32 = ${getWGSLFloatLiteral(MAXIMUM_INVERSE_AXIS)};
const MAXIMUM_INTRINSIC: f32 = ${getWGSLFloatLiteral(MAXIMUM_INTRINSIC)};
const MINIMUM_FOCAL_LENGTH: f32 = ${getWGSLFloatLiteral(MINIMUM_FOCAL_LENGTH)};
const MINIMUM_DEPTH_RESOLUTION: f32 = ${getWGSLFloatLiteral(MINIMUM_DEPTH_RESOLUTION)};
const INVERSE_DETERMINANT_RELATIVE_FLOOR: f32 = ${getWGSLFloatLiteral(INVERSE_DETERMINANT_RELATIVE_FLOOR)};
const MINIMUM_NORMAL_FLOAT32: f32 = ${getWGSLFloatLiteral(MINIMUM_NORMAL_FLOAT32)};
const MAXIMUM_QUANTISATION_SHIFT: u32 = 25u;
const INVALID_PARAMETERS: u32 = 0x80000000u;
const ITERATION_LIMIT_REACHED: u32 = 0x40000000u;

struct Camera {
  focalLength: vec2f,
  principalPoint: vec2f,
  origin: vec3f,
  forward: vec3f,
  right: vec3f,
  inverseColumn: vec2f,
  inverseRow: vec2f,
  minimumDepth: f32,
  maximumDepth: f32,
  depthSigmaIntercept: f32,
  depthSigmaSlope: f32,
  depthResolution: f32,
  incidenceDropout: f32,
}

struct SurfaceHit {
  depth: f32,
  gradient: vec2f,
}

struct CellFacets {
  anchorHeight: f32,
  columnFacetGradient: vec2f,
  rowFacetGradient: vec2f,
  validity: u32,
}

struct RayTrace {
  hit: SurfaceHit,
  evidence: u32,
}

fn readParameter(wordIndex: u32) -> f32 {
  return bitcast<f32>(parameters[parametersOffset + wordIndex]);
}

fn readPair(wordIndex: u32) -> vec2f {
  return vec2f(readParameter(wordIndex), readParameter(wordIndex + 1u));
}

fn readTriple(wordIndex: u32) -> vec3f {
  return vec3f(readPair(wordIndex), readParameter(wordIndex + 2u));
}

fn readCamera() -> Camera {
  return Camera(
    readPair(${word.focalLength}u), readPair(${word.principalPoint}u), readTriple(${word.gridPosition}u),
    readTriple(${word.forward}u), readTriple(${word.right}u),
    readPair(${word.inverseColumn}u), readPair(${word.inverseRow}u),
    readParameter(${word.minimumDepth}u), readParameter(${word.maximumDepth}u),
    readParameter(${word.depthSigmaIntercept}u), readParameter(${word.depthSigmaSlope}u),
    readParameter(${word.depthResolution}u), readParameter(${word.incidenceDropout}u)
  );
}

fn isCameraUsable(camera: Camera) -> bool {
  // The constructor checks the view's shape. Its bytes may be rewritten before every submission.
  for (var wordIndex = 1u; wordIndex <= ${word.incidenceDropout}u; wordIndex++) {
    if (!isFiniteValue(readParameter(wordIndex))) { return false; }
  }
  if (any(abs(camera.inverseColumn) > vec2f(MAXIMUM_INVERSE_AXIS)) ||
      any(abs(camera.inverseRow) > vec2f(MAXIMUM_INVERSE_AXIS)) ||
      any(abs(camera.forward) > vec3f(1.001)) || any(abs(camera.right) > vec3f(1.001))) {
    return false;
  }
  let mainProduct = camera.inverseColumn.x * camera.inverseRow.y;
  let crossProduct = camera.inverseColumn.y * camera.inverseRow.x;
  let inverseDeterminant = abs(mainProduct - crossProduct);
  let productMagnitude = abs(mainProduct) + abs(crossProduct);
  return all(camera.focalLength >= vec2f(MINIMUM_FOCAL_LENGTH)) &&
    all(camera.focalLength <= vec2f(MAXIMUM_INTRINSIC)) &&
    all(abs(camera.principalPoint) <= vec2f(MAXIMUM_INTRINSIC)) &&
    all(abs(camera.origin.xy) <= vec2f(MAXIMUM_GRID_ORIGIN)) &&
    abs(camera.origin.z) <= MAXIMUM_DEPTH &&
    abs(dot(camera.forward, camera.forward) - 1.0) <= 0.001 &&
    abs(dot(camera.right, camera.right) - 1.0) <= 0.001 &&
    abs(dot(camera.forward, camera.right)) <= 0.001 &&
    inverseDeterminant >= MINIMUM_NORMAL_FLOAT32 &&
    inverseDeterminant > productMagnitude * INVERSE_DETERMINANT_RELATIVE_FLOOR &&
    camera.minimumDepth >= MINIMUM_DEPTH && camera.maximumDepth <= MAXIMUM_DEPTH &&
    camera.maximumDepth > camera.minimumDepth &&
    camera.depthSigmaIntercept >= 0.0 && camera.depthSigmaIntercept <= MAXIMUM_DEPTH &&
    camera.depthSigmaSlope >= 0.0 && camera.depthSigmaSlope <= 1.0 &&
    (camera.depthResolution == 0.0 || camera.depthResolution >= MINIMUM_DEPTH_RESOLUTION) &&
    camera.depthResolution <= MAXIMUM_DEPTH &&
    camera.incidenceDropout >= 0.0 && camera.incidenceDropout <= 1.0;
}

// Saturating a crossing outside the legal interval avoids overflowing when the velocity is tiny.
// All callers have already checked that the velocity is nonzero.
fn crossingDepth(delta: f32, velocity: f32) -> f32 {
  if (abs(delta) > OUTSIDE_DEPTH * abs(velocity)) {
    return select(-OUTSIDE_DEPTH, OUTSIDE_DEPTH, (delta > 0.0) == (velocity > 0.0));
  }
  return delta / velocity;
}

fn clipAxis(interval: vec2f, origin: f32, velocity: f32, upper: f32) -> vec2f {
  if (velocity == 0.0) {
    if (origin < 0.0 || origin > upper) { return vec2f(OUTSIDE_DEPTH, -OUTSIDE_DEPTH); }
    return interval;
  }
  let first = crossingDepth(-origin, velocity);
  let second = crossingDepth(upper - origin, velocity);
  return vec2f(max(interval.x, min(first, second)), min(interval.y, max(first, second)));
}

fn firstCell(coordinate: f32, velocity: f32, upper: i32) -> i32 {
  let lower = floor(coordinate);
  // On a boundary, start on the side into which the ray advances.
  let adjustment = select(0i, 1i, velocity < 0.0 && coordinate == lower);
  return clamp(i32(lower) - adjustment, 0i, upper);
}

fn nextCrossing(cell: i32, origin: f32, velocity: f32) -> f32 {
  if (velocity == 0.0) { return OUTSIDE_DEPTH; }
  let boundary = cell + select(0i, 1i, velocity > 0.0);
  return crossingDepth(f32(boundary) - origin, velocity);
}

fn intersectFacet(
  anchorRelativeHeight: f32, gradient: vec2f, firstFacet: bool, localPosition: vec2f,
  direction: vec3f, interval: vec2f
) -> SurfaceHit {
  let separationRate = direction.z - dot(gradient, direction.xy);
  // Parallel and coplanar rays supply no unique crossing of this facet.
  if (separationRate == 0.0) { return SurfaceHit(); }
  let separation = fma(-direction.z, interval.x, anchorRelativeHeight) +
    dot(gradient, localPosition);
  let delta = separation / separationRate;
  if (!isFiniteValue(delta) || delta < 0.0 || delta > interval.y - interval.x) {
    return SurfaceHit();
  }
  let hitPosition = fma(direction.xy, vec2f(delta), localPosition);
  // The square's clipping interval already limits both pixel coordinates. The only
  // remaining barycentric constraint separates its two triangles along (0,0) to (1,1).
  let outsideRowFacet = hitPosition.y < hitPosition.x;
  let outsideColumnFacet = hitPosition.y > hitPosition.x;
  if (select(outsideRowFacet, outsideColumnFacet, firstFacet)) {
    return SurfaceHit();
  }
  return SurfaceHit(min(interval.x + delta, interval.y), gradient);
}

fn readCellFacets(cell: vec2i) -> CellFacets {
  let corner = surfaceHeightsOffset + u32(cell.y) * GRID_WIDTH + u32(cell.x);
  let startHeight = surfaceHeights[corner];
  let columnHeight = surfaceHeights[corner + 1u];
  let rowHeight = surfaceHeights[corner + GRID_WIDTH];
  let diagonalHeight = surfaceHeights[corner + GRID_WIDTH + 1u];
  if (!isFiniteValue(startHeight) || !isFiniteValue(diagonalHeight)) { return CellFacets(); }
  var facets = CellFacets();
  facets.anchorHeight = startHeight;
  if (isFiniteValue(columnHeight)) {
    facets.columnFacetGradient = vec2f(columnHeight - startHeight, diagonalHeight - columnHeight);
    facets.validity |= 1u;
  }
  if (isFiniteValue(rowHeight)) {
    facets.rowFacetGradient = vec2f(diagonalHeight - rowHeight, rowHeight - startHeight);
    facets.validity |= 2u;
  }
  return facets;
}

fn intersectCell(cell: vec2i, origin: vec3f, direction: vec3f, interval: vec2f) -> SurfaceHit {
  let facets = readCellFacets(cell);
  let localPosition = fma(direction.xy, vec2f(interval.x), origin.xy - vec2f(cell));
  // Subtract the camera height before advancing to the entry plane. At a large datum
  // offset, advancing an absolute height can round away the full near-plane displacement.
  let anchorRelativeHeight = facets.anchorHeight - origin.z;
  var nearest = SurfaceHit();
  if ((facets.validity & 1u) != 0u) {
    nearest = intersectFacet(anchorRelativeHeight, facets.columnFacetGradient, true,
      localPosition, direction, interval);
  }
  if ((facets.validity & 2u) != 0u) {
    let second = intersectFacet(anchorRelativeHeight, facets.rowFacetGradient, false,
      localPosition, direction, interval);
    if (second.depth > 0.0 && (nearest.depth == 0.0 || second.depth < nearest.depth)) {
      nearest = second;
    }
  }
  return nearest;
}

fn intersectCornerCell(
  cell: vec2i, vertex: vec2i, depth: f32, direction: vec3f, upper: vec2i
) -> SurfaceHit {
  if (any(cell < vec2i(0)) || any(cell > upper)) { return SurfaceHit(); }
  let facets = readCellFacets(cell);
  let localVertex = vertex - cell;
  if ((facets.validity & 1u) != 0u && localVertex.y <= localVertex.x &&
      direction.z != dot(facets.columnFacetGradient, direction.xy)) {
    return SurfaceHit(depth, facets.columnFacetGradient);
  }
  if ((facets.validity & 2u) != 0u && localVertex.y >= localVertex.x &&
      direction.z != dot(facets.rowFacetGradient, direction.xy)) {
    return SurfaceHit(depth, facets.rowFacetGradient);
  }
  return SurfaceHit();
}

fn intersectCorner(
  cell: vec2i, neighborStep: vec2i, vertex: vec2i, depth: f32,
  originHeight: f32, direction: vec3f, upper: vec2i
) -> SurfaceHit {
  if (any(vertex < vec2i(0)) || any(vertex > upper + vec2i(1))) { return SurfaceHit(); }
  let height = surfaceHeights[surfaceHeightsOffset + u32(vertex.y) * GRID_WIDTH + u32(vertex.x)];
  if (!isFiniteValue(height)) { return SurfaceHit(); }
  let relativeHeight = height - originHeight;
  if (direction.z == 0.0) {
    if (relativeHeight != 0.0) { return SurfaceHit(); }
  } else if (relativeHeight / direction.z != depth) {
    return SurfaceHit();
  }
  // Current cell, column neighbor, row neighbor, then diagonal neighbor. Each cell
  // prefers its column facet. Integer corner membership keeps zero-width visits exact.
  let current = intersectCornerCell(cell, vertex, depth, direction, upper);
  if (current.depth > 0.0) { return current; }
  let column = intersectCornerCell(cell + vec2i(neighborStep.x, 0), vertex, depth, direction, upper);
  if (column.depth > 0.0) { return column; }
  let row = intersectCornerCell(cell + vec2i(0, neighborStep.y), vertex, depth, direction, upper);
  if (row.depth > 0.0) { return row; }
  return intersectCornerCell(cell + neighborStep, vertex, depth, direction, upper);
}

fn traceRay(camera: Camera, direction: vec3f) -> RayTrace {
  let upper = vec2i(i32(GRID_WIDTH) - 2i, i32(GRID_HEIGHT) - 2i);
  let horizontalClip = clipAxis(vec2f(camera.minimumDepth, camera.maximumDepth),
    camera.origin.x, direction.x, f32(upper.x + 1i));
  let clipped = clipAxis(horizontalClip, camera.origin.y, direction.y, f32(upper.y + 1i));
  if (clipped.x > clipped.y) { return RayTrace(); }

  let entry = fma(direction.xy, vec2f(clipped.x), camera.origin.xy);
  var cell = vec2i(firstCell(entry.x, direction.x, upper.x), firstCell(entry.y, direction.y, upper.y));
  let cellStep = vec2i(sign(direction.xy));
  let movesAcrossBothAxes = all(cellStep != vec2i(0));
  // A clipped ray can start exactly on a corner. Those contacts belong to the
  // first iteration, so an empty budget must not return an entry-corner hit.
  if (MAXIMUM_ITERATIONS > 0u && movesAcrossBothAxes) {
    let vertex = vec2i(round(entry));
    if (crossingDepth(f32(vertex.x) - camera.origin.x, direction.x) == clipped.x &&
        crossingDepth(f32(vertex.y) - camera.origin.y, direction.y) == clipped.x) {
      // Derive the outgoing cell from the crossing itself. The entry FMA can round
      // slightly to either side of an exact float32 crossing.
      let outgoingCell = vertex - vec2i(select(0i, 1i, cellStep.x < 0i),
        select(0i, 1i, cellStep.y < 0i));
      let cornerHit = intersectCorner(outgoingCell, -cellStep, vertex, clipped.x,
        camera.origin.z, direction, upper);
      if (cornerHit.depth > 0.0) { return RayTrace(cornerHit, 1u); }
      cell = clamp(outgoingCell, vec2i(0), upper);
    }
  }
  var startDepth = clipped.x;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    let columnCrossing = nextCrossing(cell.x, camera.origin.x, direction.x);
    let rowCrossing = nextCrossing(cell.y, camera.origin.y, direction.y);
    let boundary = min(columnCrossing, rowCrossing);
    let endDepth = max(startDepth, min(boundary, clipped.y));
    let hit = intersectCell(cell, camera.origin, direction, vec2f(startDepth, endDepth));
    if (hit.depth > 0.0) { return RayTrace(hit, iteration + 1u); }
    // All incident facets at a simultaneous crossing belong to this iteration.
    // This includes a corner on the inclusive far plane and the last budgeted step.
    if (movesAcrossBothAxes && columnCrossing == rowCrossing && boundary == endDepth) {
      let vertex = cell + vec2i(select(0i, 1i, cellStep.x > 0i),
        select(0i, 1i, cellStep.y > 0i));
      let cornerHit = intersectCorner(cell, cellStep, vertex, boundary, camera.origin.z, direction, upper);
      if (cornerHit.depth > 0.0) { return RayTrace(cornerHit, iteration + 1u); }
    }
    if (boundary >= clipped.y) { return RayTrace(SurfaceHit(), iteration + 1u); }
    cell += vec2i(select(0i, cellStep.x, columnCrossing <= rowCrossing),
      select(0i, cellStep.y, rowCrossing <= columnCrossing));
    if (any(cell < vec2i(0)) || any(cell > upper)) { return RayTrace(SurfaceHit(), iteration + 1u); }
    startDepth = endDepth;
  }
  return RayTrace(SurfaceHit(), MAXIMUM_ITERATIONS | ITERATION_LIMIT_REACHED);
}

fn quantiseSensorDepth(depth: f32, resolution: f32) -> f32 {
  if (depth < 0.5 * resolution) { return 0.0; }
  // When the bin spacing is below the smaller adjacent float32 spacing, rounding
  // the nearest bin back to float32 returns this same depth.
  if (resolution < depth * (1.0 / 16777216.0)) { return depth; }

  // Both inputs are positive and normal. Compute floor(2 * depth / resolution)
  // with their represented significands, so float32 division cannot invent a tie.
  let depthBits = bitcast<u32>(depth);
  let resolutionBits = bitcast<u32>(resolution);
  let shift = ((depthBits >> 23u) + 1u) - (resolutionBits >> 23u);
  let depthSignificand = (depthBits & 0x7fffffu) | 0x800000u;
  let resolutionSignificand = (resolutionBits & 0x7fffffu) | 0x800000u;
  let initialShift = min(shift, 8u);
  let numerator = depthSignificand << initialShift;
  var doubledBins = numerator / resolutionSignificand;
  var remainder = numerator % resolutionSignificand;
  // The ratio is at most 2^24. The maximum shift is 25, leaving at most 17 bits.
  for (var bitIndex = initialShift; bitIndex < MAXIMUM_QUANTISATION_SHIFT; bitIndex++) {
    if (bitIndex >= shift) { break; }
    remainder <<= 1u;
    let carries = remainder >= resolutionSignificand;
    doubledBins = (doubledBins << 1u) | u32(carries);
    remainder -= select(0u, resolutionSignificand, carries);
  }
  let nearestBin = (doubledBins + 1u) >> 1u;
  return f32(nearestBin) * resolution;
}

fn sampleSensorDepth(pixel: u32, camera: Camera, cleanDepth: f32, incidenceCosine: f32) -> f32 {
  let sigma = camera.depthSigmaIntercept + camera.depthSigmaSlope * cleanDepth;
  var depth = cleanDepth;
  if (sigma > 0.0 || camera.incidenceDropout > 0.0) {
    let seed = parameters[parametersOffset + ${word.seed}u];
    let words = philox4x32(
      vec4u(pixel, 0u, ${VIRTUAL_DEPTH_CAMERA_RANDOM_STAGE}u, 0u),
      vec2u(seed, ${VIRTUAL_DEPTH_CAMERA_RANDOM_PURPOSE}u)
    );
    if (philoxUnitFloat(words.z) < camera.incidenceDropout * (1.0 - incidenceCosine)) {
      return getNaN();
    }
    if (sigma > 0.0) {
      let radius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let azimuth = 6.283185307179586 * philoxOpenUnitFloat(words.y);
      depth = fma(radius * cos(azimuth), sigma, depth);
    }
  }
  if (camera.depthResolution > 0.0 && isFiniteValue(depth)) {
    depth = quantiseSensorDepth(depth, camera.depthResolution);
  }
  return depth;
}
`;
}

export const VIRTUAL_DEPTH_CAMERA_TRACE_BODY = /* wgsl */ `
  let camera = readCamera();
  var depth = getNaN();
  var angle = getNaN();
  var valid = false;
  var evidence = INVALID_PARAMETERS;
  if (isCameraUsable(camera)) {
    let pixelCenter = vec2f(f32(index % IMAGE_WIDTH), f32(index / IMAGE_WIDTH)) + vec2f(0.5);
    let slope = (pixelCenter - camera.principalPoint) / camera.focalLength;
    let forward = normalize(camera.forward);
    let down = normalize(cross(forward, camera.right));
    let right = normalize(cross(down, forward));
    // The coefficient along forward is one. The ray parameter is optical-axis depth.
    let worldDirection = forward + right * slope.x + down * slope.y;
    let direction = vec3f(dot(camera.inverseColumn, worldDirection.xy),
      dot(camera.inverseRow, worldDirection.xy), worldDirection.z);
    let traced = traceRay(camera, direction);
    evidence = traced.evidence;
    if (traced.hit.depth > 0.0) {
      let worldGradient = traced.hit.gradient.x * camera.inverseColumn +
        traced.hit.gradient.y * camera.inverseRow;
      let normal = normalize(vec3f(-worldGradient, 1.0));
      let unitRay = normalize(worldDirection);
      let incidenceCosine = clamp(abs(dot(normal, unitRay)), 0.0, 1.0);
      let measured = sampleSensorDepth(index, camera, traced.hit.depth, incidenceCosine);
      valid = isFiniteValue(measured) && measured >= camera.minimumDepth && measured <= camera.maximumDepth;
      if (valid) {
        depth = measured;
        angle = guardedAtan2(length(cross(normal, unitRay)), incidenceCosine);
      }
    }
  }
  depthOutput[depthOutputOffset + index] = depth;
  angleOutput[angleOutputOffset + index] = angle;
  validityOutput[validityOutputOffset + index] = u32(valid);
  rayEvidence[rayEvidenceOffset + index] = evidence;
`;

export const VIRTUAL_DEPTH_CAMERA_STATUS_BODY = /* wgsl */ `
  let evidence = maximumEvidence[maximumEvidenceOffset];
  let finished = (evidence & 0xc0000000u) == 0u;
  complete[completeOffset] = u32(finished);
  converged[convergedOffset] = u32(finished);
  iterationCount[iterationCountOffset] = evidence & 0x3fffffffu;
  iterationLimitReached[iterationLimitReachedOffset] = u32((evidence & 0x40000000u) != 0u);
`;
