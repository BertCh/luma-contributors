// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {RasterGridAffine} from '../../../analysis-core/contracts/raster-grid';
import type {GPUDelaunayTessellationOutput} from '../../../analysis-core/delaunay-tessellation/gpu-delaunay-tessellation';
import {
  getSegmentBVHNodes,
  NEXT_BVH_SUBTREE_WGSL
} from '../../../analysis-core/graph-support/segment-bvh';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {SIGNED_DISTANCE_RASTER_WGSL} from '../../../raster-analysis/signed-distance-field/signed-distance-field-affine-wgsl';
import type {GPUTINGridOutput} from './gpu-tin-grid';
import {TIN_GRID_AFFINE_EDGE_WGSL} from './tin-grid-affine-wgsl';
import {
  TIN_GRID_ADDITIONAL_STATUS_FIELDS,
  TIN_GRID_INITIAL_STATUS_FIELDS,
  TIN_GRID_OPERATION
} from './tin-grid-parameters';

export const TIN_GRID_FRAME_WORD_COUNT = 5;

const STATE_WGSL = /* wgsl */ `
const LIVE_COUNT: u32 = 0u;
const INPUT_INCOMPLETE: u32 = 1u;
const GRID_INVALID: u32 = 2u;
const INVALID_COUNT: u32 = 3u;
const UNRESOLVED_COUNT: u32 = 4u;`;

const READ_TRIANGLE_WGSL = /* wgsl */ `
fn readTriangle(triangleRow: u32) -> vec3u {
  let word = trianglesOffset + 3u * triangleRow;
  return vec3u(triangles[word], triangles[word + 1u], triangles[word + 2u]);
}`;

const READ_POSITION_WGSL = /* wgsl */ `
fn readPositionBits(pointRow: u32) -> vec2u {
  let word = positionsOffset + 2u * pointRow;
  return vec2u(positions[word], positions[word + 1u]);
}
fn readPosition(pointRow: u32) -> vec2f {
  return bitcast<vec2f>(readPositionBits(pointRow));
}`;

const NORMAL_COORDINATES_WGSL = /* wgsl */ `
fn supportedCoordinate(coordinate: u32) -> bool {
  let magnitude = coordinate & 0x7fffffffu;
  return magnitude < 0x7f800000u && (magnitude >= 0x00800000u || magnitude == 0u);
}
fn supportedPosition(position: vec2u) -> bool {
  return supportedCoordinate(position.x) && supportedCoordinate(position.y);
}`;

const TRIANGLE_AREA_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
fn twiceArea(first: vec2f, second: vec2f, third: vec2f) -> f32 {
  // Only use the f32 determinant well away from cancellation. In the remaining cases the
  // shared predicate forms the magnitude from the exact determinant of the original coordinates.
  let left = (first.x - third.x) * (second.y - third.y);
  let right = (first.y - third.y) * (second.x - third.x);
  let determinant = left - right;
  let productMagnitude = abs(left) + abs(right);
  let minimumNormal = bitcast<f32>(0x00800000u);
  // A nonzero product below the normal range can flush to zero. Fall back before relying on it.
  let leftRepresentable = abs(left) >= minimumNormal || first.x == third.x || second.y == third.y;
  let rightRepresentable = abs(right) >= minimumNormal || first.y == third.y || second.x == third.x;
  if (isFiniteBits(productMagnitude) && isFiniteBits(determinant) &&
      leftRepresentable && rightRepresentable && abs(determinant) >= minimumNormal &&
      abs(determinant) > productMagnitude * 0.125) {
    return determinant;
  }
  return orientExactDeterminant(first, second, third);
}`;

const TRIANGLE_BOUNDS_WGSL = /* wgsl */ `
fn writeBounds(triangleRow: u32, minimum: vec2f, maximum: vec2f) {
  let word = triangleRow * 2u;
  minima[minimaOffset + word] = minimum.x;
  minima[minimaOffset + word + 1u] = minimum.y;
  maxima[maximaOffset + word] = maximum.x;
  maxima[maximaOffset + word + 1u] = maximum.y;
}
fn skipBounds(triangleRow: u32) {
  let limit = bitcast<f32>(0x7f7fffffu);
  writeBounds(triangleRow, vec2f(limit), vec2f(-limit));
}
fn indexTriangle(triangleRow: u32) -> bool {
  let rows = readTriangle(triangleRow);
  if (any(rows >= vec3u(POINT_COUNT))) { return false; }
  if (!isFiniteValueBits(sourceValues[sourceValuesOffset + rows.x]) ||
      !isFiniteValueBits(sourceValues[sourceValuesOffset + rows.y]) ||
      !isFiniteValueBits(sourceValues[sourceValuesOffset + rows.z])) { return false; }
  let firstBits = readPositionBits(rows.x);
  let secondBits = readPositionBits(rows.y);
  let thirdBits = readPositionBits(rows.z);
  if (!(supportedPosition(firstBits) && supportedPosition(secondBits) && supportedPosition(thirdBits))) {
    return false;
  }
  let first = bitcast<vec2f>(firstBits);
  let second = bitcast<vec2f>(secondBits);
  let third = bitcast<vec2f>(thirdBits);
  let area = twiceArea(first, second, third);
  if (!isFiniteBits(area) || !(area > 0.0)) { return false; }
  writeBounds(triangleRow, min(first, min(second, third)), max(first, max(second, third)));
  return true;
}`;

const CANDIDATE_KEYS_WGSL = /* wgsl */ `
const MISSING_TRIANGLE: u32 = 0xffffffffu;
// The source point and triangle row caps both leave the high bit available.
const EXACT_VERTEX_BIT: u32 = 0x80000000u;`;

const CELL_ENVELOPE_WGSL = /* wgsl */ `
// Compare the exact three-term affine sum to its rounded coordinate. Reuse the shared
// affine products and integer accumulator. Four 48-bit terms shifted by 200 bits fit in 256 bits.
fn affineResidualSign(axis: u32, pixel: vec2f, rounded: u32) -> i32 {
  let terms = array<AffineProduct, 4>(
    makeAffineProduct(parameters[parametersOffset + axis], 0x3f800000u),
    makeAffineProduct(parameters[parametersOffset + 2u + 2u * axis], bitcast<u32>(pixel.x)),
    makeAffineProduct(parameters[parametersOffset + 3u + 2u * axis], bitcast<u32>(pixel.y)),
    makeAffineProduct(rounded ^ 0x80000000u, 0x3f800000u)
  );
  var minimumExponent = 1000;
  var maximumExponent = -1000;
  for (var termIndex = 0u; termIndex < 4u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y != 0u) {
      minimumExponent = min(minimumExponent, term.exponent);
      maximumExponent = max(maximumExponent, term.exponent);
    }
  }
  if (minimumExponent > maximumExponent) { return 0; }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return 2; }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var termIndex = 0u; termIndex < 4u; termIndex++) {
    let term = terms[termIndex];
    if (term.words.y == 0u) { continue; }
    let shift = u32(term.exponent - minimumExponent);
    if (term.negative) {
      accumulateShifted(&negative, term.words.x, term.words.y, shift);
    } else {
      accumulateShifted(&positive, term.words.x, term.words.y, shift);
    }
  }
  for (var slot = 8u; slot > 0u; slot--) {
    let plus = positive[slot - 1u];
    let minus = negative[slot - 1u];
    if (plus != minus) { return select(-1, 1, plus > minus); }
  }
  return 0;
}

// A nonzero residual puts the exact coordinate strictly between the rounded word and its
// neighbor in the residual's direction. Return their bits in increasing numerical order.
fn getAxisEnvelope(axis: u32, pixel: vec2f, rounded: u32) -> vec2u {
  let invalid = vec2u(0x7fc00000u);
  if (!isNormalOrZero(rounded)) { return invalid; }
  let residual = affineResidualSign(axis, pixel, rounded);
  if (residual == 0) { return vec2u(rounded); }
  if (residual == 2 || (rounded & 0x7fffffffu) == 0u) { return invalid; }
  let negative = (rounded >> 31u) != 0u;
  let neighbor = select(rounded - 1u, rounded + 1u, negative == (residual < 0));
  if (!isNormalOrZero(neighbor)) { return invalid; }
  return select(vec2u(rounded, neighbor), vec2u(neighbor, rounded), residual < 0);
}`;

const CELL_CANDIDATE_WGSL = /* wgsl */ `
const OUTSIDE_TRIANGLE: u32 = 0u;
const INSIDE_TRIANGLE: u32 = 1u;
const UNRESOLVED_TRIANGLE: u32 = 2u;
struct Location { weights: vec3f, code: u32, candidateKey: u32 }

fn locateInTriangle(point: vec2f, pixel: vec2f, exactPoint: bool, triangleRow: u32) -> Location {
  let rows = readTriangle(triangleRow);
  let vertices = array<vec2f, 3>(readPosition(rows.x), readPosition(rows.y), readPosition(rows.z));
  if (exactPoint) {
    for (var vertex = 0u; vertex < 3u; vertex++) {
      if (all(point == vertices[vertex])) {
        return Location(vec3f(0.0), INSIDE_TRIANGLE, rows[vertex] | EXACT_VERTEX_BIT);
      }
    }
  }
  var areas = vec3f(0.0);
  var unresolved = false;
  for (var vertex = 0u; vertex < 3u; vertex++) {
    let start = vertices[(vertex + 1u) % 3u];
    let end = vertices[(vertex + 2u) % 3u];
    if (!exactPoint) {
      let area = getAffineEdgeArea(start, end, pixel);
      if (area.orientation < 0) {
        return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE);
      }
      areas[vertex] = area.magnitude;
      unresolved = unresolved || area.orientation == 2;
      continue;
    }
    let area = twiceArea(start, end, point);
    if (isFiniteBits(area)) {
      if (area < 0.0) { return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE); }
      areas[vertex] = area;
    } else {
      // For an unsupported magnitude, the sign can still disqualify the triangle. Try the
      // remaining edges before calling a candidate unresolved.
      let orientation = orientSign(start, end, point);
      if (orientation < 0) { return Location(vec3f(0.0), OUTSIDE_TRIANGLE, MISSING_TRIANGLE); }
      unresolved = unresolved || orientation != 0;
    }
  }
  let largest = max(areas.x, max(areas.y, areas.z));
  if (unresolved || !(largest > 0.0)) {
    return Location(vec3f(0.0), UNRESOLVED_TRIANGLE, MISSING_TRIANGLE);
  }
  // The three opposite-edge areas sum to the full area. Scale first to avoid overflow.
  let scale = select(1.0, 0.25, largest > bitcast<f32>(0x7e800000u));
  let scaled = (areas * scale) / (largest * scale);
  return Location(scaled / (scaled.x + scaled.y + scaled.z), INSIDE_TRIANGLE, triangleRow);
}

fn storeCandidate(cell: u32, candidateKey: u32, weights: vec3f) {
  let word = candidatesOffset + cell * 4u;
  candidates[word] = candidateKey;
  candidates[word + 1u] = bitcast<u32>(weights.x);
  candidates[word + 2u] = bitcast<u32>(weights.y);
  candidates[word + 3u] = bitcast<u32>(weights.z);
}`;

const LOCATE_CELL_WGSL = /* wgsl */ `
  storeCandidate(index, MISSING_TRIANGLE, vec3f(0.0));
  if (atomicLoad(&frameState[frameStateOffset + INPUT_INCOMPLETE]) != 0u ||
      atomicLoad(&frameState[frameStateOffset + GRID_INVALID]) != 0u ||
      atomicLoad(&frameState[frameStateOffset + LIVE_COUNT]) == 0u) { return; }
  let pixel = vec2f(f32(index % WIDTH), f32(index / WIDTH)) + vec2f(PIXEL_SHIFT);
  let pointBits = vec2u(getAffineAxisBits(0u, pixel), getAffineAxisBits(1u, pixel));
  let horizontal = getAxisEnvelope(0u, pixel, pointBits.x);
  let vertical = getAxisEnvelope(1u, pixel, pointBits.y);
  if (!(isNormalOrZero(horizontal.x) && isNormalOrZero(vertical.x))) {
    atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
    return;
  }
  let lower = bitcast<vec2f>(vec2u(horizontal.x, vertical.x));
  let upper = bitcast<vec2f>(vec2u(horizontal.y, vertical.y));
  let exactPoint = all(lower == upper);
  let point = bitcast<vec2f>(pointBits);

  var cursor = 1u;
  var unresolved = false;
  // Each pass consumes a node or advances into its left child. Every node can be visited once.
  for (var visits = 0u; visits < BVH_NODE_COUNT && cursor != 0u; visits++) {
    let word = 2u * (cursor - 1u);
    let minimum = vec2f(nodeMinima[nodeMinimaOffset + word], nodeMinima[nodeMinimaOffset + word + 1u]);
    let maximum = vec2f(nodeMaxima[nodeMaximaOffset + word], nodeMaxima[nodeMaximaOffset + word + 1u]);
    if (all(upper >= minimum) && all(lower <= maximum)) {
      if (cursor < LEAF_CAPACITY) {
        cursor *= 2u;
        continue;
      }
      let triangleRow = leafIds[leafIdsOffset + cursor - LEAF_CAPACITY];
      if (triangleRow < TRIANGLE_CAPACITY) {
        let location = locateInTriangle(point, pixel, exactPoint, triangleRow);
        if (location.code == INSIDE_TRIANGLE) {
          storeCandidate(index, location.candidateKey, location.weights);
          return;
        }
        unresolved = unresolved || location.code == UNRESOLVED_TRIANGLE;
      }
    }
    cursor = nextBVHSubtree(cursor);
  }
  if (unresolved || cursor != 0u) {
    atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
  }`;

const SHADE_CELL_WGSL = /* wgsl */ `
  let word = candidatesOffset + index * 4u;
  let candidateKey = candidates[word];
  if (candidateKey == MISSING_TRIANGLE) {
    outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  if ((candidateKey & EXACT_VERTEX_BIT) != 0u) {
    let pointRow = candidateKey & ~EXACT_VERTEX_BIT;
    outValues[outValuesOffset + index] = sourceValues[sourceValuesOffset + pointRow];
    validity[validityOffset + index] = 1u;
    return;
  }
  let rows = readTriangle(candidateKey);
  let sourceWords = vec3u(sourceValues[sourceValuesOffset + rows.x],
    sourceValues[sourceValuesOffset + rows.y], sourceValues[sourceValuesOffset + rows.z]);
  let weights = bitcast<vec3f>(vec3u(candidates[word + 1u], candidates[word + 2u], candidates[word + 3u]));
  let participatingWords = select(vec3u(0u), sourceWords, weights > vec3f(0.0));
  let participating = bitcast<vec3f>(participatingWords);
  let magnitudes = abs(participating);
  let largest = max(magnitudes.x, max(magnitudes.y, magnitudes.z));
  var interpolated = 0.0;
  if (largest <= bitcast<f32>(0x7e800000u)) {
    // Even three terms at 2^126 can be added without overflowing float32.
    interpolated = dot(weights, participating);
  } else {
    // Withhold a mixed-range result if normalizing would flush a participating height.
    let minimum = largest * bitcast<f32>(0x00800000u);
    let nonzero = (participatingWords & vec3u(0x7fffffffu)) != vec3u(0u);
    let tooSmall = magnitudes < vec3f(minimum);
    if ((nonzero.x && tooSmall.x) || (nonzero.y && tooSmall.y) || (nonzero.z && tooSmall.z)) {
      atomicAdd(&frameState[frameStateOffset + UNRESOLVED_COUNT], 1u);
      outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
      validity[validityOffset + index] = 0u;
      return;
    }
    // A convex combination stays in [-largest, largest]. Scale to leave rounding headroom.
    let normalized = (participating * 0.25) / (largest * 0.25);
    interpolated = clamp(dot(weights, normalized), -1.0, 1.0) * largest;
  }
  outValues[outValuesOffset + index] = bitcast<u32>(interpolated);
  validity[validityOffset + index] = 1u;`;

type TinGridNodeProps = {
  id: string;
  grid: RasterGridAffine;
  cellCount: number;
  leafCapacity: number;
  triangles: GraphDataView<'uint32x3'>;
  sourceStatus: GPUDelaunayTessellationOutput['status'];
  positions: GraphDataView<'float32x2'>;
  values: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  output: GPUTINGridOutput;
};

/** @internal Declares bounded tree construction, point location, interpolation and publication. */
export function createTinGridNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: TinGridNodeProps
): readonly GPUCommandNode<Parameters>[] {
  const {id, grid, cellCount, leafCapacity, triangles, sourceStatus, positions, values, output} =
    props;
  const triangleCapacity = triangles.length;
  const internalId = `${id}-internal`;
  const frameState = createTransientView(
    graph,
    `${internalId}-frame-state`,
    'uint32',
    TIN_GRID_FRAME_WORD_COUNT
  );
  const stateRead = getWGSLKernelBinding('frameState', frameState, 'read');
  const stateWrite = getWGSLKernelBinding('frameState', frameState, 'read_write');
  const stateAtomic = getWGSLKernelBinding('frameState', frameState, 'atomic');
  // The shared raster sampler preserves affine words and cancellation residuals in integer bits.
  const parameters: WGSLKernelBinding = {
    name: 'parameters',
    view: props.parameters,
    type: 'u32',
    access: 'read'
  };
  const gridConstants = {
    WIDTH: grid.width,
    PIXEL_SHIFT: grid.pixelInterpretation === 'area' ? 0.5 : 0
  };
  const positionBinding: WGSLKernelBinding = {
    name: 'positions',
    view: positions,
    type: 'u32',
    access: 'read'
  };
  const triangleBinding = getWGSLKernelBinding('triangles', triangles, 'read');
  const valueBinding: WGSLKernelBinding = {
    name: 'sourceValues',
    view: values,
    type: 'u32',
    access: 'read'
  };
  const resultBindings: WGSLKernelBinding[] = [
    {name: 'outValues', view: output.values, type: 'u32', access: 'read_write'},
    getWGSLKernelBinding('validity', output.validity, 'read_write')
  ];
  const kernel = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${variant}`,
      operation: TIN_GRID_OPERATION,
      variant,
      ...options
    });
  const getStatusBindings = (fields: readonly (keyof typeof sourceStatus)[]) =>
    fields.flatMap(name => {
      const view = sourceStatus[name];
      return view ? [getWGSLKernelBinding(name, view, 'read')] : [];
    });
  const additionalEvidence = getStatusBindings(TIN_GRID_ADDITIONAL_STATUS_FIELDS);
  const nodes = [
    kernel('initialize', {
      bindings: [stateWrite, parameters, ...getStatusBindings(TIN_GRID_INITIAL_STATUS_FIELDS)],
      invocationCount: 1,
      declarations: `${STATE_WGSL}
const TRIANGLE_CAPACITY: u32 = ${triangleCapacity}u;
${EXACT_ORIENTATION_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}`,
      body: `let live = count[countOffset];
  let incomplete = live > TRIANGLE_CAPACITY || live != requiredCount[requiredCountOffset] ||
    overflow[overflowOffset] != 0u
    ${sourceStatus.invalidCount ? '|| invalidCount[invalidCountOffset] != 0u' : ''}
    ${sourceStatus.converged ? '|| converged[convergedOffset] != 1u' : ''}
    ${sourceStatus.iterationLimitReached ? '|| iterationLimitReached[iterationLimitReachedOffset] != 0u' : ''};
  let validGrid = isNormalOrZero(parameters[parametersOffset]) &&
    isNormalOrZero(parameters[parametersOffset + 1u]) && hasInvertiblePackedAxes();
  frameState[frameStateOffset + LIVE_COUNT] = min(live, TRIANGLE_CAPACITY);
  frameState[frameStateOffset + INPUT_INCOMPLETE] = select(0u, 1u, incomplete);
  frameState[frameStateOffset + GRID_INVALID] = select(0u, 1u, !validGrid);
  frameState[frameStateOffset + INVALID_COUNT] = ${leafCapacity ? '0u' : 'min(live, TRIANGLE_CAPACITY)'};
  frameState[frameStateOffset + UNRESOLVED_COUNT] = 0u;`
    })
  ];
  if (additionalEvidence.length > 0) {
    nodes.push(
      kernel('check-source-status', {
        bindings: [stateWrite, ...additionalEvidence],
        invocationCount: 1,
        declarations: STATE_WGSL,
        body: `if (${additionalEvidence
          .map(({name}) => `${name}[${name}Offset] != ${name === 'complete' ? '1u' : '0u'}`)
          .join(' || ')}) {
    frameState[frameStateOffset + INPUT_INCOMPLETE] = 1u;
  }`
      })
    );
  }

  if (leafCapacity > 0) {
    const minima = createTransientView(
      graph,
      `${internalId}-triangle-minima`,
      'float32x2',
      triangleCapacity
    );
    const maxima = createTransientView(
      graph,
      `${internalId}-triangle-maxima`,
      'float32x2',
      triangleCapacity
    );
    const candidates = createTransientView(
      graph,
      `${internalId}-cell-candidates`,
      'uint32x4',
      cellCount
    );
    nodes.push(
      kernel('triangle-bounds', {
        bindings: [
          stateAtomic,
          positionBinding,
          triangleBinding,
          valueBinding,
          getWGSLKernelBinding('minima', minima, 'read_write'),
          getWGSLKernelBinding('maxima', maxima, 'read_write')
        ],
        invocationCount: triangleCapacity,
        declarations: `${STATE_WGSL}
const POINT_COUNT: u32 = ${positions.length}u;
${READ_POSITION_WGSL}
${READ_TRIANGLE_WGSL}
${NORMAL_COORDINATES_WGSL}
${IS_FINITE_VALUE_BITS_WGSL}
${TRIANGLE_AREA_WGSL}
${TRIANGLE_BOUNDS_WGSL}`,
        body: `if (index >= atomicLoad(&frameState[frameStateOffset + LIVE_COUNT]) ||
      atomicLoad(&frameState[frameStateOffset + INPUT_INCOMPLETE]) != 0u) {
    skipBounds(index);
    return;
  }
  if (!indexTriangle(index)) {
    skipBounds(index);
    atomicAdd(&frameState[frameStateOffset + INVALID_COUNT], 1u);
  }`
      })
    );
    const {bvh, nodes: hierarchyNodes} = getSegmentBVHNodes(graph, {
      id: internalId,
      operation: TIN_GRID_OPERATION,
      minima,
      maxima,
      leafCapacity,
      spatialSort: true
    });
    nodes.push(
      ...hierarchyNodes,
      kernel('locate-cells', {
        bindings: [
          stateAtomic,
          parameters,
          positionBinding,
          triangleBinding,
          getWGSLKernelBinding('nodeMinima', bvh.nodeMinima, 'read'),
          getWGSLKernelBinding('nodeMaxima', bvh.nodeMaxima, 'read'),
          getWGSLKernelBinding('leafIds', bvh.leafIds, 'read'),
          getWGSLKernelBinding('candidates', candidates, 'read_write')
        ],
        invocationCount: cellCount,
        constants: gridConstants,
        declarations: `${STATE_WGSL}
const LEAF_CAPACITY: u32 = ${leafCapacity}u;
const BVH_NODE_COUNT: u32 = ${bvh.nodeCount}u;
const TRIANGLE_CAPACITY: u32 = ${triangleCapacity}u;
${TRIANGLE_AREA_WGSL}
${READ_POSITION_WGSL}
${READ_TRIANGLE_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}
${CANDIDATE_KEYS_WGSL}
${CELL_ENVELOPE_WGSL}
${TIN_GRID_AFFINE_EDGE_WGSL}
${NEXT_BVH_SUBTREE_WGSL}
${CELL_CANDIDATE_WGSL}`,
        body: LOCATE_CELL_WGSL
      }),
      kernel('interpolate', {
        bindings: [
          stateAtomic,
          triangleBinding,
          valueBinding,
          getWGSLKernelBinding('candidates', candidates, 'read'),
          ...resultBindings
        ],
        invocationCount: cellCount,
        declarations: `${STATE_WGSL}${GET_NAN_WGSL}${READ_TRIANGLE_WGSL}${CANDIDATE_KEYS_WGSL}`,
        body: SHADE_CELL_WGSL
      })
    );
  } else {
    nodes.push(
      kernel('empty-band', {
        bindings: resultBindings,
        invocationCount: cellCount,
        declarations: GET_NAN_WGSL,
        body: `outValues[outValuesOffset + index] = bitcast<u32>(getNaN());
  validity[validityOffset + index] = 0u;`
      })
    );
  }
  nodes.push(
    kernel('publish-status', {
      bindings: [
        stateRead,
        ...Object.entries(output.status).map(([name, view]) =>
          getWGSLKernelBinding(name, view, 'read_write')
        )
      ],
      invocationCount: 1,
      declarations: STATE_WGSL,
      body: `let sourceIncomplete = frameState[frameStateOffset + INPUT_INCOMPLETE];
  let invalidGrid = frameState[frameStateOffset + GRID_INVALID] != 0u;
  let rejected = select(frameState[frameStateOffset + INVALID_COUNT], 0u, sourceIncomplete != 0u);
  let unresolved = select(frameState[frameStateOffset + UNRESOLVED_COUNT], ${cellCount}u, invalidGrid);
  inputIncomplete[inputIncompleteOffset] = sourceIncomplete;
  invalidCount[invalidCountOffset] = rejected;
  unresolvedCount[unresolvedCountOffset] = unresolved;
  complete[completeOffset] = select(0u, 1u,
    sourceIncomplete == 0u && rejected == 0u && unresolved == 0u);`
    })
  );
  return nodes;
}
