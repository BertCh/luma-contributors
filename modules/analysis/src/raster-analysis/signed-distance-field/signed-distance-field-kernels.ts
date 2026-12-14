// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUBVH} from '@luma.gl/graph/gpu-spatial-index';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getOffsetRangeSearchSource} from '../polygon-rasterization/polygon-rasterization-parameters';
import type {GPUSignedDistanceFieldProps} from './gpu-signed-distance-field';
import {SIGNED_DISTANCE_RASTER_WGSL} from './signed-distance-field-affine-wgsl';
import {
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE,
  GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT
} from './signed-distance-field-parameters';

const OPERATION = 'GPUSignedDistanceField';

// The magnitude range keeps both orientation products and BVH bounds finite.
const COORDINATE_WGSL = /* wgsl */ `
const COORDINATE_LIMIT: f32 = ${GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE}.0;
const UNBOUNDED_DISTANCE: f32 = 4.0 * COORDINATE_LIMIT;
fn isSupportedCoordinate(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= 0x00800000u && magnitude <= bitcast<u32>(COORDINATE_LIMIT));
}
fn isSupportedPosition(words: vec2u) -> bool {
  return isSupportedCoordinate(words.x) && isSupportedCoordinate(words.y);
}`;

const GEOMETRY_WGSL = /* wgsl */ `
fn getVertexBits(vertex: u32) -> vec2u {
  let offset = positionsOffset + vertex * 2u;
  return vec2u(positions[offset], positions[offset + 1u]);
}
fn getVertex(vertex: u32) -> vec2f {
  return bitcast<vec2f>(getVertexBits(vertex));
}`;

const STATE_WGSL = /* wgsl */ `
const INPUT_INVALID: u32 = 0u;
const SAMPLE_UNRESOLVED: u32 = 1u;
`;

const QUERY_WGSL = /* wgsl */ `
${COORDINATE_WGSL}
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${GEOMETRY_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}
override LEAF_CAPACITY: u32;
override VERTEX_COUNT: u32;
const ROOT: u32 = 1u;
const MAXIMUM_TREE_DEPTH: u32 = ${1 + Math.log2(GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT)}u;
struct EdgeBounds {
  minimum: vec2f,
  maximum: vec2f,
}
struct Sample {
  distance: f32,
  valid: bool,
}
struct Parity {
  inside: bool,
  valid: bool,
}

fn getEdgeBounds(node: u32) -> EdgeBounds {
  let offset = 2u * (node - 1u);
  return EdgeBounds(
    vec2f(nodeMinima[nodeMinimaOffset + offset], nodeMinima[nodeMinimaOffset + offset + 1u]),
    vec2f(nodeMaxima[nodeMaximaOffset + offset], nodeMaxima[nodeMaximaOffset + offset + 1u])
  );
}

fn getNextVertex(vertex: u32) -> u32 {
  return edgeLinks[edgeLinksOffset + 2u * vertex];
}
fn getRingStart(vertex: u32) -> u32 {
  return edgeLinks[edgeLinksOffset + 2u * vertex + 1u];
}

// Infinity-norm distance to the box is a lower bound on Euclidean distance to an edge.
fn getDistanceLowerBound(point: vec2f, bounds: EdgeBounds) -> f32 {
  if (any(bounds.minimum > bounds.maximum)) { return 2.0 * UNBOUNDED_DISTANCE; }
  let gap = max(bounds.minimum - point, point - bounds.maximum);
  return max(gap.x, gap.y);
}

fn getSegmentDistance(point: vec2f, start: vec2f, end: vec2f) -> f32 {
  let direction = getPlanarDistanceVector(end, start);
  let fromStart = getPlanarDistanceVector(point, start);
  if (dotPlanarDistanceVectors(fromStart, direction).significand <= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromStart));
  }
  let fromEnd = getPlanarDistanceVector(point, end);
  if (dotPlanarDistanceVectors(fromEnd, direction).significand >= 0.0) {
    return convertPlanarDistanceValue(getPlanarDistanceVectorLength(fromEnd));
  }

  let first = multiplyPlanarDistanceValues(fromStart.x, direction.y);
  let second = multiplyPlanarDistanceValues(fromStart.y, direction.x);
  var cross = addPlanarDistanceValues(first, negatePlanarDistanceValue(second));
  // The error is on the scale of the products before subtraction. Recover the exact
  // determinant when like-signed terms lose at least three exponent steps to cancellation.
  let cancellation = first.significand != 0.0 && second.significand != 0.0 &&
    (first.significand > 0.0) == (second.significand > 0.0) &&
    cross.exponent < max(first.exponent, second.exponent) - 2;
  if (cancellation || cross.significand == 0.0) {
    let determinant = orientExactDeterminant(start, end, point);
    if (!isFiniteBits(determinant)) { return 0.0; }
    cross = getPlanarDistanceValue(determinant, 0);
  }
  let directionLength = getPlanarDistanceVectorLength(direction);
  let distance = getPlanarDistanceValue(abs(cross.significand) / directionLength.significand,
    cross.exponent - directionLength.exponent);
  return convertPlanarDistanceValue(distance);
}

fn getDistanceMagnitude(point: vec2f, maximumDistance: f32) -> Sample {
  var nearest = maximumDistance;
  var upperBound = nearest;
  var uncertified = false;
  // At most one deferred sibling per level, plus the active node.
  var stack: array<u32, MAXIMUM_TREE_DEPTH>;
  stack[0] = ROOT;
  var pending = 1u;
  let nodeCount = 2u * LEAF_CAPACITY - 1u;
  for (var visited = 0u; visited < nodeCount && pending > 0u; visited++) {
    pending--;
    let node = stack[pending];
    let bounds = getEdgeBounds(node);
    if (getDistanceLowerBound(point, bounds) > upperBound) { continue; }
    if (node < LEAF_CAPACITY) {
      let left = 2u * node;
      let right = left + 1u;
      let leftFirst = getDistanceLowerBound(point, getEdgeBounds(left)) <=
        getDistanceLowerBound(point, getEdgeBounds(right));
      stack[pending] = select(left, right, leftFirst);
      stack[pending + 1u] = select(right, left, leftFirst);
      pending += 2u;
      continue;
    }
    let vertex = node - LEAF_CAPACITY;
    let start = getVertex(vertex);
    let end = getVertex(getNextVertex(vertex));
    if (all(point >= bounds.minimum) && all(point <= bounds.maximum) &&
        orientSign(start, end, point) == 0) {
      return Sample(0.0, true);
    }
    let distance = getSegmentDistance(point, start, end);
    if (distance == 0.0) {
      // The certified boundary case returned above.
      uncertified = true;
    } else if (distance < nearest) {
      nearest = distance;
      let scale = max(max(abs(point), abs(start)), abs(end));
      let slack = max(scale.x, scale.y) * 0.000003814697265625;
      upperBound = min(upperBound, nearest + slack);
    }
  }
  return Sample(nearest, pending == 0u && !uncertified);
}

// The public GPUBVH stores a complete binary tree with contiguous, source-order leaves.
fn skipSubtree(node: u32) -> u32 {
  let sibling = (node >> countTrailingZeros(~node)) + 1u;
  return select(sibling, 0u, sibling == ROOT);
}

fn getRightSubtreeParity(node: u32, ordinate: f32) -> bool {
  let levelWidth = 1u << (31u - countLeadingZeros(node));
  let leafSpan = LEAF_CAPACITY / levelWidth;
  let first = (node - levelWidth) * leafSpan;
  let last = min(first + leafSpan, VERTEX_COUNT) - 1u;
  let firstRingStart = getRingStart(first);
  let lastRingStart = getRingStart(last);
  let afterLast = getNextVertex(last);
  if (first == firstRingStart && afterLast == lastRingStart) { return false; }
  // To the right of the point, the ray crosses an edge iff its endpoints straddle the row.
  // Interior vertices cancel in pairs, so only the two partial chains can toggle parity.
  var parity = (getVertex(first).y > ordinate) != (getVertex(afterLast).y > ordinate);
  if (firstRingStart != lastRingStart) {
    parity = parity != ((getVertex(firstRingStart).y > ordinate) !=
      (getVertex(lastRingStart).y > ordinate));
  }
  return parity;
}

fn getParity(point: vec2f) -> Parity {
  var inside = false;
  var node = ROOT;
  let nodeCount = 2u * LEAF_CAPACITY - 1u;
  for (var visited = 0u; visited < nodeCount && node != 0u; visited++) {
    let bounds = getEdgeBounds(node);
    let afterSubtree = skipSubtree(node);
    let mayCross = point.y >= bounds.minimum.y && point.y < bounds.maximum.y &&
      point.x <= bounds.maximum.x && bounds.minimum.x <= bounds.maximum.x;
    if (mayCross) {
      if (point.x < bounds.minimum.x) {
        inside = inside != getRightSubtreeParity(node, point.y);
      } else if (node < LEAF_CAPACITY) {
        node *= 2u;
        continue;
      } else {
        let vertex = node - LEAF_CAPACITY;
        let start = getVertex(vertex);
        let end = getVertex(getNextVertex(vertex));
        let orientation = orientSign(start, end, point);
        if (orientation == 2) { return Parity(false, false); }
        if ((end.y > start.y && orientation > 0) || (end.y < start.y && orientation < 0)) {
          inside = !inside;
        }
      }
    }
    node = afterSubtree;
  }
  return Parity(inside, node == 0u);
}

fn getSignedDistance(point: vec2f, maximumDistance: f32) -> Sample {
  let magnitude = getDistanceMagnitude(point, maximumDistance);
  if (!magnitude.valid || magnitude.distance == 0.0) { return magnitude; }
  let parity = getParity(point);
  return Sample(select(magnitude.distance, -magnitude.distance, parity.inside), parity.valid);
}`;

/** Declares the fixed-pass edge hierarchy and per-cell query. @internal */
export function createSignedDistanceFieldNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Pick<
    GPUSignedDistanceFieldProps,
    'positions' | 'ringOffsets' | 'parameters' | 'output'
  > & {
    id: string;
    width: number;
    height: number;
    cellCount: number;
    pixelShift: number;
    leafCapacity: number;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    cellCount,
    pixelShift,
    leafCapacity,
    positions,
    ringOffsets,
    parameters,
    output
  } = props;
  const vertexCount = positions.length;
  const ringCount = ringOffsets.length - 1;
  const sampleConstants = {WIDTH: width, PIXEL_SHIFT: pixelShift};
  const state = createTransientView(graph, `${id}-frame-state`, 'uint32', 2);
  const createNode = (props: Omit<WGSLKernelProps<Parameters>, 'operation'>) =>
    createWGSLKernelNode(graph, {...props, operation: OPERATION});
  const parameterBinding: WGSLKernelBinding = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  };
  const ringBinding: WGSLKernelBinding = {
    name: 'ringOffsets',
    view: ringOffsets,
    type: 'u32',
    access: 'read'
  };
  const positionBinding: WGSLKernelBinding = {
    name: 'positions',
    view: positions,
    type: 'u32',
    access: 'read'
  };
  const atomicStateBinding: WGSLKernelBinding = {
    name: 'frameState',
    view: state,
    type: 'atomic<u32>',
    access: 'read_write'
  };
  const resultBindings: WGSLKernelBinding[] = [
    {name: 'distances', view: output.distances, type: 'f32', access: 'read_write'},
    {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
  ];
  const noData = `var missingBits = 0x7fc00000u;
  distances[distancesOffset + index] = bitcast<f32>(missingBits);
  validity[validityOffset + index] = 0u;`;

  const nodes = [
    createNode({
      id: `${id}-init`,
      variant: 'initialize',
      bindings: [
        parameterBinding,
        ringBinding,
        {name: 'frameState', view: state, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      constants: {...sampleConstants, HEIGHT: height},
      declarations: `override HEIGHT: u32;
${STATE_WGSL}
${COORDINATE_WGSL}
${EXACT_ORIENTATION_WGSL}
${SIGNED_DISTANCE_RASTER_WGSL}`,
      body: `let band = parameters[parametersOffset + 7u];
  let gridValid = hasInvertiblePackedAxes() &&
    isSupportedPosition(getSamplePositionBits(0u, 0u)) &&
    isSupportedPosition(getSamplePositionBits(WIDTH - 1u, 0u)) &&
    isSupportedPosition(getSamplePositionBits(0u, HEIGHT - 1u)) &&
    isSupportedPosition(getSamplePositionBits(WIDTH - 1u, HEIGHT - 1u));
  // Validate raw words before a floating-point operation can flush a subnormal.
  let bandValid = (band & 0x7fffffffu) == 0u || (band >= 0x00800000u && band <= 0x7f800000u);
  let offsetsValid = ringOffsets[ringOffsetsOffset] == 0u &&
    ringOffsets[ringOffsetsOffset + ${ringCount}u] == ${vertexCount}u;
  frameState[frameStateOffset + INPUT_INVALID] = select(1u, 0u, gridValid && bandValid && offsetsValid);
  frameState[frameStateOffset + SAMPLE_UNRESOLVED] = 0u;`
    })
  ];

  if (vertexCount === 0) {
    nodes.push(
      createNode({
        id: `${id}-empty`,
        variant: 'empty',
        bindings: resultBindings,
        invocationCount: cellCount,
        body: noData
      })
    );
  } else {
    const edgeLinks = createTransientView(graph, `${id}-edge-links`, 'uint32x2', vertexCount);
    const minima = createTransientView(graph, `${id}-edge-minima`, 'float32x2', vertexCount);
    const maxima = createTransientView(graph, `${id}-edge-maxima`, 'float32x2', vertexCount);
    nodes.push(
      createNode({
        id: `${id}-edge-bounds`,
        variant: 'edge-bounds',
        bindings: [
          positionBinding,
          ringBinding,
          atomicStateBinding,
          {name: 'edgeLinks', view: edgeLinks, type: 'u32', access: 'read_write'},
          {name: 'minima', view: minima, type: 'f32', access: 'read_write'},
          {name: 'maxima', view: maxima, type: 'f32', access: 'read_write'}
        ],
        invocationCount: vertexCount,
        declarations: `${STATE_WGSL}
${COORDINATE_WGSL}
${GEOMETRY_WGSL}
${getOffsetRangeSearchSource('getRing', 'ringOffsets', ringCount)}`,
        body: `// Check each offset pair once, independently of the vertex-to-ring search.
  if (index < ${ringCount}u) {
    let first = ringOffsets[ringOffsetsOffset + index];
    let limit = ringOffsets[ringOffsetsOffset + index + 1u];
    if (first > limit || limit > ${vertexCount}u || limit - first < 3u) {
      atomicStore(&frameState[frameStateOffset + INPUT_INVALID], 1u);
    }
  }
  var next = index;
  var ringStart = index;
  let ring = getRing(index);
  if (ring != 0xffffffffu) {
    let first = ringOffsets[ringOffsetsOffset + ring];
    let limit = ringOffsets[ringOffsetsOffset + ring + 1u];
    if (first <= index && index < limit && limit <= ${vertexCount}u) {
      next = select(index + 1u, first, index + 1u == limit);
      ringStart = first;
    }
  }
  let startBits = getVertexBits(index);
  let endBits = getVertexBits(next);
  var minimum = vec2f(COORDINATE_LIMIT);
  var maximum = -minimum;
  if (isSupportedPosition(startBits) && isSupportedPosition(endBits)) {
    let start = bitcast<vec2f>(startBits);
    let end = bitcast<vec2f>(endBits);
    minimum = min(start, end);
    maximum = max(start, end);
  } else {
    atomicStore(&frameState[frameStateOffset + INPUT_INVALID], 1u);
  }
  let element = index * 2u;
  minima[minimaOffset + element] = minimum.x;
  minima[minimaOffset + element + 1u] = minimum.y;
  maxima[maximaOffset + element] = maximum.x;
  maxima[maximaOffset + element + 1u] = maximum.y;
  edgeLinks[edgeLinksOffset + element] = next;
  edgeLinks[edgeLinksOffset + element + 1u] = ringStart;`
      })
    );

    const nodeCount = 2 * leafCapacity - 1;
    const bvh = new GPUBVH({
      id: `${id}-bvh`,
      minima,
      maxima,
      leafCapacity,
      nodeMinima: createTransientView(graph, `${id}-node-minima`, 'float32x2', nodeCount),
      nodeMaxima: createTransientView(graph, `${id}-node-maxima`, 'float32x2', nodeCount),
      nodeChildren: createTransientView(graph, `${id}-node-children`, 'uint32x2', nodeCount),
      leafIds: createTransientView(graph, `${id}-leaf-ids`, 'uint32', leafCapacity),
      count: createTransientView(graph, `${id}-bvh-count`, 'uint32', 1),
      overflow: createTransientView(graph, `${id}-bvh-overflow`, 'uint32', 1)
    });
    nodes.push(...bvh.getCommandNodes(graph));
    nodes.push(
      createNode({
        id: `${id}-sample`,
        variant: 'sample',
        bindings: [
          parameterBinding,
          positionBinding,
          atomicStateBinding,
          {name: 'edgeLinks', view: edgeLinks, type: 'u32', access: 'read'},
          {name: 'nodeMinima', view: bvh.nodeMinima, type: 'f32', access: 'read'},
          {name: 'nodeMaxima', view: bvh.nodeMaxima, type: 'f32', access: 'read'},
          ...resultBindings
        ],
        invocationCount: cellCount,
        constants: {...sampleConstants, LEAF_CAPACITY: leafCapacity, VERTEX_COUNT: vertexCount},
        declarations: `${STATE_WGSL}\n${QUERY_WGSL}`,
        body: `if (atomicLoad(&frameState[frameStateOffset + INPUT_INVALID]) != 0u) {
    ${noData}
    return;
  }
  let pointWords = getSamplePositionBits(index % WIDTH, index / WIDTH);
  let band = parameters[parametersOffset + 7u];
  var sample = Sample(0.0, false);
  if (isSupportedPosition(pointWords)) {
    if ((band & 0x7fffffffu) == 0u) {
      sample = Sample(0.0, true);
    } else {
      // Translate +Infinity and cap the band before converting to float.
      let maximumDistance = bitcast<f32>(min(band, bitcast<u32>(UNBOUNDED_DISTANCE)));
      sample = getSignedDistance(bitcast<vec2f>(pointWords), maximumDistance);
    }
  }
  if (!sample.valid) {
    atomicStore(&frameState[frameStateOffset + SAMPLE_UNRESOLVED], 1u);
    ${noData}
    return;
  }
  distances[distancesOffset + index] = select(sample.distance, 0.0, sample.distance == 0.0);
  validity[validityOffset + index] = 1u;`
      })
    );
  }

  nodes.push(
    createNode({
      id: `${id}-publish`,
      variant: 'publish',
      bindings: [
        {name: 'frameState', view: state, type: 'u32', access: 'read'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
      ],
      declarations: STATE_WGSL,
      invocationCount: 1,
      body: `let valid = frameState[frameStateOffset + INPUT_INVALID] == 0u &&
    frameState[frameStateOffset + SAMPLE_UNRESOLVED] == 0u;
  complete[completeOffset] = select(0u, 1u, valid);`
    })
  );
  return nodes;
}
