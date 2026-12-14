// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {createFillNode, createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  GET_NAN_WGSL,
  GUARDED_ATAN2_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUWindingNumberProps, GPUWindingNumberRingInput} from './gpu-winding-number';
import {WINDING_PREDICATES_WGSL} from './winding-number-predicates';
import {
  GPU_WINDING_NUMBER_DEFAULT_THRESHOLD,
  GPU_WINDING_NUMBER_TILE_SIZE
} from './winding-number-parameters';

const OPERATION = 'GPUWindingNumber';

const WINDING_STATE_WGSL = /* wgsl */ `
const INVALID_WINDING_BITS: u32 = 0xffffffffu;
`;

const WINDING_DIRECTIONS_WGSL = /* wgsl */ `
${IS_FINITE_VALUE_WGSL}

fn windingFinite(point: vec3f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y) && isFiniteValue(point.z);
}

fn windingMaximumMagnitude(value: vec3f) -> f32 {
  return max(abs(value.x), max(abs(value.y), abs(value.z)));
}

const WINDING_DIRECTION_SCALE: f32 = 1.8446744073709552e19; // 2^64
const WINDING_DIRECTION_INVERSE_SCALE: f32 = 5.421010862427522e-20; // 2^-64
// Rays are bounded by one per component. This margin covers rounding in the subtractions,
// divisions and up to six determinant products. In the ambiguous band use original coordinates.
const WINDING_DETERMINANT_FILTER: f32 = 1.0e-5;
const WINDING_PI: f32 = 3.141592653589793;

fn windingDownscaleCoordinate(value: f32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = (bits >> 23u) & 0xffu;
  if (exponent > 64u) {
    // Scale the operands before subtracting. An integer exponent change prevents a shader
    // compiler from factoring the scale out of the subtraction and overflowing it.
    return bitcast<f32>(bits - (64u << 23u));
  }
  return value * WINDING_DIRECTION_INVERSE_SCALE;
}

fn windingDownscalePoint(point: vec3f) -> vec3f {
  return vec3f(windingDownscaleCoordinate(point.x),
    windingDownscaleCoordinate(point.y), windingDownscaleCoordinate(point.z));
}

// The angle identities are homogeneous in each ray. Ignore identical coordinates when
// choosing whether to scale, so a large shared origin preserves small orthogonal differences.
fn windingDifference(endpoint: vec3f, origin: vec3f) -> vec4f {
  let operandMagnitude = max(abs(endpoint), abs(origin));
  let needsRebase = (endpoint.x != origin.x && operandMagnitude.x > WINDING_DIRECTION_SCALE) ||
    (endpoint.y != origin.y && operandMagnitude.y > WINDING_DIRECTION_SCALE) ||
    (endpoint.z != origin.z && operandMagnitude.z > WINDING_DIRECTION_SCALE);
  var direction: vec3f;
  var exponent = 0.0;
  if (needsRebase) {
    direction = windingDownscalePoint(endpoint) - windingDownscalePoint(origin);
    exponent = 64.0;
  } else {
    direction = endpoint - origin;
  }
  let magnitude = windingMaximumMagnitude(direction);
  // Keep the reciprocal used by division in the normal float32 range.
  if (magnitude < WINDING_DIRECTION_INVERSE_SCALE) {
    direction *= WINDING_DIRECTION_SCALE;
    exponent -= 64.0;
  }
  return vec4f(direction, exponent);
}

fn windingDirection(difference: vec3f) -> vec3f {
  let conditionedMagnitude = windingMaximumMagnitude(difference);
  if (conditionedMagnitude == 0.0) { return vec3f(0.0); }
  return difference / conditionedMagnitude;
}

`;

const WINDING_TRIANGLE_WGSL = /* wgsl */ `
override POSITION_COUNT: u32;
const WINDING_DENOMINATOR_FILTER: f32 = 1.0e-4;

fn windingProject(point: vec3f, axis: u32) -> vec2f {
  if (axis == 0u) { return point.yz; }
  if (axis == 1u) { return point.zx; }
  return point.xy;
}

fn windingCoplanarAngle(first: vec3f, second: vec3f, third: vec3f, queryPoint: vec3f) -> u32 {
  for (var axis = 0u; axis < 3u; axis++) {
    let firstProjection = windingProject(first, axis);
    let secondProjection = windingProject(second, axis);
    let thirdProjection = windingProject(third, axis);
    let orientation = windingOrientation2D(firstProjection, secondProjection, thirdProjection);
    if (orientation == 0) { continue; }
    let queryProjection = windingProject(queryPoint, axis);
    let onTriangle =
      windingOrientation2D(firstProjection, secondProjection, queryProjection) * orientation >= 0 &&
      windingOrientation2D(secondProjection, thirdProjection, queryProjection) * orientation >= 0 &&
      windingOrientation2D(thirdProjection, firstProjection, queryProjection) * orientation >= 0;
    return select(0u, INVALID_WINDING_BITS, onTriangle);
  }
  // A triangle is degenerate only if all three coordinate projections have zero area.
  return 0u;
}

fn windingNormalizeDeterminant(exact: vec2u, first: vec4f, second: vec4f, third: vec4f) -> f32 {
  let firstBits = bitcast<u32>(windingMaximumMagnitude(first.xyz));
  let secondBits = bitcast<u32>(windingMaximumMagnitude(second.xyz));
  let thirdBits = bitcast<u32>(windingMaximumMagnitude(third.xyz));
  let firstSignificand = bitcast<f32>((firstBits & 0x7fffffu) | 0x3f800000u);
  let secondSignificand = bitcast<f32>((secondBits & 0x7fffffu) | 0x3f800000u);
  let thirdSignificand = bitcast<f32>((thirdBits & 0x7fffffu) | 0x3f800000u);
  let quotient = bitcast<f32>(exact.x) / (firstSignificand * secondSignificand * thirdSignificand);
  let quotientBits = bitcast<u32>(quotient);
  let exponent = i32(exact.y) + WINDING_DETERMINANT_BASE_EXPONENT + windingUnbiasedExponent(quotientBits) -
    (windingUnbiasedExponent(firstBits) + windingUnbiasedExponent(secondBits) +
     windingUnbiasedExponent(thirdBits)) - i32(first.w + second.w + third.w);
  if (exponent < -126) { return 0.0; }
  return bitcast<f32>((quotientBits & 0x807fffffu) | (u32(exponent + 127) << 23u));
}

fn windingOpposedPairDenominator(
  first: vec3f, second: vec3f, third: vec3f,
  firstLength: f32, secondLength: f32, thirdLength: f32
) -> f32 {
  // Group the four terms around the most opposed pair. Rationalize |a||b| + a·b
  // using |a×b|² and |b| - |a| using (b-a)·(a+b), so both retain their small residuals.
  let sum = first + second;
  let product = cross(first, sum);
  let complement = dot(product, product) / (firstLength * secondLength - dot(first, second));
  let lengthDifference = dot(second - first, sum) / (firstLength + secondLength);
  let weightedSum = secondLength * sum - lengthDifference * second;
  return thirdLength * complement + dot(third, weightedSum);
}

fn windingAngleBits(queryPoint: vec3f, triangle: u32) -> u32 {
  let address = trianglesOffset + triangle * 3u;
  let firstRow = triangles[address];
  let secondRow = triangles[address + 1u];
  let thirdRow = triangles[address + 2u];
  if (max(firstRow, max(secondRow, thirdRow)) >= POSITION_COUNT) {
    return INVALID_WINDING_BITS;
  }
  let first = windingPosition(firstRow);
  let second = windingPosition(secondRow);
  let third = windingPosition(thirdRow);
  if (!windingFinite(first) || !windingFinite(second) || !windingFinite(third)) {
    return INVALID_WINDING_BITS;
  }

  if (all(first == second) || all(second == third) || all(third == first)) { return 0u; }

  let firstDifference = windingDifference(first, queryPoint);
  let secondDifference = windingDifference(second, queryPoint);
  let thirdDifference = windingDifference(third, queryPoint);
  let firstRay = windingDirection(firstDifference.xyz);
  let secondRay = windingDirection(secondDifference.xyz);
  let thirdRay = windingDirection(thirdDifference.xyz);
  var determinant = dot(firstRay, cross(secondRay, thirdRay));
  var orientation = sign(determinant);
  if (abs(determinant) <= WINDING_DETERMINANT_FILTER) {
    let exact = windingExactDeterminant(first, second, third, queryPoint);
    if (exact.x == 0u) { return windingCoplanarAngle(first, second, third, queryPoint); }
    if (all(firstRay == vec3f(0.0)) || all(secondRay == vec3f(0.0)) ||
        all(thirdRay == vec3f(0.0))) { return INVALID_WINDING_BITS; }
    orientation = sign(bitcast<f32>(exact.x));
    determinant = windingNormalizeDeterminant(exact, firstDifference, secondDifference, thirdDifference);
  }

  // Van Oosterom and Strackee: atan2 of the signed triple product and the norm/dot sum.
  // This returns the half solid angle, so it uses the same 2*pi normalizer as the ring angle.
  let firstLength = length(firstRay);
  let secondLength = length(secondRay);
  let thirdLength = length(thirdRay);
  let lengthProduct = firstLength * secondLength * thirdLength;
  let firstSecond = dot(firstRay, secondRay) * thirdLength;
  let secondThird = dot(secondRay, thirdRay) * firstLength;
  let thirdFirst = dot(thirdRay, firstRay) * secondLength;
  var denominator = lengthProduct + firstSecond + secondThird + thirdFirst;
  if (abs(denominator) <= WINDING_DENOMINATOR_FILTER * lengthProduct) {
    // Each weighted dot is its pair's cosine multiplied by the same product of lengths.
    if (firstSecond <= min(secondThird, thirdFirst)) {
      denominator = windingOpposedPairDenominator(
        firstRay, secondRay, thirdRay, firstLength, secondLength, thirdLength);
    } else if (secondThird <= thirdFirst) {
      denominator = windingOpposedPairDenominator(
        secondRay, thirdRay, firstRay, secondLength, thirdLength, firstLength);
    } else {
      denominator = windingOpposedPairDenominator(
        thirdRay, firstRay, secondRay, thirdLength, firstLength, secondLength);
    }
  }
  // Preserve the exact side of the plane if the normalized determinant underflows.
  if (determinant == 0.0 && denominator < 0.0) {
    return bitcast<u32>(orientation * WINDING_PI);
  }
  return bitcast<u32>(guardedAtan2(determinant, denominator));
}
`;

const WINDING_EDGE_WGSL = /* wgsl */ `
fn windingAngleBits(queryPoint: vec3f, edge: u32) -> u32 {
  let first = windingPosition(edge);
  let second = windingPosition(successors[successorsOffset + edge]);
  if (!windingFinite(first) || !windingFinite(second)) {
    return INVALID_WINDING_BITS;
  }
  if (all(first == second)) { return 0u; }
  let firstRay = windingDirection(windingDifference(first, queryPoint).xyz).xy;
  let secondRay = windingDirection(windingDifference(second, queryPoint).xyz).xy;
  var determinant = firstRay.x * secondRay.y - firstRay.y * secondRay.x;
  let alignment = dot(firstRay, secondRay);
  if (abs(determinant) <= WINDING_DETERMINANT_FILTER) {
    let orientation = windingOrientation2D(first.xy, second.xy, queryPoint.xy);
    if (orientation == 0) {
      let onSegment = all(queryPoint.xy >= min(first.xy, second.xy)) &&
        all(queryPoint.xy <= max(first.xy, second.xy));
      return select(0u, INVALID_WINDING_BITS, onSegment);
    }
    if (determinant == 0.0 && alignment < 0.0) {
      return bitcast<u32>(f32(orientation) * WINDING_PI);
    }
    determinant = f32(orientation) * abs(determinant);
  }
  return bitcast<u32>(guardedAtan2(determinant, alignment));
}
`;

function getCoordinateLoader(name: 'positions' | 'queries', dimension: 2 | 3): string {
  const functionName = name === 'positions' ? 'windingPosition' : 'windingQuery';
  const lastComponent = dimension === 3 ? `${name}[address + 2u]` : '0.0';
  return /* wgsl */ `
fn ${functionName}(row: u32) -> vec3f {
  let address = ${name}Offset + row * ${dimension}u;
  return vec3f(${name}[address], ${name}[address + 1u], ${lastComponent});
}
`;
}

function getRingPreparation<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUWindingNumberRingInput,
  processedPrimitiveCount: number
) {
  const topologyInvalid = createTransientView(graph, `${id}-ring-topology-invalid`, 'uint32', 1);
  const ringOffsetsBinding = {
    name: 'ringOffsets',
    view: props.ringOffsets,
    type: 'u32',
    access: 'read'
  } as const;
  const nodes = [
    createFillNode(graph, {
      id: `${id}-reset-ring-topology`,
      operation: OPERATION,
      view: topologyInvalid,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-ring-offsets`,
      operation: OPERATION,
      variant: 'validate-ring-offsets',
      invocationCount: props.ringOffsets.length,
      bindings: [
        ringOffsetsBinding,
        {name: 'topologyInvalid', view: topologyInvalid, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `override POSITION_COUNT: u32;
override OFFSET_COUNT: u32;`,
      constants: {POSITION_COUNT: props.positions.length, OFFSET_COUNT: props.ringOffsets.length},
      body: /* wgsl */ `
let start = ringOffsets[ringOffsetsOffset + index];
var valid = start <= POSITION_COUNT;
if (index == 0u) { valid = valid && start == 0u; }
if (index + 1u == OFFSET_COUNT) {
  valid = valid && start == POSITION_COUNT;
} else {
  let end = ringOffsets[ringOffsetsOffset + index + 1u];
  valid = valid && end >= start && end - start >= 3u;
}
if (!valid) { atomicOr(&topologyInvalid[topologyInvalidOffset], 1u); }
`
    })
  ];
  if (processedPrimitiveCount === 0) {
    return {nodes, topologyInvalid, successors: undefined};
  }

  const successors = createTransientView(
    graph,
    `${id}-ring-successors`,
    'uint32',
    processedPrimitiveCount
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-find-ring-successors`,
      operation: OPERATION,
      variant: 'find-ring-successors',
      invocationCount: processedPrimitiveCount,
      bindings: [
        ringOffsetsBinding,
        {name: 'topologyInvalid', view: topologyInvalid, type: 'u32', access: 'read'},
        {name: 'successors', view: successors, type: 'u32', access: 'read_write'}
      ],
      declarations: `override OFFSET_COUNT: u32;
${getBinarySearchWGSL('ringOffsets')}`,
      constants: {OFFSET_COUNT: props.ringOffsets.length},
      body: /* wgsl */ `
if (topologyInvalid[topologyInvalidOffset] != 0u) { return; }
let endOffset = upperBoundRingOffsets(1u, OFFSET_COUNT, index);
let end = ringOffsets[ringOffsetsOffset + endOffset];
let start = ringOffsets[ringOffsetsOffset + endOffset - 1u];
successors[successorsOffset + index] = select(index + 1u, start, index + 1u == end);
`
    })
  );
  return {nodes, topologyInvalid, successors};
}

/** Declares ordered graph nodes for the already validated construction snapshot. @internal */
export function getWindingNumberNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: {
    id: string;
    props: GPUWindingNumberProps;
    primitiveCount: number;
    processedTileCount: number;
  }
): readonly GPUCommandNode<Parameters>[] {
  const {id, props, primitiveCount, processedTileCount} = options;
  const queryCount = props.queries.length;
  const completeTraversal =
    queryCount === 0 ||
    processedTileCount === Math.ceil(primitiveCount / GPU_WINDING_NUMBER_TILE_SIZE);
  const statusNode = createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    variant: 'publish-status',
    invocationCount: 1,
    bindings: [
      {
        name: 'iterationCount',
        view: props.output.status.iterationCount,
        type: 'u32',
        access: 'read_write'
      },
      {name: 'converged', view: props.output.status.converged, type: 'u32', access: 'read_write'},
      {
        name: 'iterationLimitReached',
        view: props.output.status.iterationLimitReached,
        type: 'u32',
        access: 'read_write'
      }
    ],
    declarations: `override PROCESSED_TILE_COUNT: u32;
override COMPLETE_TRAVERSAL: u32;`,
    constants: {
      PROCESSED_TILE_COUNT: processedTileCount,
      COMPLETE_TRAVERSAL: Number(completeTraversal)
    },
    body: /* wgsl */ `
iterationCount[iterationCountOffset] = PROCESSED_TILE_COUNT;
converged[convergedOffset] = COMPLETE_TRAVERSAL;
iterationLimitReached[iterationLimitReachedOffset] = 1u - COMPLETE_TRAVERSAL;
`
  });
  if (queryCount === 0) {
    return [statusNode];
  }

  const processedPrimitiveCount = Math.min(
    primitiveCount,
    processedTileCount * GPU_WINDING_NUMBER_TILE_SIZE
  );
  const ringPreparation =
    props.kind === 'polygon-rings'
      ? getRingPreparation(graph, id, props, processedPrimitiveCount)
      : undefined;
  const accumulator = createTransientView(graph, `${id}-accumulator`, 'uint32', queryCount);
  const dimension = props.kind === 'triangle-mesh' ? 3 : 2;
  const queriesBinding = {
    name: 'queries',
    view: props.queries,
    type: 'f32',
    access: 'read'
  } as const;
  const accumulatorBinding = {name: 'accumulator', view: accumulator, type: 'u32'} as const;
  const initializeBindings: WGSLKernelBinding[] = [
    queriesBinding,
    {...accumulatorBinding, access: 'read_write'}
  ];
  if (ringPreparation) {
    initializeBindings.push({
      name: 'topologyInvalid',
      view: ringPreparation.topologyInvalid,
      type: 'u32',
      access: 'read'
    });
  }
  const initializeNode = createWGSLKernelNode(graph, {
    id: `${id}-initialize`,
    operation: OPERATION,
    variant: 'initialize',
    invocationCount: queryCount,
    bindings: initializeBindings,
    declarations: `${WINDING_STATE_WGSL}${WINDING_DIRECTIONS_WGSL}${getCoordinateLoader('queries', dimension)}`,
    body: /* wgsl */ `
let valid = windingFinite(windingQuery(index))${ringPreparation ? ' && topologyInvalid[topologyInvalidOffset] == 0u' : ''};
accumulator[accumulatorOffset + index] = select(INVALID_WINDING_BITS, 0u, valid);
`
  });

  const tileNodes: GPUCommandNode<Parameters>[] = [];
  const primitiveBinding: WGSLKernelBinding | undefined =
    props.kind === 'triangle-mesh'
      ? {name: 'triangles', view: props.triangles, type: 'u32', access: 'read'}
      : ringPreparation?.successors && {
          name: 'successors',
          view: ringPreparation.successors,
          type: 'u32',
          access: 'read'
        };
  if (primitiveBinding) {
    for (let tile = 0; tile < processedTileCount; tile++) {
      const firstPrimitive = tile * GPU_WINDING_NUMBER_TILE_SIZE;
      tileNodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-tile-${tile}`,
          operation: OPERATION,
          variant: props.kind,
          bindings: [
            queriesBinding,
            {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
            primitiveBinding,
            {...accumulatorBinding, access: 'read_write'}
          ],
          // contract-allow: single-invocation mesh/ring tile evaluates at most GPU_WINDING_NUMBER_TILE_SIZE = 64 primitives for each query.
          invocationCount: queryCount,
          declarations: `${WINDING_STATE_WGSL}
${WINDING_DIRECTIONS_WGSL}
${WINDING_PREDICATES_WGSL}
${GUARDED_ATAN2_WGSL}
${getCoordinateLoader('queries', dimension)}
${getCoordinateLoader('positions', dimension)}
${props.kind === 'triangle-mesh' ? WINDING_TRIANGLE_WGSL : WINDING_EDGE_WGSL}
override FIRST_PRIMITIVE: u32;
override TILE_PRIMITIVE_COUNT: u32;`,
          constants: {
            FIRST_PRIMITIVE: firstPrimitive,
            TILE_PRIMITIVE_COUNT: Math.min(
              GPU_WINDING_NUMBER_TILE_SIZE,
              primitiveCount - firstPrimitive
            ),
            ...(props.kind === 'triangle-mesh' ? {POSITION_COUNT: props.positions.length} : {})
          },
          body: /* wgsl */ `
let address = accumulatorOffset + index;
let previous = accumulator[address];
if (previous == INVALID_WINDING_BITS) { return; }
let queryPoint = windingQuery(index);
var tileAngleSum = 0.0;
for (var tilePrimitive = 0u; tilePrimitive < ${GPU_WINDING_NUMBER_TILE_SIZE}u; tilePrimitive++) {
  if (tilePrimitive >= TILE_PRIMITIVE_COUNT) { break; }
  let angle = bitcast<f32>(windingAngleBits(queryPoint, FIRST_PRIMITIVE + tilePrimitive));
  if (!isFiniteValue(angle)) {
    accumulator[address] = INVALID_WINDING_BITS;
    return;
  }
  tileAngleSum += angle;
}
accumulator[address] = bitcast<u32>(bitcast<f32>(previous) + tileAngleSum);
`
        })
      );
    }
  }
  const publishBindings: WGSLKernelBinding[] = [
    {...accumulatorBinding, access: 'read'},
    {name: 'winding', view: props.output.windingNumber, type: 'f32', access: 'read_write'},
    {name: 'inside', view: props.output.inside, type: 'u32', access: 'read_write'},
    {name: 'validity', view: props.output.validity, type: 'u32', access: 'read_write'}
  ];
  if (props.parameters) {
    publishBindings.push({name: 'settings', view: props.parameters, type: 'f32', access: 'read'});
  }
  const publishNode = createWGSLKernelNode(graph, {
    id: `${id}-publish-queries`,
    operation: OPERATION,
    variant: 'publish-queries',
    invocationCount: queryCount,
    bindings: publishBindings,
    declarations: `${GET_NAN_WGSL}${IS_FINITE_VALUE_WGSL}`,
    body: /* wgsl */ `
let angleSum = bitcast<f32>(accumulator[accumulatorOffset + index]);
let threshold = ${props.parameters ? 'settings[settingsOffset]' : GPU_WINDING_NUMBER_DEFAULT_THRESHOLD};
let valid = isFiniteValue(angleSum) && isFiniteValue(threshold);
var result = getNaN();
var insideFlag = 0u;
if (valid) {
  result = angleSum * 0.15915494309189535;
  insideFlag = u32(result >= threshold);
}
winding[windingOffset + index] = result;
inside[insideOffset + index] = insideFlag;
validity[validityOffset + index] = u32(valid);
`
  });
  return [...(ringPreparation?.nodes ?? []), initializeNode, ...tileNodes, publishNode, statusNode];
}
