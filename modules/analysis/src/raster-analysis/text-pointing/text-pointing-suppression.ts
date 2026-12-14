// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {GET_ORDERED_KEY_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TEXT_POINTING_ID} from './text-pointing-parameters';

// Pointing clips coordinates to [0, 2^14]. In units of 2^-448, each scaled endpoint
// product is at most 2^476, and the signed sum of all corner terms fits 16 words.
const IOU_WGSL = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(16)}

fn readBoxWords(row: u32) -> vec4<u32> {
  let start = boxesOffset + 4u * row;
  return vec4u(boxes[start], boxes[start + 1u], boxes[start + 2u], boxes[start + 3u]);
}

fn readBox(row: u32) -> vec4<f32> {
  return bitcast<vec4<f32>>(readBoxWords(row));
}

fn addScaledArea(
  difference: ptr<function, array<u32, 16>>,
  box: vec4<f32>,
  factor: u32,
  factorShift: u32,
  subtract: bool
) {
  let bits = bitcast<vec4u>(box);
  // (right - left) * (bottom - top), evaluated through its four exact corner products.
  for (var corner = 0u; corner < 4u; corner++) {
    let horizontal = corner & 1u;
    let vertical = corner >> 1u;
    let x = bits[2u * horizontal];
    let y = bits[2u * vertical + 1u];
    let product = multiplyUint32Wide(getExactFloat32Significand(x), getExactFloat32Significand(y));
    if ((product.x | product.y) == 0u) { continue; }
    let lower = multiplyUint32Wide(product.y, factor);
    let upper = multiplyUint32Wide(product.x, factor);
    let middle = lower.x + upper.y;
    let magnitude = vec3u(lower.y, middle, upper.x + u32(middle < lower.x));
    let shift = getExactFloat32Shift(x) + getExactFloat32Shift(y) + factorShift;
    addExactShiftedMagnitude(difference, magnitude, shift, subtract != (horizontal != vertical));
  }
}

fn exactIoUExceeds(left: vec4<f32>, right: vec4<f32>, overlap: vec4<f32>, threshold: f32) -> bool {
  let thresholdBits = bitcast<u32>(threshold) & 0x7fffffffu;
  // Correct round-to-nearest-even exceeds threshold iff I / U is above the midpoint
  // between threshold and its successor, or equals it and threshold has an odd low bit.
  // The midpoint is (2 * significand + 1) * 2^(shift - 150), including subnormals.
  let midpointFactor = 2u * getExactFloat32Significand(thresholdBits) + 1u;
  let midpointShift = getExactFloat32Shift(thresholdBits);
  var difference: array<u32, 16>;
  // Compare I - midpoint * (A + B - I). Area products use units of 2^-298,
  // so the unweighted I needs a 150-bit shift into units of 2^-448.
  addScaledArea(&difference, overlap, 1u, 150u, false);
  addScaledArea(&difference, overlap, midpointFactor, midpointShift, false);
  addScaledArea(&difference, left, midpointFactor, midpointShift, true);
  addScaledArea(&difference, right, midpointFactor, midpointShift, true);
  if ((difference[15] & 0x80000000u) != 0u) { return false; }
  var nonzero = 0u;
  for (var word = 0u; word < 16u; word++) { nonzero |= difference[word]; }
  return nonzero != 0u || (thresholdBits & 1u) != 0u;
}

fn scaledArea(box: vec4<f32>) -> f32 {
  // Scale the endpoints exactly before subtracting. The largest area is 2^124.
  let scaled = box * 281474976710656.0;
  let span = scaled.zw - scaled.xy;
  return span.x * span.y;
}

fn boxIoUExceeds(left: vec4<f32>, right: vec4<f32>, threshold: f32) -> bool {
  let overlap = vec4f(max(left.xy, right.xy), min(left.zw, right.zw));
  if (any(overlap.zw <= overlap.xy) || threshold >= 1.0) { return false; }
  let intersection = scaledArea(overlap);
  let unionArea = scaledArea(left) + scaledArea(right) - intersection;
  let approximate = intersection / unionArea;
  // For normal products, three roundings per area and one in the outer-area
  // sum give gamma(3) and gamma(4). Since I <= (A+B)/2, union relative error
  // is bounded by 2*gamma(4) + gamma(3) + one subtraction roundoff. Allow
  // another five unit roundoffs for WGSL division, and one for the midpoint.
  // 32 unit roundoffs in total cover these terms and their products.
  let minimumNormal = 1.1754943508222875e-38;
  // Round the error band up to a normal value when the relative bound could flush.
  let uncertainty = max(minimumNormal, max(approximate, threshold) * 0.0000019073486328125);
  if (intersection >= minimumNormal && approximate >= minimumNormal &&
      abs(approximate - threshold) > uncertainty) {
    return approximate > threshold;
  }
  return exactIoUExceeds(left, right, overlap, threshold);
}
`;

type SuppressionViews = {
  boxes: GraphDataView<'float32x4'>;
  scores: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  selectedRows: GraphDataView<'uint32'>;
  count: GraphDataView<'uint32'>;
  requiredCount: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
};

export function createTextPointingSuppressionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: SuppressionViews
) {
  const {boxes, scores, parameters, selectedRows, count, requiredCount, overflow} = views;
  const capacity = boxes.length;
  const outputCapacity = selectedRows.length;
  const wordsPerRow = Math.ceil(capacity / 32);
  const keys = createContributorTransientView(graph, `${id}-keys`, 'uint32', capacity);
  const rows = createContributorTransientView(graph, `${id}-rows`, 'uint32', capacity);
  const orderKeys = createContributorTransientView(graph, `${id}-order-keys`, 'uint32', capacity);
  const orderedRows = createContributorTransientView(
    graph,
    `${id}-ordered-rows`,
    'uint32',
    capacity
  );
  const matrix = createContributorTransientView(
    graph,
    `${id}-suppressions`,
    'uint32',
    capacity * wordsPerRow
  );

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-score-keys`,
      operation: TEXT_POINTING_ID,
      invocationCount: capacity,
      bindings: [
        binding('scores', scores),
        binding('keys', keys, 'read_write'),
        binding('rows', rows, 'read_write')
      ],
      declarations: GET_ORDERED_KEY_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
let score = scores[scoresOffset + index];
let canonical = select(score, 0.0, (bitcast<u32>(score) & 0x7fffffffu) == 0u);
keys[keysOffset + index] = select(0xffffffffu, ~getOrderedKey(canonical), isFiniteValue(score));
rows[rowsOffset + index] = index;
`
    }),
    ...new GPUSort({
      id: `${id}-score-sort`,
      algorithm: 'bitonic',
      keys,
      values: rows,
      outputKeys: orderKeys,
      outputValues: orderedRows
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-pair-matrix`,
      operation: TEXT_POINTING_ID,
      invocationCount: matrix.length,
      bindings: [
        {...binding('boxes', boxes), type: 'u32'},
        binding('orderKeys', orderKeys),
        binding('orderedRows', orderedRows),
        binding('parameters', parameters),
        binding('matrix', matrix, 'read_write')
      ],
      declarations: IOU_WGSL,
      body: /* wgsl */ `
let rank = index / ${wordsPerRow}u;
let first = (index % ${wordsPerRow}u) * 32u;
var suppressed = 0u;
if (rank < first + 31u && orderKeys[orderKeysOffset + rank] != 0xffffffffu) {
  let left = readBox(orderedRows[orderedRowsOffset + rank]);
  let threshold = parameters[parametersOffset + 3u];
  let end = min(${capacity}u, first + 32u);
  for (var later = max(first, rank + 1u); later < end; later++) {
    if (orderKeys[orderKeysOffset + later] == 0xffffffffu) { break; }
    let right = readBox(orderedRows[orderedRowsOffset + later]);
    if (boxIoUExceeds(left, right, threshold)) { suppressed |= 1u << (later - first); }
  }
}
matrix[matrixOffset + index] = suppressed;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-greedy-suppression`,
      operation: TEXT_POINTING_ID,
      // Pair-mask construction runs in parallel. Only the ordered survivor walk is serial.
      // contract-allow: single-invocation construction caps the walk at GPU_TEXT_POINTING_MAXIMUM_OBJECT_COUNT = 300 ranks and ten mask words per survivor.
      invocationCount: 1,
      bindings: [
        binding('orderKeys', orderKeys),
        binding('matrix', matrix),
        ...(outputCapacity > 0
          ? [
              binding('orderedRows', orderedRows),
              binding('selectedRows', selectedRows, 'read_write')
            ]
          : []),
        binding('count', count, 'read_write'),
        binding('requiredCount', requiredCount, 'read_write'),
        binding('overflow', overflow, 'read_write')
      ],
      body: /* wgsl */ `
var excluded: array<u32, ${wordsPerRow}>;
var required = 0u;
for (var rank = 0u; rank < ${capacity}u; rank++) {
  if (orderKeys[orderKeysOffset + rank] == 0xffffffffu) { break; }
  let word = rank / 32u;
  if ((excluded[word] & (1u << (rank % 32u))) != 0u) { continue; }
  ${
    outputCapacity > 0
      ? `
  if (required < ${outputCapacity}u) {
    let row = orderedRows[orderedRowsOffset + rank];
    selectedRows[selectedRowsOffset + required] = row;
  }
  `
      : ''
  }
  required += 1u;
  for (var maskWord = word; maskWord < ${wordsPerRow}u; maskWord++) {
    excluded[maskWord] |= matrix[matrixOffset + rank * ${wordsPerRow}u + maskWord];
  }
}
count[countOffset] = min(required, ${outputCapacity}u);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = u32(required > ${outputCapacity}u);
`
    })
  ];
}
