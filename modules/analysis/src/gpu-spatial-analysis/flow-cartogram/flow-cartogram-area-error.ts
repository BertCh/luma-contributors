// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

// In units of 2^-149, any finite float32 takes at most 277 bits. Another 20 bits
// cover the maximum feature count. Products use units of 2^-298.
export const FLOW_AREA_TOTAL_WORD_COUNT = 10;
const FLOW_AREA_PRODUCT_WORD_COUNT = 19;
const ROWS_PER_TOTAL_TILE = 32;

const FLOW_AREA_TOTAL_WGSL = /* wgsl */ `
const TOTAL_WORD_COUNT: u32 = ${FLOW_AREA_TOTAL_WORD_COUNT}u;
alias FlowTotal = array<u32, ${FLOW_AREA_TOTAL_WORD_COUNT}>;

fn flowFloatSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, bits >= 0x800000u);
}

fn flowFloatShift(bits: u32) -> u32 {
  return max(bits >> 23u, 1u) - 1u;
}
`;

export function createFlowAreaTotalNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'float32'>,
  total: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  let partials = total;
  let rowCount = values.length;
  for (let level = 0; ; level++) {
    const tileCount = Math.ceil(rowCount / ROWS_PER_TOTAL_TILE);
    const merged =
      tileCount === 1
        ? total
        : createTransientView(
            graph,
            `${id}-partials-${level}`,
            'uint32',
            tileCount * FLOW_AREA_TOTAL_WORD_COUNT
          );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-level-${level}`,
        operation: 'GPUFlowCartogram',
        invocationCount: tileCount,
        bindings: [
          getWGSLKernelBinding('input', level === 0 ? values : partials),
          getWGSLKernelBinding('output', merged, 'read_write')
        ],
        declarations: FLOW_AREA_TOTAL_WGSL,
        body: `var sum: FlowTotal;
let first = index * ${ROWS_PER_TOTAL_TILE}u;
let end = min(first + ${ROWS_PER_TOTAL_TILE}u, ${rowCount}u);
for (var row = first; row < end; row++) {
  ${
    level === 0
      ? `
  let bits = bitcast<u32>(input[inputOffset + row]);
  if (bits >= 0x7f800000u || bits == 0u) { continue; }
  let shift = flowFloatShift(bits);
  let wholeWord = shift / 32u;
  let bit = shift % 32u;
  let significand = flowFloatSignificand(bits);
  var carry = 0u;
  for (var word = wholeWord; word < TOTAL_WORD_COUNT; word++) {
    var addend = 0u;
    if (word == wholeWord) { addend = significand << bit; }
    else if (word == wholeWord + 1u && bit != 0u) { addend = significand >> (32u - bit); }
    else if (carry == 0u) { break; }`
      : `
  var carry = 0u;
  for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
    let addend = input[inputOffset + TOTAL_WORD_COUNT * row + word];`
  }
    let previous = sum[word];
    let partial = previous + addend;
    sum[word] = partial + carry;
    carry = u32(partial < previous || sum[word] < partial);
  }
}
for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
  output[outputOffset + TOTAL_WORD_COUNT * index + word] = sum[word];
}`
      })
    );
    if (tileCount === 1) return nodes;
    rowCount = tileCount;
    partials = merged;
  }
}

/** Exact cross-products of the measured float32 areas and weights, before the final division. */
export const FLOW_AREA_ERROR_WGSL = /* wgsl */ `
${FLOW_AREA_TOTAL_WGSL}
${UINT64_WGSL}
const PRODUCT_WORD_COUNT: u32 = ${FLOW_AREA_PRODUCT_WORD_COUNT}u;
alias FlowProduct = array<u32, ${FLOW_AREA_PRODUCT_WORD_COUNT}>;

fn multiplyFlowTotal(total: FlowTotal, value: f32) -> FlowProduct {
  var result: FlowProduct;
  let bits = bitcast<u32>(value);
  if (value <= 0.0) { return result; }
  let shift = flowFloatShift(bits);
  let wholeWord = shift / 32u;
  let bit = shift % 32u;
  let significand = flowFloatSignificand(bits);
  var carry = 0u;
  var preceding = 0u;
  for (var word = 0u; word <= TOTAL_WORD_COUNT; word++) {
    var partial = vec2u(0u, carry);
    if (word < TOTAL_WORD_COUNT) {
      partial = addUint64(multiplyUint32Wide(total[word], significand), partial);
    }
    result[wholeWord + word] = (partial.y << bit) | preceding;
    carry = partial.x;
    preceding = 0u;
    if (bit != 0u) { preceding = partial.y >> (32u - bit); }
  }
  if (bit != 0u) { result[wholeWord + TOTAL_WORD_COUNT + 1u] = preceding; }
  return result;
}

fn flowMagnitude(first: FlowProduct, second: FlowProduct) -> FlowProduct {
  var firstIsLarger = true;
  for (var next = PRODUCT_WORD_COUNT; next > 0u; next--) {
    let word = next - 1u;
    if (first[word] != second[word]) {
      firstIsLarger = first[word] > second[word];
      break;
    }
  }
  var result: FlowProduct;
  var borrow = 0u;
  for (var word = 0u; word < PRODUCT_WORD_COUNT; word++) {
    let larger = select(second[word], first[word], firstIsLarger);
    let smaller = select(first[word], second[word], firstIsLarger);
    result[word] = larger - smaller - borrow;
    borrow = u32(larger < smaller || (larger == smaller && borrow != 0u));
  }
  return result;
}

fn normalizeFlowProduct(product: FlowProduct) -> vec2f {
  for (var next = PRODUCT_WORD_COUNT; next > 0u; next--) {
    let word = next - 1u;
    let leading = product[word];
    if (leading != 0u) {
      let bit = 31u - countLeadingZeros(leading);
      var significand = f32(leading);
      if (word != 0u) { significand += f32(product[word - 1u]) * 2.3283064365386963e-10; }
      let scale = bitcast<f32>((127u - bit) << 23u);
      return vec2f(significand * scale, f32(32u * word + bit));
    }
  }
  return vec2f(0.0);
}

fn flowRelativeAreaError(area: f32, weight: f32) -> f32 {
  var originalTotal: FlowTotal;
  var weightTotal: FlowTotal;
  for (var word = 0u; word < TOTAL_WORD_COUNT; word++) {
    originalTotal[word] = originalAreaTotal[originalAreaTotalOffset + word];
    weightTotal[word] = targetWeightTotal[targetWeightTotalOffset + word];
  }
  let targetProduct = multiplyFlowTotal(originalTotal, weight);
  let actual = multiplyFlowTotal(weightTotal, area);
  let numerator = normalizeFlowProduct(flowMagnitude(actual, targetProduct));
  if (numerator.x == 0.0) { return 0.0; }
  let denominator = normalizeFlowProduct(targetProduct);
  let ratioBits = bitcast<u32>(numerator.x / denominator.x);
  let exponent = i32(ratioBits >> 23u) + i32(numerator.y - denominator.y);
  if (exponent >= 255) {
    var infinityBits = 0x7f800000u;
    return bitcast<f32>(infinityBits);
  }
  // Keep nonzero evidence observable on devices that flush subnormal float32 results.
  if (exponent <= 0) { return bitcast<f32>(0x00800000u); }
  return bitcast<f32>((u32(exponent) << 23u) | (ratioBits & 0x7fffffu));
}
`;
