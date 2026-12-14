// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {EXACT_ORIENTATION_WGSL} from '../../../analysis-core/kernels/exact-orientation-wgsl';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'addRegressionKrigingRecipe';

/**
 * Certifies a single-predictor affine response from the original sample words.
 * Two eligible rows with distinct predictors define the line. Every included row must lie on it
 * exactly. A NaN OLS residual excludes the row from the count, so the caller compares the count
 * against the successful OLS fit's training count to rule out lost rows.
 * @internal
 */
export function createRegressionKrigingAffineTrendNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: {
    predictors: GraphDataView<'float32'>;
    response: GraphDataView<'float32'>;
    residuals: GraphDataView<'float32'>;
    certifiedCount: GraphDataView<'uint32'>;
  }
) {
  const rowCount = views.response.length;
  const candidates = createTransientView(graph, `${id}-row-scratch`, 'uint32', rowCount);
  const firstRow = createTransientView(graph, `${id}-first-row`, 'uint32', 1);
  const secondRow = createTransientView(graph, `${id}-second-row`, 'uint32', 1);
  const residualBits = {
    name: 'residualBits',
    view: views.residuals,
    type: 'u32',
    access: 'read'
  } as const;
  const predictorBits = {
    name: 'predictorBits',
    view: views.predictors,
    type: 'u32',
    access: 'read'
  } as const;
  const candidateBinding = {
    name: 'candidates',
    view: candidates,
    type: 'u32',
    access: 'read_write'
  } as const;
  const firstBinding = {name: 'firstRow', view: firstRow, type: 'u32', access: 'read'} as const;
  const eligible = '(residualBits[residualBitsOffset + index] & 0x7f800000u) != 0x7f800000u';

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-first-candidates`,
      operation: OPERATION,
      variant: 'first-affine-anchor-candidates',
      invocationCount: rowCount,
      bindings: [residualBits, candidateBinding],
      body: `candidates[candidatesOffset + index] = select(0xffffffffu, index, ${eligible});`
    }),
    ...new GPUReduction({
      id: `${id}-select-first-row`,
      input: candidates,
      output: firstRow,
      operation: 'min'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-second-candidates`,
      operation: OPERATION,
      variant: 'second-affine-anchor-candidates',
      invocationCount: rowCount,
      bindings: [residualBits, predictorBits, firstBinding, candidateBinding],
      declarations: `fn canonicalPredictor(bits: u32) -> u32 {
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`,
      body: `candidates[candidatesOffset + index] = 0xffffffffu;
let anchor = firstRow[firstRowOffset];
if (anchor >= ${rowCount}u || !(${eligible})) { return; }
let firstValue = canonicalPredictor(predictorBits[predictorBitsOffset + anchor]);
let currentValue = canonicalPredictor(predictorBits[predictorBitsOffset + index]);
if (firstValue != currentValue) { candidates[candidatesOffset + index] = index; }`
    }),
    ...new GPUReduction({
      id: `${id}-select-second-row`,
      input: candidates,
      output: secondRow,
      operation: 'min'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-certify-rows`,
      operation: OPERATION,
      variant: 'certify-affine-trend-rows',
      invocationCount: rowCount,
      bindings: [
        residualBits,
        predictorBits,
        {name: 'responseBits', view: views.response, type: 'u32', access: 'read'},
        firstBinding,
        {name: 'secondRow', view: secondRow, type: 'u32', access: 'read'},
        candidateBinding
      ],
      declarations: `${EXACT_ORIENTATION_WGSL}
fn supportedAffineWord(bits: u32) -> bool {
  let magnitude = bits & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude < 0x7f800000u);
}
fn affinePointBits(row: u32) -> vec2u {
  return vec2u(predictorBits[predictorBitsOffset + row], responseBits[responseBitsOffset + row]);
}
fn supportedAffinePoint(point: vec2u) -> bool {
  return supportedAffineWord(point.x) && supportedAffineWord(point.y);
}`,
      body: `candidates[candidatesOffset + index] = 0u;
let firstIndex = firstRow[firstRowOffset];
let secondIndex = secondRow[secondRowOffset];
if (firstIndex >= ${rowCount}u || secondIndex >= ${rowCount}u || !(${eligible})) { return; }
let first = affinePointBits(firstIndex);
let second = affinePointBits(secondIndex);
let point = affinePointBits(index);
if (!supportedAffinePoint(first) || !supportedAffinePoint(second) || !supportedAffinePoint(point)) { return; }
// The shared exact predicate returns 2 if its integer accumulator cannot certify the sign.
let orientation = orientExact(bitcast<vec2f>(first), bitcast<vec2f>(second), bitcast<vec2f>(point));
candidates[candidatesOffset + index] = u32(orientation == 0);`
    }),
    ...new GPUReduction({
      id: `${id}-count-certified-rows`,
      input: candidates,
      output: views.certifiedCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
}
