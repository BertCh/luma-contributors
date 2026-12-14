// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointHeadroomBits
} from '../../../analysis-core/kernels/fixed-point-accumulator';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'GPUGlobalKriging';
// Screen at the approximate scale of a float32 reduction tree's roundoff.
const NUMERATOR_CANCELLATION_MARGIN = 2 ** -20;
const LOSS_WORD = FIXED_POINT_WORD_COUNT;
const CHECK_REQUESTED_WORD = LOSS_WORD + 1;
const WORKGROUP_SIZE = 64;

export const ORDINARY_NUMERATOR_CERTIFICATE_WGSL = /* wgsl */ `
fn requiresExactZero() -> bool {
  return zeroCertificate[zeroCertificateOffset + ${CHECK_REQUESTED_WORD}u] != 0u;
}
fn hasExactZero() -> bool {
  let base = zeroCertificateOffset;
  return (zeroCertificate[base] | zeroCertificate[base + 1u] |
    zeroCertificate[base + 2u] | zeroCertificate[base + ${LOSS_WORD}u]) == 0u;
}`;

/** Verify suspected cancellation with a signed fixed-point sum whose terms must all fit exactly. */
export function appendOrdinaryNumeratorCheck<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  settings: {
    id: string;
    solution: GraphDataView<'float32'>;
    numerator: GraphDataView<'float32'>;
    denominator: GraphDataView<'float32'>;
    magnitudeSum: GraphDataView<'float32'>;
    toleranceSquared: number;
  }
): GraphDataView<'uint32'> {
  const {id, solution, numerator, denominator, magnitudeSum, toleranceSquared} = settings;
  const headroom = getFixedPointHeadroomBits(solution.length);
  const zeroCertificate = createTransientView(
    graph,
    `${id}-numerator-certificate`,
    'uint32',
    CHECK_REQUESTED_WORD + 1
  );
  const dispatch = createWGSLDispatchGate(graph, {
    id: `${id}-numerator-check-dispatch`,
    operation: OPERATION,
    shapes: [[solution.length, WORKGROUP_SIZE]]
  });
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-screen-numerator`,
      operation: OPERATION,
      variant: 'screen-ordinary-numerator',
      invocationCount: 1,
      bindings: [
        {name: 'numerator', view: numerator, type: 'f32', access: 'read'},
        {name: 'denominator', view: denominator, type: 'f32', access: 'read'},
        {name: 'magnitudeSum', view: magnitudeSum, type: 'f32', access: 'read'},
        {name: 'zeroCertificate', view: zeroCertificate, type: 'u32', access: 'read_write'},
        dispatch.binding
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
let total = numerator[numeratorOffset];
let divisor = denominator[denominatorOffset];
let absoluteSum = magnitudeSum[magnitudeSumOffset];
let cancellationScale = absoluteSum * ${getWGSLFloatLiteral(NUMERATOR_CANCELLATION_MARGIN)};
let needsCheck = isFiniteValue(total) && isFiniteValue(absoluteSum) &&
  isFiniteValue(divisor) && divisor > 0.0 && abs(total) <= cancellationScale &&
  cancellationScale / divisor > sqrt(${getWGSLFloatLiteral(toleranceSquared)});
let base = zeroCertificateOffset;
zeroCertificate[base] = 0u;
zeroCertificate[base + 1u] = 0u;
zeroCertificate[base + 2u] = 0u;
zeroCertificate[base + ${LOSS_WORD}u] = 0u;
zeroCertificate[base + ${CHECK_REQUESTED_WORD}u] = select(0u, 1u, needsCheck);
if (needsCheck) {
  ${dispatch.armWGSL}
} else {
  ${dispatch.disarmWGSL}
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-accumulate-signed-numerator`,
      operation: OPERATION,
      variant: 'accumulate-ordinary-signed-numerator',
      invocationCount: solution.length,
      workgroupSize: WORKGROUP_SIZE,
      ...dispatch.getGate(0),
      bindings: [
        {name: 'solution', view: solution, type: 'f32', access: 'read'},
        {name: 'magnitudeSum', view: magnitudeSum, type: 'f32', access: 'read'},
        {name: 'checkWords', view: zeroCertificate, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: `${FIXED_POINT_WGSL}\n${getFixedPointAtomicAddWGSL('checkWords')}`,
      // The positive magnitude sum bounds each term. Check the float32 significand's least
      // set bit before quantizing so rounded-away terms can never certify a zero sum.
      body: /* wgsl */ `
let value = solution[solutionOffset + index];
let magnitude = bitcast<u32>(value) & 0x7fffffffu;
if (magnitude == 0u) { return; }
let exponentBits = magnitude >> 23u;
let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, exponentBits != 0u);
let lastPlace = select(-149, i32(exponentBits) - 150, exponentBits != 0u);
let unitExponent = getFixedPointUnitExponent(getFixedPointExponentBits(magnitudeSum[magnitudeSumOffset]), ${headroom}u);
if (exponentBits == 255u || lastPlace + i32(countTrailingZeros(significand)) < unitExponent) {
  atomicOr(&checkWords[checkWordsOffset + ${LOSS_WORD}u], 1u);
  return;
}
addFixedPointToCheckWords(0u, quantizeFixedPoint(value, unitExponent));`
    })
  );
  return zeroCertificate;
}
