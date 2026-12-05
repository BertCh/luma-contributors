// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FIXED_POINT_WGSL} from '../../analysis-core/kernels/fixed-point-accumulator';
import {EDGE_TERM_WORDS} from './pose-graph-optimization-kernels';

// Each field adds two 10-bit signed digits per edge. Even 8192 * 2 * 1023
// fits the exact integer range of float32, independently of the reduction tree.
const DIGIT_BITS = 10;
const DIGIT_COUNT = Math.ceil(96 / DIGIT_BITS);
export const POSE_GRAPH_TRIAL_FIELD_COUNT = 2 + DIGIT_COUNT;

export const POSE_GRAPH_LOSS_SCALE_WGSL =
  FIXED_POINT_WGSL +
  /* wgsl */ `
fn lossChangeExponent(row: u32) -> f32 {
  let first = edgeTermsOffset + row * ${EDGE_TERM_WORDS}u;
  return f32(max(getFixedPointExponentBits(edgeTerms[first + 1u]), getFixedPointExponentBits(edgeTerms[first + 2u])));
}
`;

const UNIT_WGSL = /* wgsl */ `
fn lossChangeUnit() -> i32 {
  return getFixedPointUnitExponent(u32(lossScale[lossScaleOffset]), HEADROOM_BITS);
}
`;

export function getPoseGraphLossDigitWGSL(headroomBits: number): string {
  return (
    FIXED_POINT_WGSL +
    `const HEADROOM_BITS: u32 = ${headroomBits}u;\n` +
    UNIT_WGSL +
    /* wgsl */ `
fn signedPoseLossDigit(value: f32, unit: i32, shift: u32) -> f32 {
  let quantized = quantizeFixedPoint(value, unit);
  let negative = value < 0.0;
  let magnitude = select(quantized, negateFixedPoint(quantized), negative);
  let digit = f32(shiftFixedPointRight(magnitude, shift) & ${2 ** DIGIT_BITS - 1}u);
  return select(digit, -digit, negative);
}

fn trialPoseGraphField(row: u32, field: u32) -> f32 {
  let first = edgeTermsOffset + row * ${EDGE_TERM_WORDS}u;
  if (field == 0u) { return edgeTerms[first]; }
  if (field == 1u) { return edgeTerms[first + 3u]; }
  let unit = lossChangeUnit();
  let shift = (field - 2u) * ${DIGIT_BITS}u;
  return signedPoseLossDigit(edgeTerms[first + 1u], unit, shift) +
    signedPoseLossDigit(edgeTerms[first + 2u], unit, shift);
}
`
  );
}

export function getPoseGraphLossSignWGSL(edgeCount: number): string {
  return (
    FIXED_POINT_WGSL +
    /* wgsl */ `
fn hasCertifiedPoseGraphDecrease() -> bool {
  // Each of the two signed words per edge was rounded by at most half a
  // fixed-point unit. Require a negative sum even after adding that error bound.
  var total = vec3u(${edgeCount}u, 0u, 0u);
  ${Array.from(
    {length: DIGIT_COUNT},
    (_, digit) => `{
    let value = i32(terms[termsOffset + ${2 + digit}u]);
    let magnitude = shiftFixedPointLeft(u32(abs(value)), ${digit * DIGIT_BITS}u);
    total = addFixedPoint(total, select(magnitude, negateFixedPoint(magnitude), value < 0));
  }`
  ).join('\n  ')}
  return (total.z >> 31u) != 0u;
}
`
  );
}
