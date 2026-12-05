// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NEURAL_WORKGROUP_SIZE} from '../neural-kernel';

/** A bound on lane-striped channel loops: at most 1024 channel visits per lane. */
export const MAXIMUM_DECODE_REDUCTION_WIDTH = 65536;
export const DECODE_REDUCTION_WORKGROUP_BYTES = NEURAL_WORKGROUP_SIZE * 4;

export const DECODE_REDUCTION_WGSL = /* wgsl */ `
var<workgroup> decodePartials: array<u32, ${NEURAL_WORKGROUP_SIZE}>;
fn sumDecodeLanes(value: f32, lane: u32) -> f32 {
  decodePartials[lane] = bitcast<u32>(value);
  workgroupBarrier();
  for (var distance = ${NEURAL_WORKGROUP_SIZE / 2}u; distance > 0u; distance >>= 1u) {
    if (lane < distance) {
      let first = bitcast<f32>(decodePartials[lane]);
      let second = bitcast<f32>(decodePartials[lane + distance]);
      decodePartials[lane] = bitcast<u32>(first + second);
    }
    workgroupBarrier();
  }
  let result = bitcast<f32>(decodePartials[0]);
  workgroupBarrier();
  return result;
}
`;

export const DECODE_MAXIMUM_MAGNITUDE_WGSL = /* wgsl */ `
fn maximumDecodeMagnitude(bits: u32, lane: u32) -> u32 {
  decodePartials[lane] = bits;
  workgroupBarrier();
  for (var distance = ${NEURAL_WORKGROUP_SIZE / 2}u; distance > 0u; distance >>= 1u) {
    if (lane < distance) {
      decodePartials[lane] = max(decodePartials[lane], decodePartials[lane + distance]);
    }
    workgroupBarrier();
  }
  let result = decodePartials[0];
  // Reusing the workgroup memory for sums is safe only after every lane reads the maximum.
  workgroupBarrier();
  return result;
}
`;
