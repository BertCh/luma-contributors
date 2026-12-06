// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {VOXEL_PLANE_ARITHMETIC_WGSL} from '../kernels/voxel-plane-arithmetic-wgsl';

/** Rigid matrix admission for mapping inputs, using the encoded binary32 products. @internal */
export const MAPPING_RIGID_POSE_WGSL = /* wgsl */ `
${VOXEL_PLANE_ARITHMETIC_WGSL}

fn isWithinMappingBasisTolerance(sum: ptr<function, VoxelSum>, expected: f32) -> bool {
  addVoxelProduct(sum, vec3f(expected + 1.0, 1.0, 1.0), true);
  if (voxelSumSign(sum) > 0) { return false; }
  addVoxelProduct(sum, vec3f(2.0, 1.0, 1.0), false);
  return voxelSumSign(sum) >= 0;
}

fn hasValidMappingGramEntry(left: vec3f, right: vec3f, diagonal: bool, denominator: u32) -> bool {
  var sum: VoxelSum;
  for (var component = 0u; component < 3u; component++) {
    addScaledVoxelProduct(&sum, vec3f(left[component], right[component], 1.0), denominator, false);
  }
  return isWithinMappingBasisTolerance(&sum, select(0.0, f32(denominator), diagonal));
}

fn hasValidSharedMappingRotation(rotation: mat3x3f) -> bool {
  // The shared 0.002 tolerance is 1/500. Compare the Gram entries and determinant
  // after scaling the exact products, before rounding either quantity around one.
  const denominator: u32 = 500u;
  let rows = transpose(rotation);
  for (var first = 0u; first < 3u; first++) {
    for (var second = first; second < 3u; second++) {
      if (!hasValidMappingGramEntry(rotation[first], rotation[second], first == second, denominator) ||
          !hasValidMappingGramEntry(rows[first], rows[second], first == second, denominator)) {
        return false;
      }
    }
  }
  var determinantSum: VoxelSum;
  for (var axis = 0u; axis < 3u; axis++) {
    let next = (axis + 1u) % 3u;
    let last = (axis + 2u) % 3u;
    addScaledVoxelProduct(&determinantSum, vec3f(rows[0][axis], rows[1][next], rows[2][last]), denominator, false);
    addScaledVoxelProduct(&determinantSum, vec3f(rows[0][axis], rows[1][last], rows[2][next]), denominator, true);
  }
  return isWithinMappingBasisTolerance(&determinantSum, f32(denominator));
}
`;
