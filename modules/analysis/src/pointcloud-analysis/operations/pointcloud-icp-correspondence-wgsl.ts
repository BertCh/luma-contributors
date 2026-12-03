// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {POINT_CLOUD_NORM_COMPARISON_WGSL} from './pointcloud-norm-comparison-wgsl';

/** Exact cutoff, nearest pair and target row tie rules shared by local and coarse ICP. */
export const POINT_CLOUD_ICP_CORRESPONDENCE_WGSL =
  POINT_CLOUD_NORM_COMPARISON_WGSL +
  /* wgsl */ `
fn isPointCloudICPPairWithinCutoff(point: vec3f, position: vec3f, distance: f32,
    maximumDistance: f32, maximumDistanceSquared: f32) -> bool {
  if (pointCloudNormKeysSeparated(distance, maximumDistanceSquared)) {
    return !(distance > maximumDistanceSquared);
  }
  return comparePointCloudNorms(point, position, vec3f(maximumDistance, 0.0, 0.0), vec3f(0.0)) <= 0;
}

fn isPreferredPointCloudICPPair(point: vec3f, position: vec3f, distance: f32, candidate: u32,
    nearest: vec3f, distanceSquared: f32, nearestId: u32) -> bool {
  if (nearestId == 0xffffffffu) { return true; }
  if (pointCloudNormKeysSeparated(distance, distanceSquared)) {
    return !(distance > distanceSquared);
  }
  let comparison = comparePointCloudNorms(point, position, nearest, position);
  return comparison < 0 || (comparison == 0 && candidate < nearestId);
}
`;
