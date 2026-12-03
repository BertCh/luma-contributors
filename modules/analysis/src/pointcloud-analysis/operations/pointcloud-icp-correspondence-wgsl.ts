// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {POINT_CLOUD_NORM_COMPARISON_WGSL} from './pointcloud-norm-comparison-wgsl';
import {
  POINT_CLOUD_FINITE_POSITION_TEST,
  type PointCloudGrid
} from './pointcloud-grid-index';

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

/** The local ICP metrics share the same Euclidean search, cutoff and target-row tie break. */
export function getPointCloudICPCorrespondenceSource(
  loadTransform: string,
  maximumDistance: string,
  maximumDistanceSquared: string,
  targetCount: number,
  grid: PointCloudGrid | undefined,
  index: {getCoordinate(offset?: string): string} | undefined
): string {
  let candidateStart = `for (var candidate=0u;candidate<${targetCount}u;candidate++){`;
  let candidateEnd = '}';
  if (index && grid) {
    // Clamp before integer conversion, including queries outside the grid.
    candidateStart = `let lower=vec3i(clamp(floor(${index.getCoordinate('-maximumDistance')})-vec3f(1.0),vec3f(0.0),vec3f(${grid.dimensions.join(',')})));
let upper=vec3i(clamp(floor(${index.getCoordinate('maximumDistance')})+vec3f(1.0),vec3f(-1.0),vec3f(${grid.dimensions.map(value => value - 1).join(',')})));
for(var depth=lower.z;depth<=upper.z;depth++){for(var row=lower.y;row<=upper.y;row++){for(var column=lower.x;column<=upper.x;column++){
let cell=(u32(depth)*${grid.dimensions[1]}u+u32(row))*${grid.dimensions[0]}u+u32(column);
for(var slot=readOffsets(cell);slot<readOffsets(cell+1u);slot++){let candidate=readSortedIndices(slot);`;
    candidateEnd = '}}}}';
  }
  return `${loadTransform}
let position = rotation * readSource(index) + translation;
let maximumDistance = ${maximumDistance};
let maximumDistanceSquared = ${maximumDistanceSquared};
var nearest=vec3f(0.0);var nearestId=0xffffffffu;var distanceSquared=maximumDistanceSquared;
if(${POINT_CLOUD_FINITE_POSITION_TEST}){
 ${candidateStart}
 let point = readTargetPositions(candidate);
 let difference = point - position;
 if (!all((bitcast<vec3u>(difference) & vec3u(0x7fffffffu)) < vec3u(0x7f800000u))) { continue; }
 let distance = dot(difference, difference);
 if (!isPointCloudICPPairWithinCutoff(point, position, distance, maximumDistance, maximumDistanceSquared)) { continue; }
 if (!isPreferredPointCloudICPPair(point, position, distance, candidate, nearest, distanceSquared, nearestId)) { continue; }
 nearestId = candidate; nearest = point; distanceSquared = distance;
 ${candidateEnd}
}
`;
}
