// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUCameraRecordLoadWGSL,
  GPU_CAMERA_AVAILABILITY,
  GPU_POSE_RECORD_LAYOUT
} from '../../../../modules/analysis/src/analysis-core/contracts/camera-geometry';
import type {Column, WalkaroundColumns, WalkaroundGraph} from './resources';
import {IMAGE_WGSL, MAP_WGSL, REPLAY_ROW_WORDS, SCENE_WGSL, WALKAROUND_ID} from './scene';

type ColumnName = keyof WalkaroundColumns;

export function addWalkaroundKernel(
  graph: WalkaroundGraph,
  id: string,
  invocationCount: number,
  bindings: readonly (readonly [name: string, column: Column, access?: 'write' | 'atomic'])[],
  body: string,
  declarations = ''
): void {
  graph.add(
    createWGSLKernelNode(graph, {
      id,
      operation: WALKAROUND_ID,
      invocationCount,
      declarations,
      body,
      bindings: bindings.map(([name, column, access]) => ({
        name,
        view: graph.view(column),
        type:
          access === 'atomic'
            ? 'atomic<u32>'
            : column.format === 'uint32'
              ? 'u32'
              : column.format === 'sint32'
                ? 'i32'
                : 'f32',
        access: access ? 'read_write' : 'read'
      }))
    })
  );
}

export function getBindings(
  columns: WalkaroundColumns,
  reads: readonly ColumnName[],
  writes: readonly ColumnName[]
) {
  return [
    ...reads.map(name => [name, columns[name]] as const),
    ...writes.map(name => [name, columns[name], 'write'] as const)
  ];
}

export const REPLAY_INGEST = /* wgsl */ `
  let origin = vec3f(frame[0], frame[1], frame[2]);
  let hit = traceRoom(origin, rotateYaw(rayAt(pixelAt(index)), frame[3]));
  let address = index / IMAGE_WIDTH * ${REPLAY_ROW_WORDS}u + index % IMAGE_WIDTH;
  replayColor[address] = pack4x8unorm(vec4f(hit.color, 1.0));
  exactDepth[index] = hit.depth;
  exactLabels[index] = hit.label;
`;

export const DERIVE_LUMINANCE = /* wgsl */ `
  gray[index] = dot(vec3f(rgb[index], rgb[PIXELS + index], rgb[2u * PIXELS + index]),
    vec3f(0.2126, 0.7152, 0.0722));
`;

export const getReplayFlow = (keyframe = false) => /* wgsl */ `
  let pixel = pixelAt(index);
  let currentOrigin = vec3f(frame[0], frame[1], frame[2]);
  let previousOrigin = ${keyframe ? 'vec3f(anchorCamera[0], anchorCamera[1], anchorCamera[2])' : 'vec3f(frame[4], frame[5], frame[6])'};
  let previousYaw = ${keyframe ? 'anchorCamera[3]' : 'frame[7]'};
  let world = currentOrigin + rotateYaw(rayAt(pixel) * exactDepth[index], frame[3]);
  let previousPoint = rotateYaw(world - previousOrigin, -previousYaw);
  var delta = vec2f(0.0);
  var matches = false;
  if (validDepth(previousPoint.z)) {
    let previousPixel = projectPixel(previousPoint);
    if (insideImage(previousPixel)) {
      let hit = traceRoom(previousOrigin, rotateYaw(rayAt(previousPixel), previousYaw));
      matches = abs(hit.depth - previousPoint.z) < 0.02;
      delta = previousPixel - pixel;
    }
  }
  ${keyframe ? 'matchFlow' : 'flow'}[index] = delta.x;
  ${keyframe ? 'matchFlow' : 'flow'}[PIXELS + index] = delta.y;
  ${keyframe ? 'matchFlowValidity' : 'flowValidity'}[index] = u32(matches);
  ${keyframe ? '' : 'visibility[index] = u32(matches);'}
`;

export const VIDEO_FLOW = /* wgsl */ `
  // DenseDisplacement publishes (row, column) in packed float32x2.
  let offset = 2u * index;
  let delta = vec2f(displacement[offset + 1u], displacement[offset]);
  let usable = displacementValidity[index] != 0u && confidence[index] > 0.000001 &&
    isDisplacementInImage(vec2i(pixelAt(index)), delta);
  // A runtime variable: Chromium rejects a NaN produced by a constant expression.
  var missingBits = 0x7fc00000u;
  let missing = bitcast<f32>(missingBits);
  flow[index] = select(missing, delta.x, usable);
  flow[PIXELS + index] = select(missing, delta.y, usable);
  flowValidity[index] = u32(usable);
  visibility[index] = u32(usable);
`;

export const ANCHOR_FLOW = /* wgsl */ `
  let delta = vec2f(displacement[2u * index + 1u], displacement[2u * index]);
  matchFlow[index] = delta.x;
  matchFlow[PIXELS + index] = delta.y;
  matchFlowValidity[index] = u32(displacementValidity[index] != 0u && confidence[index] > 0.000001 &&
    isDisplacementInImage(vec2i(pixelAt(index)), delta));
`;

export const VIDEO_TRANSPORT_DEPTH = /* wgsl */ `
  let previousSample = displacedPixelIndex(index, vec2f(flow[index], flow[PIXELS + index]));
  age[index] = 0u;
  depth[index] = 0.0;
  validity[index] = 0u;
  if (previousSample == PIXELS) { return; }
  let sampleDepth = previousDepth[previousSample];
  if (previousValidity[previousSample] != 0u && validDepth(sampleDepth) &&
      frameGap[0] > 0u && frameGap[0] <= 30u && previousAge[previousSample] <= 30u - frameGap[0]) {
    depth[index] = sampleDepth;
    age[index] = previousAge[previousSample] + frameGap[0];
    validity[index] = 1u;
  }
`;

export const PUBLISH_SCALE = /* wgsl */ `
  let scaled = scaledDepth[index];
  let usable = scaledValidity[index] != 0u && validDepth(scaled);
  depth[index] = select(0.0, scaled, usable);
  validity[index] = u32(usable);
  age[index] = 0u;
`;

export const CERTIFY_REPLAY_LABEL_SAMPLE = /* wgsl */ `
  sampleMatches[index] = 0u;
  if (frame[8] != 0.0) { return; }
  let sample = displacedPixelIndex(index, vec2f(composedFlowU[index], composedFlowV[index]));
  if (sample < PIXELS && previousLabelValidity[sample] != 0u) {
    // The flow's continuous ray and nearest raster sample can hit different surfaces.
    sampleMatches[index] = u32(previousLabels[sample] == exactLabels[index]);
  }
`;

export const CERTIFY_LIVE_BACKGROUND_SAMPLE = /* wgsl */ `
  sampleMatches[index] = 0u;
  let sample = displacedPixelIndex(index, vec2f(composedFlowU[index], composedFlowV[index]));
  if (sample < PIXELS) {
    sampleMatches[index] = u32(previousLabelValidity[sample] != 0u && previousLabels[sample] == BACKGROUND_LABEL);
  }
`;

export const publishLabels = (live: boolean, freshCondition: string) => /* wgsl */ `
  if (${freshCondition}) {
    labels[index] = freshLabels[index];
    labelValidity[index] = ${live ? 'validity[index]' : '1u'};
  } else {
    ${
      live
        ? /* wgsl */ `
    labels[index] = warpedLabels[index];
    labelValidity[index] = max(warpedValidity[index], sampleMatches[index]);
    `
        : /* wgsl */ `
    let background = freshLabels[index] == BACKGROUND_LABEL;
    let matches = sampleMatches[index] == 1u;
    let observed = matches && (background || warpedValidity[index] == 1u);
    labels[index] = select(BACKGROUND_LABEL, warpedLabels[index], observed && !background);
    labelValidity[index] = u32(observed);
    `
    }
  }
`;

export const CAMERA_PACK = getGPUCameraRecordLoadWGSL('pose', 'pose');
export const OCCUPANCY_RAY_ORIGINS = /* wgsl */ `
  let origin = poseRecordTranslation(load_cameraToWorld(cameraToWorldOffset));
  let offset = 3u * index;
  rayOrigins[offset] = origin.x;
  rayOrigins[offset + 1u] = origin.y;
  rayOrigins[offset + 2u] = origin.z;
`;

export function packCameraBody(useEstimatedPose: boolean, publishMapPose: boolean): string {
  return /* wgsl */ `
  let cosine = cos(frame[3]);
  let sine = sin(frame[3]);
  let rotation = mat3x3f(vec3f(cosine, 0.0, -sine), vec3f(0.0, 1.0, 0.0), vec3f(sine, 0.0, cosine));
  let scripted = makePoseRecord(rotation, vec3f(frame[0], frame[1], frame[2]));
  let estimated = poseValidity[0] != 0u;
  let available = ${String(!useEstimatedPose)} || estimated;
  cameraAvailability[0] = select(${GPU_CAMERA_AVAILABILITY.unavailable}u, ${GPU_CAMERA_AVAILABILITY.available}u, available);
  if (!available) {
    ${publishMapPose ? 'source[0] = NO_CELL;' : ''}
    return;
  }
  var worldPose = scripted;
  if (${String(useEstimatedPose)}) {
    worldPose = invertPoseRecord(load_pose(poseOffset));
  }
  for (var word = 0u; word < ${GPU_POSE_RECORD_LAYOUT.wordCount}u; word++) {
    cameraToWorld[word] = worldPose[word];
  }
  ${
    publishMapPose
      ? /* wgsl */ `
  let origin = poseRecordTranslation(worldPose);
  source[0] = mapIndex(origin);
  let offset = 4u * (u32(frame[9]) % PATH_CAPACITY);
  path[offset] = origin.x;
  path[offset + 1u] = origin.y;
  path[offset + 2u] = origin.z;
  path[offset + 3u] = 1.0;
  if (${String(!useEstimatedPose)} && estimated) {
    let estimate = poseRecordTranslation(invertPoseRecord(load_pose(poseOffset)));
    estimatedPath[offset] = estimate.x;
    estimatedPath[offset + 1u] = estimate.y;
    estimatedPath[offset + 2u] = estimate.z;
    estimatedPath[offset + 3u] = 1.0;
  }
  `
      : ''
  }
`;
}

export const COLLAPSE_OCCUPANCY = /* wgsl */ `
  let column = index % GRID.x;
  let slice = index / GRID.x;
  var occupied = false;
  var freeSlab = 0u;
  // Eye-to-knee slices veto an occupied column. Both central navigation layers need free evidence.
  for (var row = 5u; row <= 9u; row++) {
    let voxel = column + GRID.x * (row + GRID.y * slice);
    if (observed[voxel] != 0u) {
      occupied = occupied || logOdds[voxel] >= 0i;
      if (row >= 6u && row <= 7u && logOdds[voxel] < 0i) { freeSlab++; }
    }
  }
  map[index] = select(select(0u, 1u, freeSlab == 2u), 2u, occupied);
`;

export const TRAVERSABILITY = /* wgsl */ `
  let cell = vec2i(i32(index % GRID.x), i32(index / GRID.x));
  var free = true;
  // One-cell known-free margin also excludes diagonal corner cuts in the point-cell router.
  for (var row = -1; row <= 1; row++) {
    for (var column = -1; column <= 1; column++) {
      let neighbor = cell + vec2i(column, row);
      if (any(neighbor < vec2i(0)) || any(neighbor >= vec2i(GRID.xz))) {
        free = false;
      } else {
        free = free && map[u32(neighbor.x) + GRID.x * u32(neighbor.y)] == 1u;
      }
    }
  }
  traversable[index] = u32(free);
`;

export const CONNECTED_ROUTE_SEED = /* wgsl */ `
  routeSeed[0] = NO_CELL;
  if (source[0] >= GRID.x * GRID.z || map[source[0]] != 1u) { return; }
  let cameraCell = vec2i(i32(source[0] % GRID.x), i32(source[0] / GRID.x));
  // A bounded four-neighbour flood through observed-free cells. Every route seed has a
  // certified connector from the camera; four-neighbour movement cannot jump a corner.
  var visited: array<u32, 169>;
  var queue: array<vec2i, 169>;
  queue[0] = vec2i(0);
  visited[84] = 1u;
  var count = 1u;
  var best = 37i;
  let steps = array<vec2i, 4>(vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1));
  for (var head = 0u; head < count; head++) {
    let offset = queue[head];
    let cell = cameraCell + offset;
    let address = u32(cell.x) + GRID.x * u32(cell.y);
    let distance = offset.x * offset.x + offset.y * offset.y;
    if (traversable[address] != 0u &&
      (distance < best || (distance == best && address < routeSeed[0]))) {
      best = distance;
      routeSeed[0] = address;
    }
    for (var direction = 0u; direction < 4u; direction++) {
      let next = offset + steps[direction];
      if (next.x * next.x + next.y * next.y > 36i) { continue; }
      let nextCell = cameraCell + next;
      if (any(nextCell < vec2i(0)) || any(nextCell >= vec2i(GRID.xz))) { continue; }
      let visit = u32(next.x + 6i) + 13u * u32(next.y + 6i);
      let nextAddress = u32(nextCell.x) + GRID.x * u32(nextCell.y);
      if (visited[visit] != 0u || map[nextAddress] != 1u) { continue; }
      visited[visit] = 1u;
      queue[count] = next;
      count++;
    }
  }
`;

export {IMAGE_WGSL, MAP_WGSL, SCENE_WGSL};
