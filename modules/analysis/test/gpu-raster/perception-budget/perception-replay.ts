// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  pixelCentreToEdge,
  pixelEdgeToCentre
} from '../../../src/analysis-core/contracts/camera-geometry';

export const REPLAY_WIDTH = 320;
export const REPLAY_HEIGHT = 240;
export const ANALYSIS_SIZE = 64;
export const FRAME_COUNT = 64;
export const REPLAY_HERTZ = 30;
export const MASK_INTERVAL = 6;
export const FOCAL_LENGTH = ANALYSIS_SIZE;
export const CAMERA_STEP = 1 / FOCAL_LENGTH;

export type DepthInterval = 2 | 4;

/** Fixed SP-SCHED-01 replay cadence and the source identity of each cached inference. */
export function createReplaySchedule(frameCount: number, depthInterval: DepthInterval) {
  return Array.from({length: frameCount}, (_, frameIndex) => {
    const depthAge = frameIndex % depthInterval;
    const maskAge = frameIndex % MASK_INTERVAL;
    return {
      frameIndex,
      timestampMicroseconds: Math.round((frameIndex * 1_000_000) / REPLAY_HERTZ),
      estimateFlow: frameIndex > 0,
      refreshDepth: depthAge === 0,
      depthSourceFrame: frameIndex - depthAge,
      depthAge,
      refreshMask: maskAge === 0,
      maskSourceFrame: frameIndex - maskAge,
      maskAge
    };
  });
}

export type ReplayStep = Omit<
  ReturnType<typeof createReplaySchedule>[number],
  'maskSourceFrame' | 'maskAge'
> & {maskSourceFrame: number | null; maskAge: number | null};

/** Focal length times source-to-current camera translation, before division by depth. */
export function getReplayFocalTranslation(step: ReplayStep): number {
  return -FOCAL_LENGTH * CAMERA_STEP * (step.frameIndex - step.depthSourceFrame);
}

export const REPLAY_STAGES = [
  'preprocessing',
  'depth',
  'opticalFlow',
  'maskPropagation',
  'depthReprojection',
  'unprojection',
  'fusion'
] as const;
export type ReplayStage = (typeof REPLAY_STAGES)[number];

export function getScheduledStages(step: ReplayStep): ReplayStage[] {
  const stages: ReplayStage[] = ['preprocessing'];
  if (step.refreshDepth) stages.push('depth');
  if (step.estimateFlow) stages.push('opticalFlow');
  if (!step.refreshMask) stages.push('maskPropagation');
  if (!step.refreshDepth) stages.push('depthReprojection');
  stages.push('unprojection', 'fusion');
  return stages;
}

export function getScheduledStageCounts(schedule: readonly ReplayStep[]) {
  const counts = REPLAY_STAGES.map(() => 0);
  for (const step of schedule) {
    for (const stage of getScheduledStages(step)) counts[REPLAY_STAGES.indexOf(stage)]++;
  }
  return counts;
}

function hitsForeground(rayX: number, rayY: number, cameraX: number): boolean {
  const worldX = rayX + cameraX; // Foreground is at z = 1.
  return worldX >= -0.25 && worldX < 0.8 && rayY >= -0.25 && rayY < 0.2;
}

/** Ray-cast two textured fronto-parallel planes at z = 1 and z = 2. */
export function renderReplayFrame(frameIndex: number): Uint8Array<ArrayBuffer> {
  const cameraX = frameIndex * CAMERA_STEP;
  const rgba = new Uint8Array(REPLAY_WIDTH * REPLAY_HEIGHT * 4);
  for (let row = 0; row < REPLAY_HEIGHT; row++) {
    const rayY = pixelCentreToEdge(row) / REPLAY_HEIGHT - 0.5;
    for (let column = 0; column < REPLAY_WIDTH; column++) {
      const rayX = pixelCentreToEdge(column) / REPLAY_WIDTH - 0.5;
      const foreground = hitsForeground(rayX, rayY, cameraX);
      const depth = foreground ? 1 : 2;
      const worldColumn = Math.floor(32 * (rayX * depth + cameraX));
      const worldRow = Math.floor(32 * rayY * depth);
      const offset = (row * REPLAY_WIDTH + column) * 4;
      rgba[offset] = (foreground ? 128 : 16) + ((worldColumn * 13 + worldRow * 7) & 95);
      rgba[offset + 1] = 40 + ((worldColumn * 5 - worldRow * 9) & 159);
      rgba[offset + 2] = foreground ? 32 : 160 + ((worldColumn + worldRow) & 63);
      rgba[offset + 3] = 255;
    }
  }
  return rgba;
}

/** A synthetic detection refresh at analysis-pixel centres. Object slot zero is foreground. */
export function renderReplayMask(frameIndex: number): Uint32Array<ArrayBuffer> {
  return Uint32Array.from({length: ANALYSIS_SIZE * ANALYSIS_SIZE}, (_, pixel) =>
    hitsForeground(
      pixelCentreToEdge(pixel % ANALYSIS_SIZE) / ANALYSIS_SIZE - 0.5,
      pixelCentreToEdge(Math.floor(pixel / ANALYSIS_SIZE)) / ANALYSIS_SIZE - 0.5,
      frameIndex * CAMERA_STEP
    )
      ? 0
      : GPU_BACKGROUND_LABEL
  );
}

/** Half-open bounds of slot zero in the integer-centre coordinate system. */
export function getReplayMaskBox(mask: Uint32Array): Float32Array {
  let left = ANALYSIS_SIZE;
  let top = ANALYSIS_SIZE;
  let right = -1;
  let bottom = -1;
  for (let index = 0; index < mask.length; index++) {
    if (mask[index] !== 0) continue;
    const column = index % ANALYSIS_SIZE;
    const row = Math.floor(index / ANALYSIS_SIZE);
    left = Math.min(left, column);
    top = Math.min(top, row);
    right = Math.max(right, column);
    bottom = Math.max(bottom, row);
  }
  return Float32Array.of(
    pixelEdgeToCentre(left),
    pixelEdgeToCentre(top),
    pixelEdgeToCentre(right + 1),
    pixelEdgeToCentre(bottom + 1)
  );
}

/** Independent reference for the replay's camera translation and nearest-depth collision rule. */
export function reprojectDepthOnCPU(
  width: number,
  height: number,
  focalTranslation: number,
  depth: readonly number[],
  validity: readonly number[]
) {
  const projectedDepth = new Float32Array(width * height).fill(Infinity);
  const projectedValidity = new Uint32Array(width * height);
  const translation = Math.fround(focalTranslation);
  // The production adapter bounds the camera translation in metres.
  if (!Number.isFinite(translation) || Math.abs(translation) > FOCAL_LENGTH * 2 ** 32) {
    projectedDepth.fill(NaN);
    return {depth: projectedDepth, validity: projectedValidity};
  }
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const source = row * width + column;
      const cameraZ = Math.fround(depth[source]);
      if (!validity[source] || !(cameraZ >= 2 ** -32 && cameraZ <= 2 ** 32)) continue;
      // Evaluate the displacement in float64 and round in source-relative coordinates so
      // adding a large integer column cannot turn a strictly sub-half offset into a tie.
      const displacement = translation / cameraZ;
      const lowerShift = Math.floor(displacement);
      const destinationColumn = column + lowerShift + Number(displacement - lowerShift >= 0.5);
      if (destinationColumn < 0 || destinationColumn >= width) continue;
      const destination = row * width + destinationColumn;
      projectedDepth[destination] = Math.min(projectedDepth[destination], cameraZ);
      projectedValidity[destination] = 1;
    }
  }
  for (let index = 0; index < projectedDepth.length; index++) {
    if (!projectedValidity[index]) projectedDepth[index] = NaN;
  }
  return {depth: projectedDepth, validity: projectedValidity};
}
