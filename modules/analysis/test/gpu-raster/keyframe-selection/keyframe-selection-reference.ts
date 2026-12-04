// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUKeyframeSelectionParameters} from '../../../src/raster-analysis/image-feature-match/keyframe-selection/index';

type Coordinate = readonly [number, number, number];

export const PARAMETERS: GPUKeyframeSelectionParameters = {
  focalLengthX: 8,
  focalLengthY: 12,
  principalPointX: 20,
  principalPointY: 24,
  minimumOverlap: 0.45,
  minimumParallax: 0.1,
  minimumTrackSurvival: 0.75
};

export const CERTIFIED_INPUTS = {observationComplete: 1, matchComplete: 1};

export const THRESHOLD_PARAMETERS: GPUKeyframeSelectionParameters = {
  focalLengthX: 1,
  focalLengthY: 1,
  principalPointX: 0,
  principalPointY: 0,
  minimumOverlap: 0,
  minimumParallax: 0,
  minimumTrackSurvival: 0
};

export const QUARTER_TURN_PARALLAX = 1_647_099 / 2 ** 20;

export function createKeyframeScene() {
  const landmarks: readonly Coordinate[] = [
    [0, 0, 4],
    [3, 1, 4],
    [-3, 2, 4],
    [1, -3, 4],
    [2, 3, 4]
  ];
  const translated = [false, false, false, true, true, true, true, true];
  const rotated = [false, false, true, true, false, false, false, true];
  const visibleTracks = [4, 4, 4, 4, 2, 2, 5, 5];
  const frameCount = visibleTracks.length;
  const trackCount = landmarks.length;
  const poses = Float32Array.from(
    translated.flatMap((moves, frameRow) => {
      const position = moves ? 1 : 0;
      return rotated[frameRow]
        ? [0, -1, -0, position, 1, 0, 0, -0, 0, 0, 1, 0]
        : [1, -0, 0, position, 0, 1, 0, -0, 0, 0, 1, 0];
    })
  );
  const positions = Float32Array.from(
    landmarks.flatMap(([worldX, worldY, depth], trackRow) =>
      translated.flatMap((moves, frameRow) => {
        if (trackRow >= visibleTracks[frameRow]) return [NaN, NaN];
        const relativeX = worldX - Number(moves);
        // The inverse of the fixture's positive quarter-turn around camera Z.
        const cameraColumn = rotated[frameRow] ? worldY : relativeX;
        const cameraRow = rotated[frameRow] ? -relativeX : worldY;
        return [
          PARAMETERS.principalPointX + (PARAMETERS.focalLengthX * cameraColumn) / depth,
          PARAMETERS.principalPointY + (PARAMETERS.focalLengthY * cameraRow) / depth
        ];
      })
    )
  );
  const mask = Uint32Array.from(
    landmarks.flatMap((_, trackRow) => visibleTracks.map(count => (trackRow < count ? 7 : 0)))
  );
  return {
    frameCount,
    trackCount,
    positions,
    mask,
    poseWords: new Uint32Array(poses.buffer),
    matchFrameRows: Uint32Array.of(6, 4, 2, 0, 3, 4, 0xffffffff, 8, 0)
  };
}

export function createKeyframeThresholdScene(
  visibleTracks: readonly (readonly number[])[],
  camera: 'stationary' | 'along-ray' | 'quarter-turn' = 'stationary'
) {
  const frameCount = visibleTracks.length;
  const trackCount = Math.max(0, ...visibleTracks.flat()) + 1;
  const poses = Float32Array.from(
    visibleTracks.flatMap((_, frameRow) => {
      if (frameRow === 1 && camera === 'quarter-turn') {
        // Camera 1 is centered at (-1, 0, 1) and looks along +X at (0, 0, 1).
        return [0, 0, 1, -1, 0, 1, 0, 0, -1, 0, 0, 1];
      }
      const offset = Number(frameRow === 1 && camera === 'along-ray');
      // Camera 1 moves along the viewing ray to (4, 0, 4), preserving that bearing exactly.
      return [1, 0, 0, offset, 0, 1, 0, 0, 0, 0, 1, offset];
    })
  );
  const positions = new Float32Array(trackCount * frameCount * 2);
  const mask = new Uint32Array(trackCount * frameCount);
  for (const [frameRow, tracks] of visibleTracks.entries()) {
    for (const trackRow of tracks) {
      const observation = trackRow * frameCount + frameRow;
      positions[2 * observation] = camera === 'along-ray' ? 1 : 0;
      mask[observation] = 7;
    }
  }
  return {
    frameCount,
    trackCount,
    positions,
    mask,
    poseWords: new Uint32Array(poses.buffer),
    matchFrameRows: Uint32Array.from(visibleTracks.map((_, index) => index))
  };
}

function dot(first: Coordinate, second: Coordinate) {
  return first.reduce((sum, value, axis) => sum + value * second[axis], 0);
}

/** Float64 set-based oracle using the sum and difference of unit bearings for each angle. */
export function referenceKeyframes(
  scene: ReturnType<typeof createKeyframeScene>,
  options: {
    parameters?: GPUKeyframeSelectionParameters;
    capacity?: number;
    budget?: number;
    matchCount?: number;
    observationComplete?: number;
    matchComplete?: number;
    matchOverflow?: number;
  } = {}
) {
  const {frameCount, trackCount, positions, mask, poseWords, matchFrameRows} = scene;
  const {
    parameters = PARAMETERS,
    capacity = frameCount,
    budget = frameCount,
    matchCount = matchFrameRows.length,
    observationComplete,
    matchComplete,
    matchOverflow = 0
  } = options;
  const matrixWords = new Float32Array(poseWords.buffer, poseWords.byteOffset, poseWords.length);
  const selected: number[] = [];
  let invalidCount = 0;
  let approximation = 0;
  let reference: {center: Coordinate; bearings: Map<number, Coordinate>} | undefined;

  for (let frameRow = 0; frameRow < budget; frameRow++) {
    const matrix = Array.from(matrixWords.subarray(12 * frameRow, 12 * (frameRow + 1)));
    const rotation: Coordinate[] = [
      [matrix[0], matrix[1], matrix[2]],
      [matrix[4], matrix[5], matrix[6]],
      [matrix[8], matrix[9], matrix[10]]
    ];
    const [first, second, third] = rotation;
    const determinant =
      first[0] * (second[1] * third[2] - second[2] * third[1]) -
      first[1] * (second[0] * third[2] - second[2] * third[0]) +
      first[2] * (second[0] * third[1] - second[1] * third[0]);
    const orthogonal = rotation.every((row, rowIndex) =>
      rotation.every(
        (other, columnIndex) =>
          Math.abs(dot(row, other) - Number(rowIndex === columnIndex)) <= 0.001
      )
    );
    if (!matrix.every(Number.isFinite) || !orthogonal || Math.abs(determinant - 1) > 0.001) {
      invalidCount++;
      continue;
    }
    const center: Coordinate = [matrix[3], matrix[7], matrix[11]];
    const bearings = new Map<number, Coordinate>();
    for (let trackRow = 0; trackRow < trackCount; trackRow++) {
      const observation = trackRow * frameCount + frameRow;
      const [column, row] = positions.subarray(observation * 2, observation * 2 + 2);
      if (
        !mask[observation] ||
        !Number.isFinite(column) ||
        !Number.isFinite(row) ||
        Math.abs(column) > 1e9 ||
        Math.abs(row) > 1e9
      )
        continue;
      const cameraRay: Coordinate = [
        (column - parameters.principalPointX) / parameters.focalLengthX,
        (row - parameters.principalPointY) / parameters.focalLengthY,
        1
      ];
      const [worldX, worldY, worldZ] = rotation.map(axis => dot(axis, cameraRay));
      const magnitude = Math.hypot(worldX, worldY, worldZ);
      bearings.set(trackRow, [worldX / magnitude, worldY / magnitude, worldZ / magnitude]);
    }
    if (!bearings.size) {
      invalidCount++;
      continue;
    }
    if (reference) {
      const sharedTracks = [...bearings.keys()].filter(trackRow =>
        reference?.bearings.has(trackRow)
      );
      const union = new Set([...reference.bearings.keys(), ...bearings.keys()]);
      // Multiplying a float32 threshold by at most 256 is exact in JS binary64.
      const lostOverlap = sharedTracks.length < Math.fround(parameters.minimumOverlap) * union.size;
      const lostTracks =
        sharedTracks.length <
        Math.fround(parameters.minimumTrackSurvival) * reference.bearings.size;
      const previous = reference;
      let parallax = 0;
      if (sharedTracks.length && center.some((value, axis) => value !== previous.center[axis])) {
        approximation = 1;
        parallax =
          sharedTracks.reduce((sum, trackRow) => {
            const first = previous.bearings.get(trackRow)!;
            const second = bearings.get(trackRow)!;
            const difference = Math.hypot(...first.map((value, axis) => value - second[axis]));
            const total = Math.hypot(...first.map((value, axis) => value + second[axis]));
            const angle = 2 * Math.atan2(difference, total);
            return sum + Math.round(angle * 2 ** 20);
          }, 0) /
          (sharedTracks.length * 2 ** 20);
      }
      if (
        !(
          lostOverlap ||
          lostTracks ||
          (parallax > 0 && parallax >= Math.fround(parameters.minimumParallax))
        )
      ) {
        continue;
      }
    }
    selected.push(frameRow);
    reference = {center, bearings};
  }
  const frameRows = selected.slice(0, capacity);
  const overflow = Number(frameRows.length < selected.length);
  return {
    frameRows,
    poses: frameRows.flatMap(row => Array.from(poseWords.subarray(row * 12, (row + 1) * 12))),
    matchValidity: Array.from(matchFrameRows, (row, index) =>
      Number(index < matchCount && frameRows.includes(row))
    ),
    status: {
      count: frameRows.length,
      requiredCount: selected.length,
      overflow,
      invalidCount,
      iterationCount: budget,
      iterationLimitReached: Number(budget < frameCount),
      complete: Number(
        budget === frameCount &&
          !overflow &&
          !invalidCount &&
          observationComplete === 1 &&
          (!matchFrameRows.length || matchComplete === 1) &&
          matchOverflow === 0 &&
          matchCount <= matchFrameRows.length
      ),
      approximation
    }
  };
}
