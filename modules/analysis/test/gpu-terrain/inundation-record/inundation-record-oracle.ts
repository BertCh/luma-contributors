// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterInundationRecordSettings} from '../../../src/gpu-terrain/inundation-record/inundation-record-parameters';

export type InundationOracleFrame = GPURasterInundationRecordSettings & {
  depth: readonly number[];
  speed: readonly number[];
  depthValidity?: readonly number[];
  speedValidity?: readonly number[];
};

export type InundationOracleCell = {
  maximumDepth: number;
  firstArrivalStep: number;
  durationSteps: number;
  durationSeconds: number;
  peakSpeed: number;
  peakMomentumFlux: number;
  peakHazardRating: number;
  validity: number;
};

const NEVER_ARRIVED = 4294967295;
const MAXIMUM_FLOAT32 = (2 - 2 ** -23) * 2 ** 127;
const RITTER_GRAVITY = 9.81;
const RITTER_RESERVOIR_DEPTH = 4;
export const RITTER_WET_DEPTH = 0.25;
// Cell centres of a 3 × 2 raster with affine [8, 24, -14, 0, -8, 16].
export const RITTER_DISTANCES = [2, 10, 18, 26, 34, 42] as const;

/** Batch reference for small, calibrated traces. Rounds stored inputs and controls once. */
export function computeInundationRecordOnCPU(
  cellCount: number,
  frames: readonly InundationOracleFrame[]
): InundationOracleCell[] {
  const stored = frames.map(frame => ({
    ...frame,
    depth: frame.depth.map(Math.fround),
    speed: frame.speed.map(Math.fround),
    timeStepSeconds: Math.fround(frame.timeStepSeconds),
    wetDepthThreshold: Math.fround(frame.wetDepthThreshold ?? 0),
    durationDepthThreshold: Math.fround(
      frame.durationDepthThreshold ?? frame.wetDepthThreshold ?? 0
    ),
    debrisFactor: Math.fround(frame.debrisFactor ?? 0)
  }));
  return Array.from({length: cellCount}, (_, cell) => {
    const depthFrames = stored.filter(
      frame =>
        (frame.depthValidity?.[cell] ?? 1) !== 0 &&
        Number.isFinite(frame.depth[cell]) &&
        frame.depth[cell] >= 0
    );
    const arrival = depthFrames.find(frame => frame.depth[cell] > frame.wetDepthThreshold);
    const duration = depthFrames.filter(frame => frame.depth[cell] > frame.durationDepthThreshold);
    const speedFrames = depthFrames.filter(
      frame =>
        (frame.speedValidity?.[cell] ?? 1) !== 0 &&
        Number.isFinite(frame.speed[cell]) &&
        frame.speed[cell] >= 0
    );
    const speed = (frame: (typeof stored)[number]) =>
      frame.depth[cell] > 0 ? frame.speed[cell] : 0;
    const momentum = (frame: (typeof stored)[number]) => frame.depth[cell] * speed(frame) ** 2;
    const hazard = (frame: (typeof stored)[number]) =>
      frame.depth[cell] > 0 ? frame.depth[cell] * (speed(frame) + 0.5) + frame.debrisFactor : 0;
    const last = stored.at(-1);
    let durationSeconds = 0;
    let durationSteps = 0;
    let durationRejected = false;
    for (const frame of duration) {
      const next = durationSeconds + frame.timeStepSeconds;
      if (next > MAXIMUM_FLOAT32) {
        durationRejected ||= frame === last;
      } else {
        durationSeconds = next;
        durationSteps++;
      }
    }
    let validity = 0;
    if (last && depthFrames.includes(last)) {
      validity = durationRejected ? 1 : 3;
      if (speedFrames.includes(last)) {
        validity |= 4;
        if (momentum(last) <= MAXIMUM_FLOAT32) validity |= 8;
        if (hazard(last) <= MAXIMUM_FLOAT32) validity |= 16;
      }
    }
    return {
      maximumDepth: Math.max(0, ...depthFrames.map(frame => frame.depth[cell])),
      firstArrivalStep: arrival?.stepIndex ?? NEVER_ARRIVED,
      durationSteps,
      durationSeconds,
      peakSpeed: Math.max(0, ...speedFrames.map(speed)),
      peakMomentumFlux: Math.max(
        0,
        ...speedFrames.map(momentum).filter(value => value <= MAXIMUM_FLOAT32)
      ),
      peakHazardRating: Math.max(
        0,
        ...speedFrames.map(hazard).filter(value => value <= MAXIMUM_FLOAT32)
      ),
      validity
    };
  });
}

/** Dry-bed Ritter solution sampled at the end of each one-second interval. */
export function getRitterInundationFrames(): InundationOracleFrame[] {
  const waveSpeed = Math.sqrt(RITTER_GRAVITY * RITTER_RESERVOIR_DEPTH);
  return Array.from({length: 5}, (_, stepIndex) => {
    const seconds = stepIndex + 1;
    const similarity = RITTER_DISTANCES.map(distance => distance / seconds);
    return {
      stepIndex,
      timeStepSeconds: 1,
      wetDepthThreshold: RITTER_WET_DEPTH,
      depth: similarity.map(coordinate =>
        Math.fround(Math.max(0, 2 * waveSpeed - coordinate) ** 2 / (9 * RITTER_GRAVITY))
      ),
      speed: similarity.map(coordinate =>
        coordinate < 2 * waveSpeed ? Math.fround((2 / 3) * (waveSpeed + coordinate)) : 0
      )
    };
  });
}

/** Separate analytic crossing prediction, independent of computing or filtering sampled depths. */
export function getRitterArrivalSteps(): number[] {
  const thresholdFrontSpeed =
    2 * Math.sqrt(RITTER_GRAVITY * RITTER_RESERVOIR_DEPTH) -
    3 * Math.sqrt(RITTER_GRAVITY * RITTER_WET_DEPTH);
  return RITTER_DISTANCES.map(distance => {
    const firstStep = Math.floor(distance / thresholdFrontSpeed);
    return firstStep < 5 ? firstStep : NEVER_ARRIVED;
  });
}

export function getSyntheticInundationFrames(): InundationOracleFrame[] {
  const settings = {wetDepthThreshold: 0.5, durationDepthThreshold: 1, debrisFactor: 0.5};
  return [
    {
      ...settings,
      stepIndex: 16_777_217,
      timeStepSeconds: 0.25,
      depth: [0.5, 2, 0, 1],
      speed: [4, 1, 100, 0]
    },
    {
      ...settings,
      stepIndex: 16_777_218,
      timeStepSeconds: 0.5,
      depth: [2, 0.25, 0, 4],
      speed: [1, 3, 100, 100],
      speedValidity: [1, 1, 1, 0]
    },
    {
      ...settings,
      stepIndex: 16_777_219,
      timeStepSeconds: 1.25,
      depth: [1.5, 10, 0, 2],
      speed: [2, 9, 100, 2],
      depthValidity: [1, 0, 1, 1]
    }
  ];
}
