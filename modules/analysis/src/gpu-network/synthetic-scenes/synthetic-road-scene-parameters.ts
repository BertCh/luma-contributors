// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SYNTHETIC_ROAD_SCENE_ID = 'synthetic-road-scene';

/** Cap each grid side to bound the CSR and keep quarter-block distances well resolved in f32. */
const MAXIMUM_AXIS_COUNT = 256;
/** Each GPU invocation walks one track, with this cap on dependent CSR reads. */
const MAXIMUM_STEPS_PER_TRACK = 128;
/** Bounds the largest output (two float32x2 fixes per traversal) to 16 MiB. */
const MAXIMUM_TRAVERSED_EDGE_COUNT = 2 ** 20;
/** Keep generated coordinates, timestamps, and segment length arithmetic in a safe f32 range. */
export const SYNTHETIC_ROAD_MINIMUM_SPACING = 2 ** -10;
export const SYNTHETIC_ROAD_MAXIMUM_SPACING = 2 ** 16;
/** Observation displacements are at most a quarter block per axis. */
export const SYNTHETIC_ROAD_MAXIMUM_NOISE_FRACTION = 0.25;

export const GPU_SYNTHETIC_ROAD_SCENE_LIMITS = Object.freeze({
  minimumAxisCount: 2,
  maximumAxisCount: MAXIMUM_AXIS_COUNT,
  maximumStepsPerTrack: MAXIMUM_STEPS_PER_TRACK,
  maximumTraversedEdgeCount: MAXIMUM_TRAVERSED_EDGE_COUNT,
  minimumSpacing: SYNTHETIC_ROAD_MINIMUM_SPACING,
  maximumSpacing: SYNTHETIC_ROAD_MAXIMUM_SPACING,
  maximumObservationNoiseFraction: SYNTHETIC_ROAD_MAXIMUM_NOISE_FRACTION
});

/** Per-frame word layout. The last three uint32 words carry float32 bit patterns. */
export const SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS = Object.freeze({
  seed: 0,
  scenario: 1,
  roadSpacing: 2,
  timeStepSeconds: 3,
  observationNoiseFraction: 4
});
export const GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH = 5;

export type GPUSyntheticRoadSceneParameters = {
  seed: number;
  scenario?: number;
  /** Street block side length in scene coordinate units. Defaults to 100. */
  roadSpacing?: number;
  /** Seconds between consecutive fixes of a track. Defaults to 1. */
  timeStepSeconds?: number;
  /** Per-axis uniform noise amplitude as a fraction of roadSpacing. Defaults to zero. */
  observationNoiseFraction?: number;
};

/** Packs per-frame settings for a caller-owned uint32 GPUParameterBuffer. */
export function getGPUSyntheticRoadSceneParameterValues(
  settings: GPUSyntheticRoadSceneParameters
): Uint32Array {
  const {
    seed,
    scenario = 0,
    roadSpacing = 100,
    timeStepSeconds = 1,
    observationNoiseFraction = 0
  } = settings;
  const id = SYNTHETIC_ROAD_SCENE_ID;
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateCapacity(id, 'scenario', scenario, 0, 0xffffffff);
  validateFiniteNumber(
    id,
    'roadSpacing',
    roadSpacing,
    SYNTHETIC_ROAD_MINIMUM_SPACING,
    SYNTHETIC_ROAD_MAXIMUM_SPACING
  );
  validateFiniteNumber(
    id,
    'timeStepSeconds',
    timeStepSeconds,
    SYNTHETIC_ROAD_MINIMUM_SPACING,
    SYNTHETIC_ROAD_MAXIMUM_SPACING
  );
  validateFiniteNumber(
    id,
    'observationNoiseFraction',
    observationNoiseFraction,
    0,
    SYNTHETIC_ROAD_MAXIMUM_NOISE_FRACTION
  );
  const words = new Uint32Array(GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH);
  const floats = new Float32Array(words.buffer);
  const layout = SYNTHETIC_ROAD_SCENE_PARAMETER_WORDS;
  words[layout.seed] = seed;
  words[layout.scenario] = scenario;
  floats[layout.roadSpacing] = roadSpacing;
  floats[layout.timeStepSeconds] = timeStepSeconds;
  floats[layout.observationNoiseFraction] = observationNoiseFraction;
  return words;
}

export type GPUSyntheticRoadSceneShape = {
  readonly nodeCount: number;
  readonly edgeCount: number;
  readonly trackCount: number;
  readonly traversedEdgeCount: number;
  readonly pointCount: number;
};

/** Validates compile-time dimensions and returns exact caller allocation sizes. */
export function getGPUSyntheticRoadSceneShape(
  columns: number,
  rows: number,
  trackCount: number,
  stepsPerTrack: number,
  id = SYNTHETIC_ROAD_SCENE_ID
): GPUSyntheticRoadSceneShape {
  const {minimumAxisCount, maximumAxisCount, maximumStepsPerTrack, maximumTraversedEdgeCount} =
    GPU_SYNTHETIC_ROAD_SCENE_LIMITS;
  validateCapacity(id, 'columns', columns, minimumAxisCount, maximumAxisCount);
  validateCapacity(id, 'rows', rows, minimumAxisCount, maximumAxisCount);
  validateCapacity(id, 'trackIds.length', trackCount, 1, maximumTraversedEdgeCount);
  validateCapacity(id, 'stepsPerTrack', stepsPerTrack, 1, maximumStepsPerTrack);
  const traversedEdgeCount = trackCount * stepsPerTrack;
  validateCapacity(
    id,
    'trackIds.length * stepsPerTrack',
    traversedEdgeCount,
    1,
    maximumTraversedEdgeCount
  );
  const blockColumns = columns - 1;
  const blockRows = rows - 1;
  return Object.freeze({
    nodeCount: columns * rows,
    edgeCount: 2 * (blockColumns * rows + columns * blockRows + blockColumns * blockRows),
    trackCount,
    traversedEdgeCount,
    pointCount: 2 * traversedEdgeCount
  });
}
