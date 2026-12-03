// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** The mesh uses row * vertexCount + column keys with a distinct uint32 sentinel. */
export const MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT = 65_535;
/** Bounds the largest individual assembly binding (9 entries per face plus one per vertex). */
export const MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT = 131_072;
/** Bounds serial runs of equal keys. A diagonal run also includes one explicit zero entry. */
export const MESH_DIFFERENTIAL_MAXIMUM_INCIDENT_TRIANGLES = 128;
/** The two published PCG solves emit a fixed, gated graph of this many rounds each. */
export const MESH_DIFFERENTIAL_MAXIMUM_ITERATIONS = 128;

export const MESH_DIFFERENTIAL_PARAMETER_LENGTH = 2;
export const MESH_DIFFERENTIAL_MINIMUM_TIME_STEP = 1e-16;
export const MESH_DIFFERENTIAL_MAXIMUM_TIME_STEP = 1e16;
export const MESH_DIFFERENTIAL_DEFAULT_TOLERANCE_SQUARED = 1e-12;

/** Upper bound on CSR storage. The actual entry count is in the last row offset. */
export function getMeshDifferentialEntryCapacity(
  vertexCount: number,
  triangleCount: number
): number {
  return vertexCount + 9 * triangleCount;
}

/**
 * Packs [sourceVertex, timeStep] for a float32 GPUParameterBuffer. Every supported source index is
 * exactly representable. timeStep is in squared mesh units. A typical choice is the square of the
 * mean edge length. The contributor checks source membership against the current mesh on the GPU.
 */
export function getGPUMeshDifferentialParameterValues(props: {
  sourceVertex: number;
  timeStep: number;
}): Float32Array {
  const id = 'mesh-differential-operators';
  const {sourceVertex, timeStep} = props;
  validateCapacity(id, 'sourceVertex', sourceVertex, 0, MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT - 1);
  validateFiniteNumber(
    id,
    'timeStep',
    timeStep,
    Math.fround(MESH_DIFFERENTIAL_MINIMUM_TIME_STEP),
    Math.fround(MESH_DIFFERENTIAL_MAXIMUM_TIME_STEP)
  );
  return new Float32Array([sourceVertex, timeStep]);
}
