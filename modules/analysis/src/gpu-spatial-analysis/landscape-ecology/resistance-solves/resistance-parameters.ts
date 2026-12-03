// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** The legacy single solver thread keeps five private arrays of one word per vertex. */
export const RESISTANCE_CONNECTIVITY_MAXIMUM_VERTEX_COUNT = 256;

/** The legacy single solver thread sweeps all edges in every iteration. */
export const RESISTANCE_CONNECTIVITY_MAXIMUM_EDGE_COUNT = 65536;

/** The legacy conjugate gradient iterations run inside one solver thread. */
export const RESISTANCE_CONNECTIVITY_MAXIMUM_ITERATIONS = 4096;

/** Bounds the standalone CPU solver's live per-vertex typed-array storage to about 48 MiB. */
export const CPU_RESISTANCE_MAXIMUM_VERTEX_COUNT = 2 ** 20;

/** Bounds the packed CPU edge and conductance inputs to 24 MiB. */
export const CPU_RESISTANCE_MAXIMUM_EDGE_COUNT = 2 ** 21;

/** Bounds serial iteration work independently of the GPU kernel's private storage and sweep cap. */
export const CPU_RESISTANCE_MAXIMUM_ITERATION_WORK = 2 ** 26;

export const RESISTANCE_CONNECTIVITY_DEFAULT_ITERATIONS = 256;
export const RESISTANCE_CONNECTIVITY_DEFAULT_TOLERANCE = 1e-5;
export const RESISTANCE_CONNECTIVITY_ID = 'resistance-connectivity';

export function getResistanceIterationOptions(
  id: string,
  maximumIterations = RESISTANCE_CONNECTIVITY_DEFAULT_ITERATIONS,
  tolerance = RESISTANCE_CONNECTIVITY_DEFAULT_TOLERANCE,
  iterationLimit = RESISTANCE_CONNECTIVITY_MAXIMUM_ITERATIONS
): {maximumIterations: number; tolerance: number} {
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    1,
    iterationLimit
  );
  validateRequirement(
    id,
    Number.isFinite(tolerance) && tolerance > 0,
    'tolerance must be a positive finite number'
  );
  return {maximumIterations, tolerance};
}

export function validateResistanceTerminals(
  id: string,
  vertexCount: number,
  source: number,
  sink: number,
  vertexLimit = RESISTANCE_CONNECTIVITY_MAXIMUM_VERTEX_COUNT
): void {
  validateCapacity(id, 'vertexCount', vertexCount, 2, vertexLimit);
  validateCapacity(id, 'source', source, 0, vertexCount - 1);
  validateCapacity(id, 'sink', sink, 0, vertexCount - 1);
  validateRequirement(id, source !== sink, 'source and sink must be different vertices');
}

export function validateResistanceArrayShape(
  id: string,
  edgeCount: number,
  edges: Uint32Array,
  conductances: Float32Array
): void {
  validateRequirement(
    id,
    edges.length === 2 * edgeCount,
    `edges must have ${edgeCount} uint32x2 rows`
  );
  validateRequirement(
    id,
    conductances.length === edgeCount,
    `conductances must have ${edgeCount} rows`
  );
}
