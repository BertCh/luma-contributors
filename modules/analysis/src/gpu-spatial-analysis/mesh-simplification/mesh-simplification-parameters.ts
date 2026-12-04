// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Caps the packed incidence binding at about 18 MiB and bounds dispatch and rank indices. */
export const GPU_MESH_SIMPLIFICATION_MAXIMUM_VERTEX_COUNT = 131072;
/** Caps the three face-corner candidates per input triangle. */
export const GPU_MESH_SIMPLIFICATION_MAXIMUM_TRIANGLE_COUNT = 262144;
/** Bounds local link walks, face-quadric sums and priority claims. */
export const GPU_MESH_SIMPLIFICATION_MAXIMUM_INCIDENT_FACES = 32;
/** Keeps face and quadric arithmetic comfortably within the float32 exponent range. */
export const GPU_MESH_SIMPLIFICATION_MAXIMUM_COORDINATE = 2 ** 20;
/** Covers the largest possible displacement inside the supported coordinate cube. */
export const GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR = 2 ** 24;
export const GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH = 1;

/** Packs the maximum permitted displacement in stored coordinate units, rounding downward. */
export function getGPUMeshSimplificationParameterValues(maximumError: number): Float32Array {
  const id = 'mesh-simplification';
  validateFiniteNumber(id, 'maximumError', maximumError, 0, GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR);
  validateRequirement(
    id,
    maximumError >= 0 && maximumError <= GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR,
    `maximumError must be in [0, ${GPU_MESH_SIMPLIFICATION_MAXIMUM_ERROR}]`
  );
  const values = Float32Array.of(maximumError);
  if (values[0] > maximumError) new Uint32Array(values.buffer)[0]--;
  return values;
}
