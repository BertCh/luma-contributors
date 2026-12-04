// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

/** One float32 word storing the weld grid spacing. */
export const GPU_MESH_WELD_PARAMETER_LENGTH = 1;

/** Signed per-axis key limit, leaving the largest 24-bit unsigned key for excluded corners. */
export const GPU_MESH_WELD_MAXIMUM_QUANTIZED_COORDINATE = 0x7fffff;

/** Largest soup fitting a packed float32x3 storage binding of 128 MiB. */
export const GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES = 3_728_270;

/** Largest position capacity used by weld and expansion. */
export const GPU_MESH_CONVERSION_MAXIMUM_VERTICES = 3 * GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES;

export const MESH_WELD_ID = 'gpu-mesh-weld';

/** Packs the positive normal float32 weld tolerance for a GPUParameterBuffer. */
export function getGPUMeshWeldParameterValues(weldTolerance: number): Float32Array {
  return packMeshWeldParameters(MESH_WELD_ID, weldTolerance);
}

export function packMeshWeldParameters(id: string, weldTolerance: number): Float32Array {
  // Require a normal spacing so its bit-layout has an implicit leading mantissa bit.
  validateFiniteNumber(
    id,
    'weldTolerance',
    weldTolerance,
    2 ** -126,
    Math.fround(3.4028234663852886e38)
  );
  return Float32Array.of(weldTolerance);
}
