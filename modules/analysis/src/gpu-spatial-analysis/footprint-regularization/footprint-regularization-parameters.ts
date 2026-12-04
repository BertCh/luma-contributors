// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const FOOTPRINT_REGULARIZATION_ID = 'footprint-regularization';

/** One invocation fits and checks a footprint, including holes and closing duplicates. */
export const GPU_FOOTPRINT_REGULARIZATION_MAXIMUM_VERTICES_PER_FEATURE = 64;
export const GPU_FOOTPRINT_REGULARIZATION_PARAMETER_LENGTH = 3;
const MAXIMUM_ANGLE_TOLERANCE = Math.fround(Math.PI / 4);
// Bound the displacement parameter for float32 metric arithmetic.
const MAXIMUM_DISPLACEMENT = 2 ** 31;

export type GPUFootprintRegularizationParameters = {
  /** Maximum change in a directed edge's angle in radians, in [0, pi/4]. */
  angleTolerance: number;
  /** Maximum vertex movement in planar coordinate units, in [0, 2^31]. */
  maximumDisplacement: number;
  /** Relative area change in [0, 1] for every ring and the filled footprint. Defaults to 0.001. */
  areaTolerance?: number;
};

/** Pack angle tolerance, displacement limit, and relative area tolerance, in that order. */
export function getGPUFootprintRegularizationParameterValues({
  angleTolerance,
  maximumDisplacement,
  areaTolerance = 0.001
}: GPUFootprintRegularizationParameters): Float32Array {
  const id = FOOTPRINT_REGULARIZATION_ID;
  validateFiniteNumber(id, 'angleTolerance', angleTolerance, 0, MAXIMUM_ANGLE_TOLERANCE);
  validateFiniteNumber(id, 'maximumDisplacement', maximumDisplacement, 0, MAXIMUM_DISPLACEMENT);
  validateFiniteNumber(id, 'areaTolerance', areaTolerance, 0, 1);
  return new Float32Array([angleTolerance, maximumDisplacement, areaTolerance]);
}

export const FOOTPRINT_PARAMETER_WGSL = /* wgsl */ `
fn usableSettings(settings: vec3f) -> bool {
  return isFiniteValue(settings.x) && isFiniteValue(settings.y) && isFiniteValue(settings.z) &&
    settings.x > 0.0 && settings.x <= ${MAXIMUM_ANGLE_TOLERANCE} &&
    settings.y > 0.0 && settings.y <= ${MAXIMUM_DISPLACEMENT}.0 &&
    settings.z > 0.0 && settings.z <= 1.0;
}
`;

export const FOOTPRINT_LIVE_FIELDS = ['count', 'ringCount', 'vertexCount'] as const;
export const FOOTPRINT_STATUS_FIELDS = [
  ...FOOTPRINT_LIVE_FIELDS,
  'complete',
  'overflow',
  'inputIncomplete',
  'approximation'
] as const;
