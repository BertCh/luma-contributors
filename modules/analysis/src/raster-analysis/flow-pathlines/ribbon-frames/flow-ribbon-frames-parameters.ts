// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const FLOW_RIBBON_FRAMES_OPERATION = 'GPUFlowRibbonFrames';
export const FLOW_RIBBON_FRAME_VECTOR_COUNT = 3;
export const FLOW_RIBBON_EDGE_VECTOR_COUNT = 2;
export const FLOW_RIBBON_TANGENT_WORD_COUNT = 6;
export const FLOW_RIBBON_TRANSPORT_WORD_COUNT = 5;
export const FLOW_RIBBON_MINIMUM_NORMAL = 2 ** -126;

/** The largest binding stores three packed XYZ vectors per trajectory sample. */
export const GPU_FLOW_RIBBON_FRAMES_MAXIMUM_VERTEX_COUNT = getCoreBindingElementLimit(
  FLOW_RIBBON_FRAME_VECTOR_COUNT * 12
);

/** Smallest full width whose half is normal. Individual edge offsets must also be zero or normal. */
export const GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH = 2 * FLOW_RIBBON_MINIMUM_NORMAL;
/** Below eight float32 ULPs at one, the axis of a near half-turn is poorly conditioned. */
export const GPU_FLOW_RIBBON_FRAMES_REVERSAL_TOLERANCE = 2 ** -20;

export const GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT = 4;
export const FLOW_RIBBON_WIDTH_WORD = 0;
export const FLOW_RIBBON_INITIAL_NORMAL_WORD = 1;

/** Replayable shape of a ribbon cross-section. */
export type GPUFlowRibbonFramesSettings = {
  /** Full edge-to-edge width in the trajectory's native linear units. */
  ribbonWidth: number;
  /**
   * Direction projected into the first tangent plane. Use zero to select the default, or supply
   * a hint with at least one component normal in float32.
   */
  initialNormal?: readonly [number, number, number];
};

/** Writes (ribbonWidth, initial normal XYZ) into a four-row float32 GPUParameterBuffer record. */
export function getGPUFlowRibbonFramesParameterValues(
  settings: GPUFlowRibbonFramesSettings,
  destination = new Float32Array(GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT)
): Float32Array {
  const operation = FLOW_RIBBON_FRAMES_OPERATION;
  const {ribbonWidth, initialNormal = [0, 0, 0]} = settings;
  validateRequirement(
    operation,
    destination.length === GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT,
    `destination must have exactly ${GPU_FLOW_RIBBON_FRAMES_PARAMETER_COUNT} rows`
  );
  validateFiniteNumber(operation, 'ribbonWidth', ribbonWidth, GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH);
  validateRequirement(
    operation,
    Array.isArray(initialNormal) && initialNormal.length === 3,
    'initialNormal must have three components'
  );
  const [normalX, normalY, normalZ] = initialNormal;
  validateFiniteNumber(operation, 'initialNormal[0]', normalX);
  validateFiniteNumber(operation, 'initialNormal[1]', normalY);
  validateFiniteNumber(operation, 'initialNormal[2]', normalZ);
  validateRequirement(
    operation,
    (normalX === 0 && normalY === 0 && normalZ === 0) ||
      Math.max(
        Math.abs(Math.fround(normalX)),
        Math.abs(Math.fround(normalY)),
        Math.abs(Math.fround(normalZ))
      ) >= FLOW_RIBBON_MINIMUM_NORMAL,
    'initialNormal must be zero or have a normal float32 component with magnitude at least 2^-126'
  );
  destination[FLOW_RIBBON_WIDTH_WORD] = ribbonWidth;
  destination[FLOW_RIBBON_INITIAL_NORMAL_WORD] = normalX;
  destination[FLOW_RIBBON_INITIAL_NORMAL_WORD + 1] = normalY;
  destination[FLOW_RIBBON_INITIAL_NORMAL_WORD + 2] = normalZ;
  return destination;
}
