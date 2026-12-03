// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUPointLabelPlacementParameterValues,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  MAXIMUM_COORDINATE_MAGNITUDE,
  MINIMUM_CELL_SIZE,
  type GPUPointLabelPlacementParameters
} from '../label-placement/label-placement-parameters';

export const TEMPORAL_LABEL_PLACEMENT_OPERATION = 'GPUTemporalLabelPlacement';

/** Dense feature slots use 14 bits in the transition sort key. */
export const GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT = 16_384;
/** Each tier uses eight bits in the transition sort key. */
export const GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_PRIORITY_TIER = 255;
/** Keeps the two placement indices within the planned storage range. */
export const GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT = 16_384;
/** Each placement pass can declare this many gated rounds per frame. */
export const GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_ITERATIONS = 64;

/** Float32 words: point placement parameters followed by the six temporal parameters below. */
export const GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH =
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 6;

export const TEMPORAL_LABEL_PARAMETER_OFFSET = {
  opacityIncrease: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  opacityDecrease: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 1,
  showThreshold: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 2,
  hideThreshold: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 3,
  maximumAppearances: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 4,
  maximumDisappearances: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH + 5
} as const;

/** All fixed-point opacity values and their conversion to float32 are exact. */
export const TEMPORAL_LABEL_OPACITY_UNITS = 2 ** 24;

export type GPUTemporalLabelPlacementParameters = Omit<
  GPUPointLabelPlacementParameters,
  'refinementStep'
> & {
  /** Maximum opacity increase per frame, in [0, 1]. Defaults to 0.25. */
  opacityIncrease?: number;
  /** Maximum opacity decrease per frame, in [0, 1]. Defaults to 0.25. */
  opacityDecrease?: number;
  /** A hidden row becomes eligible at or above this fraction. Defaults to 0.6. */
  showThreshold?: number;
  /** An eligible row becomes hidden below this fraction. Defaults to 0.4. */
  hideThreshold?: number;
  /** Maximum admissions in one frame. Defaults to the label count cap. */
  maximumAppearances?: number;
  /** Maximum departures in one frame. Defaults to the label count cap. */
  maximumDisappearances?: number;
};

/** Packs the per-frame values for a float32 GPUParameterBuffer. */
export function getGPUTemporalLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  opacityIncrease = 0.25,
  opacityDecrease = 0.25,
  showThreshold = 0.6,
  hideThreshold = 0.4,
  maximumAppearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  maximumDisappearances = GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
}: GPUTemporalLabelPlacementParameters): Float32Array<ArrayBuffer> {
  const id = TEMPORAL_LABEL_PLACEMENT_OPERATION;
  validateFiniteNumber(
    id,
    'gridOrigin[0]',
    gridOrigin[0],
    -MAXIMUM_COORDINATE_MAGNITUDE,
    MAXIMUM_COORDINATE_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'gridOrigin[1]',
    gridOrigin[1],
    -MAXIMUM_COORDINATE_MAGNITUDE,
    MAXIMUM_COORDINATE_MAGNITUDE
  );
  validateFiniteNumber(id, 'cellSize', cellSize, MINIMUM_CELL_SIZE, MAXIMUM_COORDINATE_MAGNITUDE);
  validateFiniteNumber(id, 'gap', gap, 0, Math.fround(cellSize));
  validateFiniteNumber(id, 'opacityIncrease', opacityIncrease, 0, 1);
  validateFiniteNumber(id, 'opacityDecrease', opacityDecrease, 0, 1);
  validateFiniteNumber(id, 'hideThreshold', hideThreshold, 0, 1);
  validateFiniteNumber(id, 'showThreshold', showThreshold, Math.fround(hideThreshold), 1);
  validateCapacity(
    id,
    'maximumAppearances',
    maximumAppearances,
    0,
    GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
  );
  validateCapacity(
    id,
    'maximumDisappearances',
    maximumDisappearances,
    0,
    GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT
  );
  const values = new Float32Array(GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH);
  values.set(getGPUPointLabelPlacementParameterValues({gridOrigin, cellSize, gap}));
  values.set(
    [
      opacityIncrease,
      opacityDecrease,
      showThreshold,
      hideThreshold,
      maximumAppearances,
      maximumDisappearances
    ],
    GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH
  );
  return values;
}
