// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS} from '../plane-segmentation/index';

export const RULE_CLASSIFICATION_ID = 'gpu-pointcloud-rule-classification';

/** Caps row-proportional scratch at 64 MiB per view (plus control words for membership). */
export const GPU_POINT_CLOUD_RULE_CLASSIFICATION_MAXIMUM_POINT_COUNT = 2 ** 24;
export const RULE_CLASSIFICATION_PLANE_CONTROL_WORD_COUNT = 3;
/** The LAS 1.4 Return Number field has four bits. Zero denotes an unavailable return number here. */
export const RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER = 15;
// Some WGSL implementations flush subnormals in comparisons.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export const RULE_CLASSIFICATION_PARAMETER_FIELDS = [
  'minimumBuildingPlanarity',
  'minimumBuildingHeight',
  'maximumBuildingReturnNumber',
  'minimumPlaneSupport',
  'maximumVegetationPlanarity',
  'minimumVegetationHeight',
  'minimumVegetationReturnNumber'
] as const;

export const GPU_POINT_CLOUD_RULE_CLASSIFICATION_PARAMETER_LENGTH =
  RULE_CLASSIFICATION_PARAMETER_FIELDS.length;

export const GPU_POINT_CLOUD_RULE_CLASS = Object.freeze({
  unknown: 1,
  ground: 2,
  /** Generic vegetation bucket. Agreement folds the three LAS vegetation classes into this value. */
  vegetation: 5,
  building: 6,
  missing: 0xffffffff
} as const);

export type GPUPointCloudRuleClassificationSettings = {
  /** Inclusive minimum planarity in [0, 1]. */
  minimumBuildingPlanarity: number;
  /** Inclusive minimum height above ground in input elevation units, finite and nonnegative. */
  minimumBuildingHeight: number;
  /** Inclusive upper LAS return number in [1, 15]. */
  maximumBuildingReturnNumber: number;
  /** Minimum number of distinct live source rows in a usable plane, from 3 to the plane row limit. */
  minimumPlaneSupport: number;
  /** Inclusive maximum planarity in [0, 1]. */
  maximumVegetationPlanarity: number;
  /** Inclusive minimum height above ground in input elevation units, finite and nonnegative. */
  minimumVegetationHeight: number;
  /** Inclusive lower LAS return number in [1, 15]. */
  minimumVegetationReturnNumber: number;
};

/** Packs the seven threshold words for a caller-owned float32 GPUParameterBuffer. */
export function getGPUPointCloudRuleClassificationParameterValues(
  settings: GPUPointCloudRuleClassificationSettings
): Float32Array {
  const values = RULE_CLASSIFICATION_PARAMETER_FIELDS.map(field => settings[field]);
  const [
    minimumBuildingPlanarity,
    minimumBuildingHeight,
    maximumBuildingReturnNumber,
    minimumPlaneSupport,
    maximumVegetationPlanarity,
    minimumVegetationHeight,
    minimumVegetationReturnNumber
  ] = values;
  const identifier = RULE_CLASSIFICATION_ID;
  validateFiniteNumber(identifier, 'minimumBuildingPlanarity', minimumBuildingPlanarity, 0, 1);
  validateFiniteNumber(identifier, 'minimumBuildingHeight', minimumBuildingHeight, 0);
  validateCapacity(
    identifier,
    'maximumBuildingReturnNumber',
    maximumBuildingReturnNumber,
    1,
    RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER
  );
  validateCapacity(
    identifier,
    'minimumPlaneSupport',
    minimumPlaneSupport,
    3,
    GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS
  );
  validateFiniteNumber(identifier, 'maximumVegetationPlanarity', maximumVegetationPlanarity, 0, 1);
  validateFiniteNumber(identifier, 'minimumVegetationHeight', minimumVegetationHeight, 0);
  validateCapacity(
    identifier,
    'minimumVegetationReturnNumber',
    minimumVegetationReturnNumber,
    1,
    RULE_CLASSIFICATION_MAXIMUM_RETURN_NUMBER
  );
  for (const [position, value] of values.entries()) {
    const encoded = Math.fround(value);
    validateRequirement(
      identifier,
      encoded === 0 || encoded >= MINIMUM_NORMAL_FLOAT32,
      `${RULE_CLASSIFICATION_PARAMETER_FIELDS[position]} must encode zero or a normal float32 value (at least 2^-126)`
    );
  }
  return Float32Array.from(values);
}
