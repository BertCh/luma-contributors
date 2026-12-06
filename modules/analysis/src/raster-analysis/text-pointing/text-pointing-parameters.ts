// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const TEXT_POINTING_ID = 'text-pointing';

// Covers the detector's top-300 output; greedy box NMS has quadratic pair work.
const GPU_TEXT_POINTING_MAXIMUM_OBJECT_COUNT = 300;

export const GPU_TEXT_POINTING_LIMITS = Object.freeze({
  maximumObjectCount: GPU_TEXT_POINTING_MAXIMUM_OBJECT_COUNT,
  // Bounds pixel coordinates and excludes unrepresentably small output-grid steps.
  maximumImageDimension: 16384,
  // Bound the number and total area of full-resolution transforms per submission.
  maximumMaskCount: 8,
  maximumMaskDimension: 1024,
  maximumPaddedMaskCellCount: 4_194_304,
  // Bounds the patch-by-proposal dispatch, exact patch edge comparison, and per-vector channel work.
  maximumPatchCount: 4096,
  maximumExemplarWidth: 1024
});

/** Number of float32 parameter words consumed per submission. */
export const GPU_TEXT_POINTING_PARAMETER_LENGTH = 6;
export const GPU_TEXT_POINTING_PATCH_TRANSFORM_LENGTH = 8;

/** The tensor size plus the edge-origin fields of a video frame crop transform. */
export type GPUTextPointingPatchMapping = {
  tensorSize: readonly [width: number, height: number];
  tensorContent: Readonly<{left: number; top: number; width: number; height: number}>;
  tensorToSource: readonly [scaleX: number, scaleY: number, offsetX: number, offsetY: number];
};

/** Packs the tensor-to-source affine followed by the half-open tensor content bounds. */
export function getGPUTextPointingPatchTransformValues(
  mapping: GPUTextPointingPatchMapping
): Float32Array {
  const id = TEXT_POINTING_ID;
  const [width, height] = mapping.tensorSize;
  const [scaleX, scaleY, offsetX, offsetY] = mapping.tensorToSource;
  const {left, top, width: contentWidth, height: contentHeight} = mapping.tensorContent;
  const limit = GPU_TEXT_POINTING_LIMITS.maximumImageDimension;
  validateCapacity(id, 'tensorSize.width', width, 1, limit);
  validateCapacity(id, 'tensorSize.height', height, 1, limit);
  validateCapacity(id, 'tensorContent.left', left, 0, width - 1);
  validateCapacity(id, 'tensorContent.top', top, 0, height - 1);
  validateCapacity(id, 'tensorContent.width', contentWidth, 1, width - left);
  validateCapacity(id, 'tensorContent.height', contentHeight, 1, height - top);
  validateFiniteNumber(id, 'tensorToSource.scaleX', scaleX, 2 ** -126);
  validateFiniteNumber(id, 'tensorToSource.scaleY', scaleY, 2 ** -126);
  validateFiniteNumber(id, 'tensorToSource.offsetX', offsetX);
  validateFiniteNumber(id, 'tensorToSource.offsetY', offsetY);
  return Float32Array.of(
    scaleX,
    scaleY,
    offsetX,
    offsetY,
    left,
    top,
    left + contentWidth,
    top + contentHeight
  );
}

export type GPUTextPointingParameters = {
  /** Inclusive cosine cutoff calibrated by the caller for this model and data. */
  minimumSimilarity: number;
  /** A lower-ranked box is suppressed when its IoU with a kept box exceeds this value. */
  intersectionOverUnionThreshold: number;
  /** Cosine value at which the published confidence is 0.5. */
  confidenceMidpoint: number;
  /** Positive multiplier on cosine minus midpoint before applying the logistic function. */
  confidenceScale: number;
};

/** Packs the score policy and the three-word hard-NMS parameter block. */
export function getGPUTextPointingParameterValues({
  minimumSimilarity,
  intersectionOverUnionThreshold,
  confidenceMidpoint,
  confidenceScale
}: GPUTextPointingParameters): Float32Array {
  const id = TEXT_POINTING_ID;
  validateFiniteNumber(id, 'minimumSimilarity', minimumSimilarity, -1, 1);
  validateFiniteNumber(id, 'intersectionOverUnionThreshold', intersectionOverUnionThreshold, 0, 1);
  validateFiniteNumber(id, 'confidenceMidpoint', confidenceMidpoint, -1, 1);
  validateFiniteNumber(id, 'confidenceScale', confidenceScale, Math.fround(0.001), 64);
  return Float32Array.of(
    minimumSimilarity,
    confidenceMidpoint,
    confidenceScale,
    intersectionOverUnionThreshold,
    0,
    0.5
  );
}

export const TEXT_POINTING_SCORE_PARAMETERS_WGSL = /* wgsl */ `
fn suppressionThresholdValid() -> bool {
  let threshold = parameters[parametersOffset + 3u];
  return isFiniteValue(threshold) && threshold >= 0.0 && threshold <= 1.0;
}

fn pointParametersValid() -> bool {
  let minimumSimilarity = parameters[parametersOffset];
  let midpoint = parameters[parametersOffset + 1u];
  let scale = parameters[parametersOffset + 2u];
  return isFiniteValue(minimumSimilarity) && minimumSimilarity >= -1.0 && minimumSimilarity <= 1.0 &&
    isFiniteValue(midpoint) && midpoint >= -1.0 && midpoint <= 1.0 &&
    isFiniteValue(scale) && scale >= 0.001 && scale <= 64.0 && suppressionThresholdValid();
}
`;
