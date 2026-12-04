// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

export const EXCEEDANCE_ID = 'gpu-raster-gaussian-exceedance';
export const CHANGE_SIGNIFICANCE_ID = 'gpu-raster-change-significance';

/** Fits one packed float32x4 kriging binding in the portable 128 MiB storage limit. */
export const GPU_VARIANCE_PRODUCTS_MAXIMUM_CELL_COUNT = 8_388_608;

/** Float32 words in the Gaussian exceedance parameters view. */
export const GPU_RASTER_GAUSSIAN_EXCEEDANCE_PARAMETER_LENGTH = 1;

/** Float32 words per live band calibration, in scale, offset, NoData order. */
export const GPU_VARIANCE_BAND_CALIBRATION_PARAMETER_LENGTH = 3;

export type GPUVarianceBandCalibration = {
  scale?: number;
  offset?: number;
  /** A NaN sentinel disables finite raw NoData matching. */
  noDataValue?: number;
};

export function packVarianceBandCalibration(
  id: string,
  path: string,
  {scale = 1, offset = 0, noDataValue = NaN}: GPUVarianceBandCalibration
): readonly [number, number, number] {
  const roundedScale = Math.fround(scale);
  const roundedOffset = Math.fround(offset);
  const roundedNoData = Math.fround(noDataValue);
  validateRequirement(id, Number.isFinite(roundedScale), `${path}.scale must be finite float32`);
  validateRequirement(id, Number.isFinite(roundedOffset), `${path}.offset must be finite float32`);
  validateRequirement(
    id,
    Number.isNaN(noDataValue) || Number.isFinite(roundedNoData),
    `${path}.noDataValue must be representable as float32 or NaN`
  );
  return [roundedScale, roundedOffset, roundedNoData];
}

/** Packs mean then variance for an epoch, or one band for covariance. */
export function getGPUVarianceBandCalibrationParameterValues(
  first: GPUVarianceBandCalibration,
  second?: GPUVarianceBandCalibration
): Float32Array {
  const id = 'gpu-variance-band-calibration';
  return Float32Array.from(
    second === undefined
      ? packVarianceBandCalibration(id, 'first', first)
      : [
          ...packVarianceBandCalibration(id, 'first', first),
          ...packVarianceBandCalibration(id, 'second', second)
        ]
  );
}

/** Packs the strict exceedance threshold in the same units as the calibrated mean. */
export function getGPURasterGaussianExceedanceParameterValues(threshold: number): Float32Array {
  const rounded = Math.fround(threshold);
  validateRequirement(EXCEEDANCE_ID, Number.isFinite(rounded), 'threshold must be finite float32');
  return new Float32Array([rounded]);
}
