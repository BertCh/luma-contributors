// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-analysis/raster-band-utils';
import {validateCameraRangeImageGrid} from '../camera-range-image/camera-range-image-parameters';

/** Per-submission visibility and photometric fit settings. */
export type GPUPhotoTerrainDrapeSettings = {
  /** Added to the measured range in meters. Default 0.05. */
  depthBias?: number;
  /** Added as a fraction of the measured range. Default 0.001. */
  relativeDepthBias?: number;
  /** Scale of Rigi's optional slope-dependent texel slack. Default 0 (disabled). */
  slopeBiasScale?: number;
  /** Minimum bilinearly weighted vote in percentage-closer mode, in (0, 1]. Default 0.5. */
  minimumVisibility?: number;
  /** Fraction of mean photo overlap degree used as a diagonal log-gain penalty. Default 0.1. */
  gainRegularization?: number;
  /** Minimum linear RGB component included in the gain fit. Default 0.02. */
  minimumGainColor?: number;
  /** Maximum linear RGB component included in the gain fit. Default 0.95. */
  maximumGainColor?: number;
};

export const GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH = 11;

/** Custom kernels assign one lane per row. @internal */
export const PHOTO_TERRAIN_DRAPE_WORKGROUP_SIZE = 64;

/** @internal */
export const PHOTO_TERRAIN_DRAPE_OPERATION = 'GPUPhotoTerrainDrape';
/** @internal Rigi's absolute floor for the diagonal penalty. */
export const MINIMUM_GAIN_REGULARIZATION = 0.001;
/** @internal Rigi requires that many mutually visible cells to fit one pair. */
export const MINIMUM_OVERLAP_CELLS = 24;
/** @internal Number of cells giving a pair full weight. */
export const FULL_WEIGHT_OVERLAP_CELLS = 150;
/** @internal Rigi's fixed number of iteratively reweighted solves. */
export const GAIN_FIT_ROUNDS = 5;
/** @internal Smallest normal float32; values below this are not suitable log inputs on GPU. */
export const MINIMUM_POSITIVE_VALUE = 2 ** -126;

/** @internal */
export function validatePhotoTerrainDrapeAffine(id: string, grid: GPURasterMetadata): void {
  validateCameraRangeImageGrid(id, grid);
  const [eastColumn, eastRow, , northColumn, northRow] = grid.affine.map(Math.fround);
  const determinant = Math.fround(
    Math.fround(eastColumn * northRow) - Math.fround(eastRow * northColumn)
  );
  validateRequirement(
    id,
    Number.isFinite(determinant) && Math.abs(determinant) >= MINIMUM_POSITIVE_VALUE,
    'grid.affine must have a finite, nonzero float32 horizontal determinant'
  );
}

/**
 * Packs settings and the linear part of the DEM affine. Use the same grid as for the
 * contributor and camera settings. The camera packer subtracts the affine origin on the host.
 */
export function getGPUPhotoTerrainDrapeParameterValues(
  settings: GPUPhotoTerrainDrapeSettings,
  grid: GPURasterMetadata,
  target = new Float32Array(GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH)
): Float32Array {
  const id = PHOTO_TERRAIN_DRAPE_OPERATION;
  validatePhotoTerrainDrapeAffine(id, grid);
  validateParameterTarget(id, target, GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH);
  const {
    depthBias = 0.05,
    relativeDepthBias = 0.001,
    slopeBiasScale = 0,
    minimumVisibility = 0.5,
    gainRegularization = 0.1,
    minimumGainColor = 0.02,
    maximumGainColor = 0.95
  } = settings;
  validateFiniteNumber(id, 'depthBias', depthBias, 0);
  validateFiniteNumber(id, 'relativeDepthBias', relativeDepthBias, 0, 1);
  validateFiniteNumber(id, 'slopeBiasScale', slopeBiasScale, 0, 1);
  validateFiniteNumber(id, 'minimumVisibility', minimumVisibility, MINIMUM_POSITIVE_VALUE, 1);
  validateFiniteNumber(id, 'gainRegularization', gainRegularization, 0, 1);
  validateFiniteNumber(id, 'minimumGainColor', minimumGainColor, MINIMUM_POSITIVE_VALUE, 1);
  validateFiniteNumber(id, 'maximumGainColor', maximumGainColor, Math.fround(minimumGainColor), 1);
  const [eastColumn, eastRow, , northColumn, northRow] = grid.affine;
  target.set([
    eastColumn,
    eastRow,
    northColumn,
    northRow,
    depthBias,
    relativeDepthBias,
    slopeBiasScale,
    minimumVisibility,
    gainRegularization,
    minimumGainColor,
    maximumGainColor
  ]);
  return target;
}
