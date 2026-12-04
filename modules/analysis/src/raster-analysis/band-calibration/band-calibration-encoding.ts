// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

const SENTINEL_REFLECTANCE_QUANTIFICATION = 10000;
const SENTINEL_BASELINE_04_ADD_OFFSET = -1000;
const SENTINEL_REFLECTANCE_GAIN = 1 / SENTINEL_REFLECTANCE_QUANTIFICATION;

/** Describes the stored samples, independently of the acquisition's processing baseline. */
export type GPURasterBandCalibrationEncoding =
  | {
      kind: 'sentinel-2-l2a-dn';
      /** Original Sentinel-2 L2A DN as delivered in the SAFE product. For example, '04.00'. */
      processingBaseline: string;
    }
  | {kind: 'asset-scale-offset'}
  | {kind: 'harmonized-reflectance'};

/** Affine in the native domain, optionally centered on a representable sample. @internal */
export type NativeBandCalibration = {
  scale: number;
  offset: number;
  integerOriginKey?: number;
  floatOrigin?: {value: number; residualOffset: number};
};

/** Resolves the stored encoding and its coefficients once at construction. */
export function resolveBandCalibration(
  id: string,
  input: GPURasterBand,
  encoding: GPURasterBandCalibrationEncoding
): {band: GPURasterBand; postCalibrationGain: number; nativeCalibration?: NativeBandCalibration} {
  const kind = encoding?.kind;
  switch (kind) {
    case 'asset-scale-offset': {
      // The asset offset is already in reflectance units. It must be applied after the scale.
      const {scale, offset} = input;
      validateRequirement(id, scale !== undefined, 'input.scale must be explicitly supplied');
      validateRequirement(id, offset !== undefined, 'input.offset must be explicitly supplied');
      validateFiniteNumber(id, 'input.scale', scale);
      validateFiniteNumber(id, 'input.offset', offset);
      const nativeCalibration =
        input.format === 'float32'
          ? getCenteredFloatCalibration(scale, offset)
          : getCenteredIntegerCalibration(input.format, scale, offset);
      return {band: input, postCalibrationGain: 1, nativeCalibration};
    }
    case 'sentinel-2-l2a-dn':
    case 'harmonized-reflectance': {
      validateRequirement(
        id,
        input.scale === undefined || input.scale === 1,
        `input.scale must be absent or 1 for encoding.kind '${kind}'`
      );
      validateRequirement(
        id,
        input.offset === undefined || input.offset === 0,
        `input.offset must be absent or 0 for encoding.kind '${kind}'`
      );
      if (kind === 'harmonized-reflectance') {
        validateRequirement(
          id,
          input.format === 'float32',
          "input.format must be float32 for encoding.kind 'harmonized-reflectance'"
        );
        return {band: input, postCalibrationGain: 1, nativeCalibration: {scale: 1, offset: 0}};
      }
      validateRequirement(
        id,
        input.format === 'uint32',
        "input.format must be uint32 for encoding.kind 'sentinel-2-l2a-dn'"
      );
      validateRequirement(
        id,
        input.noDataValue === undefined || input.noDataValue === 0,
        "input.noDataValue must be absent or 0 for encoding.kind 'sentinel-2-l2a-dn'"
      );
      const processingBaseline =
        'processingBaseline' in encoding ? encoding.processingBaseline : undefined;
      validateRequirement(
        id,
        typeof processingBaseline === 'string' && /^[0-9]{2}\.[0-9]{2}$/.test(processingBaseline),
        "encoding.processingBaseline must be a two-digit major and minor version, such as '04.00'"
      );
      // Fixed-width baseline components sort in version order. Use asset-scale-offset for
      // product-specific coefficients from metadata or a provider that has shifted the DN.
      if (processingBaseline >= '04.00') {
        // Keep the DN correction ahead of division: independently rounded affine coefficients
        // can turn DN 1000 into a tiny negative value and change a consumer's zero-denominator test.
        return {
          band: {...input, noDataValue: 0, scale: 1, offset: SENTINEL_BASELINE_04_ADD_OFFSET},
          postCalibrationGain: SENTINEL_REFLECTANCE_GAIN
        };
      }
      return {
        band: {...input, noDataValue: 0, scale: SENTINEL_REFLECTANCE_GAIN, offset: 0},
        postCalibrationGain: 1
      };
    }
    default:
      validateRequirement(
        id,
        false,
        'encoding.kind must be sentinel-2-l2a-dn, asset-scale-offset or harmonized-reflectance'
      );
      return {band: input, postCalibrationGain: 1};
  }
}

function getCenteredFloatCalibration(scale: number, offset: number): NativeBandCalibration {
  if (Math.fround(scale) === 0) return {scale, offset};
  const origin = Math.fround(-offset / scale);
  if (!Number.isFinite(origin) || origin === 0) return {scale, offset};
  // Use the original metadata to compute reflectance at the representable origin. Rounding
  // scale and offset before this cancellation would turn exact zero reflectance into a residual.
  return {scale, offset, floatOrigin: {value: origin, residualOffset: origin * scale + offset}};
}

/** Orders integer words by native value and rebases the affine near its zero. @internal */
export function getCenteredIntegerCalibration(
  format: 'uint32' | 'sint32',
  scale: number,
  offset: number
): NativeBandCalibration {
  if (Math.fround(scale) === 0) return {scale, offset};
  const minimum = format === 'sint32' ? -(2 ** 31) : 0;
  const maximum = minimum + 0xffffffff;
  // Shift the origin to the DN nearest the zero of the affine. Keep the metadata in binary64
  // while computing the residual offset, and keep the per-cell difference in integer space.
  const origin = Math.max(minimum, Math.min(maximum, Math.round(-offset / scale)));
  return {scale, offset: origin * scale + offset, integerOriginKey: origin - minimum};
}
