// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getTypedArrayName,
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  COMPONENT_CLASS_NO_DATA,
  COMPONENT_HAS_CLASS_NO_DATA,
  COMPONENT_PARAMETER_FLAGS,
  getComponentFlattenPassCount
} from '../../analysis-core/kernels/raster-component-forest';
import {validateParameterTarget} from '../raster-band-utils';
import type {GPURasterComponentClassFormat} from './gpu-raster-connected-components';

export {
  COMPONENT_PARAMETER_FLAGS,
  COMPONENT_WORKGROUP_SIZE,
  DEFAULT_COMPONENT_ITERATIONS,
  GPU_RASTER_COMPONENT_NO_LABEL,
  MAXIMUM_COMPONENT_ITERATIONS
} from '../../analysis-core/kernels/raster-component-forest';

/** Exact component count is unavailable because the solver exhausted its iteration budget. */
export const GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE = 0xffffffff;

/** Number of packed uint32 words in the optional per-frame parameter view. */
export const GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH = 5;

export type GPURasterConnectedComponentsParameters = {
  /** Must match the categorical input band when the packed words are used. */
  classFormat: GPURasterComponentClassFormat;
  classNoDataValue?: number;
  valueNoDataValue?: number;
  valueScale?: number;
  valueOffset?: number;
};

export const COMPONENT_VALUE_NO_DATA = 2;
export const COMPONENT_VALUE_SCALE = 3;
export const COMPONENT_VALUE_OFFSET = 4;
export const COMPONENT_HAS_VALUE_NO_DATA = 2;

const FLOAT32_MINIMUM_NORMAL = 2 ** -126;

/** Rejects nonzero scales that may flush to zero before the calibration multiply. */
export function validateComponentValueScale(id: string, name: string, scale: number): void {
  validateFiniteNumber(id, name, scale);
  validateRequirement(
    id,
    scale === 0 || Math.abs(Math.fround(scale)) >= FLOAT32_MINIMUM_NORMAL,
    `${name} must be zero or a normal float32 value after packing`
  );
}

/**
 * Packs [flags, native class nodata, float32 nodata bits, float32 scale bits, float32 offset bits].
 * Upload the words with a uint32 GPUParameterBuffer between graph encodings. Omitted nodata
 * disables the respective comparison, and NaN values are always missing. Scale defaults to one
 * and offset to zero. Nonzero scales must pack as normal float32 values. An optional
 * destination keeps any words beyond the layout intact.
 */
export function getGPURasterConnectedComponentsParameterValues(
  parameters: GPURasterConnectedComponentsParameters,
  target: Uint32Array = new Uint32Array(GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH)
): Uint32Array {
  const id = 'getGPURasterConnectedComponentsParameterValues';
  validateRequirement(
    id,
    getTypedArrayName(target) === 'Uint32Array',
    'target must be a Uint32Array'
  );
  validateParameterTarget(id, target, GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH);
  const {
    classFormat,
    classNoDataValue,
    valueNoDataValue,
    valueScale = 1,
    valueOffset = 0
  } = parameters;
  const signed = classFormat === 'sint32';
  validateRequirement(
    id,
    signed || classFormat === 'uint32',
    'classFormat must be uint32 or sint32'
  );
  if (classNoDataValue !== undefined) {
    validateCapacity(
      id,
      'classNoDataValue',
      classNoDataValue,
      signed ? -0x80000000 : 0,
      signed ? 0x7fffffff : 0xffffffff
    );
  }
  const hasValueNoData = valueNoDataValue !== undefined && !Number.isNaN(valueNoDataValue);
  if (hasValueNoData) validateFiniteNumber(id, 'valueNoDataValue', valueNoDataValue);
  validateComponentValueScale(id, 'valueScale', valueScale);
  validateFiniteNumber(id, 'valueOffset', valueOffset);

  const floats = new Float32Array(
    target.buffer,
    target.byteOffset,
    GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH
  );
  target[COMPONENT_PARAMETER_FLAGS] =
    (classNoDataValue === undefined ? 0 : COMPONENT_HAS_CLASS_NO_DATA) |
    (hasValueNoData ? COMPONENT_HAS_VALUE_NO_DATA : 0);
  target[COMPONENT_CLASS_NO_DATA] = classNoDataValue ?? 0;
  floats[COMPONENT_VALUE_NO_DATA] = hasValueNoData ? valueNoDataValue : 0;
  floats[COMPONENT_VALUE_SCALE] = valueScale;
  floats[COMPONENT_VALUE_OFFSET] = valueOffset;
  return target;
}

/** Side length of the published dense-component raster workgroups in luma.gl 10.0. */
export const COMPONENT_DENSE_WORKGROUP_DIMENSION = 8;

/** Each filter entry adds one native integer comparison to the membership shader. */
export const MAXIMUM_FOREGROUND_CLASSES = 64;

/** Four forward neighbors are sufficient for the undirected eight-connected lattice. */
export const MAXIMUM_COMPONENT_CELL_COUNT = Math.floor(0xffffffff / 4);

/** More than the nodes needed by a packed hierarchical scan of any addressable cell count. */
const COMPONENT_SCAN_NODE_ALLOWANCE = 64;

/** Covers the stable radix sort's at most eight digits, each with a packed histogram scan. */
const COMPONENT_SORT_NODE_ALLOWANCE = 256;

export function getComponentCommandNodeEstimate(
  cellCount: number,
  maximumIterations: number,
  hasTable: boolean,
  hasValues: boolean
): number {
  // Ten fixed nodes include the three dense-compaction passes and its input adapter.
  // Twelve table nodes cover identity and edge flags plus the reused patch metrics.
  return (
    10 +
    4 * maximumIterations +
    getComponentFlattenPassCount(cellCount) +
    COMPONENT_SCAN_NODE_ALLOWANCE +
    (hasTable ? 12 : 0) +
    (hasTable && hasValues ? 16 + COMPONENT_SORT_NODE_ALLOWANCE : 0)
  );
}
