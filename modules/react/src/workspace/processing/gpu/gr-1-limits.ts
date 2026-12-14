// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {validateMaximumCount} from '@luma-contributors/analysis/analysis-core';
import type {ToolRun} from '../types';

export const MAXIMUM_RASTER_CELLS = 65_536;
const RASTER_BYTE_BUDGET = 128 * 1024 ** 2;

export function requireRasterDevice({device, signal}: ToolRun, operation: string) {
  signal.throwIfAborted();
  if (device?.type !== 'webgpu' || device.isLost)
    throw new Error(operation + ' requires a live WebGPU device.');
  return device;
}

export function checkRasterBudget(
  operation: string,
  limits: Device['limits'],
  bindingBytes: number,
  estimatedBytes: number
) {
  validateMaximumCount(
    operation,
    'storage binding bytes',
    bindingBytes,
    Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
  );
  validateMaximumCount(operation, 'estimated raster bytes', estimatedBytes, RASTER_BYTE_BUDGET);
}
