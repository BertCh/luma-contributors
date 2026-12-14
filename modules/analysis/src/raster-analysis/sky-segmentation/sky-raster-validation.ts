// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {getViewElementOffset, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type SkyRasterGrid = Pick<GPURasterMetadata, 'width' | 'height'>;
export const SKY_RASTER_WORKGROUP_SIZE = 256;
// Half-pixel centers must be representable for resizing and interpolating skyline rows.
const MAXIMUM_RASTER_DIMENSION = 0x7fffff;
export const MAXIMUM_SHADER_INDEX = 0xffffffff;

export function resolveSkyRasterGrid(id: string, name: string, grid: SkyRasterGrid) {
  validateRequirement(id, Boolean(grid), `${name} must supply width and height`);
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, `${name}.width`, width, 1, MAXIMUM_RASTER_DIMENSION);
  validateCapacity(id, `${name}.height`, height, 1, MAXIMUM_RASTER_DIMENSION);
  return {width, height, pixelCount: width * height};
}

export function validateSkyRasterDevice(id: string, device: Device, bindingCount: number) {
  validateRequirement(id, device?.type === 'webgpu', 'device must support WebGPU');
  const {limits} = device;
  for (const name of ['maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupSizeX'] as const) {
    validateMaximumCount(
      id,
      'workgroup size',
      SKY_RASTER_WORKGROUP_SIZE,
      limits[name],
      `device.limits.${name}`
    );
  }
  validateMaximumCount(
    id,
    'storage bindings per pass',
    bindingCount,
    limits.maxStorageBuffersPerShaderStage,
    'device.limits.maxStorageBuffersPerShaderStage'
  );
  // Segmented reduction uses 256 uint32 lanes.
  validateMaximumCount(
    id,
    'workgroup scratch bytes',
    4 * SKY_RASTER_WORKGROUP_SIZE,
    limits.maxComputeWorkgroupStorageSize,
    'device.limits.maxComputeWorkgroupStorageSize'
  );
}

export function validateSkyDispatch(id: string, device: Device, name: string, workgroups: number) {
  validateMaximumCount(
    id,
    `${name} dispatch workgroups`,
    workgroups,
    device.limits.maxComputeWorkgroupsPerDimension ** 3,
    'device.limits.maxComputeWorkgroupsPerDimension cubed'
  );
}

export function validateSkyScratch(id: string, device: Device, name: string, length: number) {
  validateMaximumCount(
    id,
    `${name} length`,
    length,
    MAXIMUM_SHADER_INDEX,
    'uint32 shader indexing'
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    4 * length,
    'reduce raster or model dimensions'
  );
  validateMaximumCount(
    id,
    `${name} buffer bytes`,
    4 * length,
    device.limits.maxBufferSize,
    'device.limits.maxBufferSize'
  );
  validateSkyDispatch(id, device, name, Math.ceil(length / SKY_RASTER_WORKGROUP_SIZE));
}

export function checkSkyView(
  id: string,
  device: Device,
  name: string,
  view: GraphDataView | undefined,
  format: 'float32' | 'uint32',
  length: number
) {
  validateSinglePackedView(view as GraphDataView, [format], `${id} ${name}`, id);
  const packed = view!;
  validateViewLength(id, name, packed, length);
  validateRequirement(
    id,
    (packed.buffer.usage & Buffer.STORAGE) !== 0,
    `${name} buffer usage must include Buffer.STORAGE`
  );
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    4 * (packed.length + getViewElementOffset(packed)),
    'reduce the bound view length'
  );
  validateMaximumCount(
    id,
    `${name} buffer bytes`,
    packed.buffer.byteLength,
    device.limits.maxBufferSize,
    'device.limits.maxBufferSize'
  );
}

export function resolveSkyBand<Format extends 'float32' | 'uint32'>(
  id: string,
  device: Device,
  name: string,
  band: {
    format: Format;
    storage: {kind: 'buffer'; values: GraphDataView<Format>};
    validity?: GraphDataView<'uint32'>;
    noDataValue?: number;
    scale?: number;
    offset?: number;
  },
  format: Format,
  length: number
) {
  validateRequirement(id, Boolean(band), `${name} must supply a packed ${format} buffer band`);
  const {
    format: bandFormat,
    storage,
    validity,
    noDataValue,
    scale,
    offset
  } = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'noDataValue',
    'scale',
    'offset'
  ]);
  validateRequirement(
    id,
    bandFormat === format && storage?.kind === 'buffer',
    `${name} must be a packed ${format} buffer band`
  );
  validateRequirement(
    id,
    noDataValue === undefined,
    `${name}.noDataValue must be omitted; use ${name}.validity`
  );
  validateRequirement(id, scale === undefined || scale === 1, `${name}.scale must be 1 or omitted`);
  validateRequirement(
    id,
    offset === undefined || offset === 0,
    `${name}.offset must be 0 or omitted`
  );
  const {values} = captureConstructionFields(storage, ['values']);
  checkSkyView(id, device, `${name}.storage.values`, values, format, length);
  if (validity !== undefined)
    checkSkyView(id, device, `${name}.validity`, validity, 'uint32', length);
  return {values, validity};
}

export function resolveSkyCompleteStatus(
  id: string,
  device: Device,
  status?: GPUCompletenessStatusPort
) {
  if (status === undefined) return undefined;
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must map complete to a scalar view'
  );
  const {complete} = captureWritableStatusFields(id, status, ['complete']);
  if (complete !== undefined) {
    checkSkyView(id, device, 'output.status.complete', complete, 'uint32', 1);
  }
  return complete;
}
