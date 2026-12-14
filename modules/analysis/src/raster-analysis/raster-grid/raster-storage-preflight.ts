// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getViewBindingRange,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterFractionalBindingByteLength} from '../fractional-coverage/raster-fractional-tile-kernel';
import {
  ITERATION_GATE_INTERVAL,
  ITERATION_GATE_MAXIMUM_GROUP_SIZE
} from '../../analysis-core/kernels/iteration-gate/index';

/** Gate slot words use the shared relaxation table's 256-byte storage alignment. */
const RASTER_ITERATION_SLOT_BYTE_LENGTH = 256;

/**
 * Checks caller usage, containment, aligned bindings and backing allocations, then every derived
 * scratch allocation. Byte lengths describe individual bindings, not their combined footprint.
 * This declares no graph resources or nodes and imposes no buffer-identity alias restriction.
 * Callers omit optional ports that their selected route does not bind. @internal
 */
export function validateRasterStorageBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  views: readonly (GraphDataView | undefined)[],
  scratchByteLengths: Readonly<Record<string, number>> = {}
): void {
  validateGraphChunkBindingRanges(
    graph,
    id,
    Object.fromEntries(views.map((view, index) => [`view.${index}`, view]))
  );
  for (const view of views) {
    if (view) {
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        view.buffer.id,
        getViewBindingRange(view).size,
        'reduce the packed raster or output capacity',
        view.buffer.byteLength
      );
    }
  }
  for (const [name, byteLength] of Object.entries(scratchByteLengths)) {
    if (byteLength !== 0) {
      validateRasterFractionalBindingByteLength(
        graph.device,
        id,
        `${name} scratch`,
        byteLength,
        'reduce the raster dimensions or output capacity'
      );
    }
  }
}

// Published radius-zero neighborhood and texture-to-buffer workgroups are 8 × 8.
const BAND_CONVERSION_WORKGROUP_DIMENSION = 8;

/** Checks the device budget of a canonical radius-zero band conversion. @internal */
export function validateRasterBandConversionDispatch(
  id: string,
  name: string,
  limits: Device['limits'],
  band: GPURasterBand,
  grid: GPURasterMetadata
) {
  const dimension = BAND_CONVERSION_WORKGROUP_DIMENSION;
  const invocationCount = dimension * dimension;
  validateRequirement(
    id,
    dimension <= limits.maxComputeWorkgroupSizeX &&
      dimension <= limits.maxComputeWorkgroupSizeY &&
      invocationCount <= limits.maxComputeInvocationsPerWorkgroup,
    `${name} conversion requires an ${dimension} × ${dimension} device workgroup`
  );
  validateMaximumCount(
    id,
    `${name} conversion horizontal workgroup count`,
    Math.ceil(grid.width / dimension),
    limits.maxComputeWorkgroupsPerDimension
  );
  validateMaximumCount(
    id,
    `${name} conversion vertical workgroup count`,
    Math.ceil(grid.height / dimension),
    limits.maxComputeWorkgroupsPerDimension
  );
  if (band.storage.kind === 'buffer') {
    validateMaximumCount(
      id,
      `${name} conversion workgroup storage bytes`,
      2 * invocationCount * Float32Array.BYTES_PER_ELEMENT,
      limits.maxComputeWorkgroupStorageSize
    );
  } else {
    validateMaximumCount(
      id,
      `${name} conversion sampled texture count`,
      1,
      limits.maxSampledTexturesPerShaderStage
    );
  }
}

/** Actual full binding/allocation of the shared Jacobi gate table, including aligned slots. @internal */
export function getRasterIterationSlotByteLength(roundCount: number): number {
  return (
    (Math.min(ITERATION_GATE_INTERVAL, ITERATION_GATE_MAXIMUM_GROUP_SIZE, Math.max(roundCount, 1)) +
      1) *
    RASTER_ITERATION_SLOT_BYTE_LENGTH
  );
}
