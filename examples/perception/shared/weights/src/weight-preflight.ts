// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';

const PREFLIGHT_ID = 'perception-weight-preflight';
/** luma.gl pads allocations to four bytes and WebGPU requires four-byte storage binding sizes. */
const WEIGHT_BUFFER_ALIGNMENT_BYTES = 4;

export type PerceptionWeightDeviceLimits = {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
};

export type PerceptionWeightBufferPlan = {
  /** Four-byte-aligned physical byte length after packing, including any generated weights. */
  readonly byteLength: number;
  /** Largest storage binding range in bytes, a multiple of four. Omit for whole-buffer bindings. */
  readonly maximumBindingBytes?: number;
};

export type PerceptionModelWeightPlan = {
  readonly id: string;
  /** One entry per distinct, concurrently resident physical buffer. */
  readonly buffers: readonly PerceptionWeightBufferPlan[];
};

export type PerceptionWeightPreflight = {
  readonly residentWeightBytes: number;
  readonly bufferCount: number;
  readonly largestBufferBytes: number;
  readonly largestStorageBindingBytes: number;
};

/**
 * Checks a chain of concurrently resident model weights before download or GPU allocation.
 * Use each model's GPU packing plan. File size and dtype describe the serialized checkpoint.
 * A caller-supplied resident budget covers weights. WebGPU limits apply per buffer and binding.
 */
export function preflightPerceptionWeights(
  models: readonly PerceptionModelWeightPlan[],
  limits: PerceptionWeightDeviceLimits,
  maximumResidentBytes?: number
): PerceptionWeightPreflight {
  validateRequirement(PREFLIGHT_ID, Array.isArray(models), 'models must be an array');
  validateRequirement(
    PREFLIGHT_ID,
    limits !== null && typeof limits === 'object',
    'limits must be a device limits object'
  );
  const {maxBufferSize, maxStorageBufferBindingSize} = limits;
  validateCapacity(PREFLIGHT_ID, 'maxBufferSize', maxBufferSize, 1, Number.MAX_SAFE_INTEGER);
  validateCapacity(
    PREFLIGHT_ID,
    'maxStorageBufferBindingSize',
    maxStorageBufferBindingSize,
    1,
    Number.MAX_SAFE_INTEGER
  );
  if (maximumResidentBytes !== undefined) {
    validateCapacity(
      PREFLIGHT_ID,
      'maximumResidentBytes',
      maximumResidentBytes,
      0,
      Number.MAX_SAFE_INTEGER
    );
  }
  let residentWeightBytes = 0;
  let bufferCount = 0;
  let largestBufferBytes = 0;
  let largestStorageBindingBytes = 0;
  const modelIds = new Set<string>();
  for (const [modelIndex, model] of models.entries()) {
    validateRequirement(
      PREFLIGHT_ID,
      model !== null && typeof model === 'object',
      `models[${modelIndex}] must be an object`
    );
    const {id, buffers} = model as PerceptionModelWeightPlan;
    validateRequirement(
      PREFLIGHT_ID,
      typeof id === 'string' && id.trim().length > 0 && !modelIds.has(id),
      `models[${modelIndex}].id must be nonempty and unique`
    );
    modelIds.add(id);
    validateRequirement(
      PREFLIGHT_ID,
      Array.isArray(buffers) && buffers.length > 0,
      `${id}.buffers must contain at least one buffer`
    );
    for (const [index, buffer] of buffers.entries()) {
      const name = `${id}.buffers[${index}]`;
      validateRequirement(
        PREFLIGHT_ID,
        buffer !== null && typeof buffer === 'object',
        `${name} must be a buffer plan object`
      );
      const {byteLength, maximumBindingBytes = byteLength} = buffer as PerceptionWeightBufferPlan;
      validateCapacity(PREFLIGHT_ID, `${name}.byteLength`, byteLength, 1, Number.MAX_SAFE_INTEGER);
      validateRequirement(
        PREFLIGHT_ID,
        byteLength % WEIGHT_BUFFER_ALIGNMENT_BYTES === 0,
        `${name}.byteLength must be a multiple of ${WEIGHT_BUFFER_ALIGNMENT_BYTES} bytes`
      );
      validateRequirement(
        PREFLIGHT_ID,
        byteLength <= maxBufferSize,
        `${name}.byteLength must be at most maxBufferSize (${maxBufferSize})`
      );
      validateCapacity(
        PREFLIGHT_ID,
        `${name}.maximumBindingBytes`,
        maximumBindingBytes,
        1,
        byteLength
      );
      validateRequirement(
        PREFLIGHT_ID,
        maximumBindingBytes % WEIGHT_BUFFER_ALIGNMENT_BYTES === 0,
        `${name}.maximumBindingBytes must be a multiple of ${WEIGHT_BUFFER_ALIGNMENT_BYTES} bytes`
      );
      validateRequirement(
        PREFLIGHT_ID,
        maximumBindingBytes <= maxStorageBufferBindingSize,
        `${name}.maximumBindingBytes must be at most maxStorageBufferBindingSize (${maxStorageBufferBindingSize})`
      );
      residentWeightBytes += byteLength;
      validateCapacity(
        PREFLIGHT_ID,
        'residentWeightBytes',
        residentWeightBytes,
        0,
        Number.MAX_SAFE_INTEGER
      );
      bufferCount++;
      largestBufferBytes = Math.max(largestBufferBytes, byteLength);
      largestStorageBindingBytes = Math.max(largestStorageBindingBytes, maximumBindingBytes);
    }
  }
  if (maximumResidentBytes !== undefined) {
    validateRequirement(
      PREFLIGHT_ID,
      residentWeightBytes <= maximumResidentBytes,
      `residentWeightBytes must be at most maximumResidentBytes (${maximumResidentBytes})`
    );
  }
  return {residentWeightBytes, bufferCount, largestBufferBytes, largestStorageBindingBytes};
}
