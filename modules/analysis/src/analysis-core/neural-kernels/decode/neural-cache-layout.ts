// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {
  neuralBinding,
  neuralElementCount,
  NEURAL_MAXIMUM_WORD_COUNT,
  type NeuralFloatView
} from '../neural-kernel';

/** Caller-owned, head-major float32 storage for one sequence. */
export type GPUNeuralKeyValueCacheState = {
  capacity: number;
  keyValueHeadCount: number;
  queryWidth: number;
  valueWidth: number;
  /** [keyValueHeadCount, capacity, queryWidth]. May hold already rotated keys. */
  key: NeuralFloatView;
  /** [keyValueHeadCount, capacity, valueWidth]. */
  values: NeuralFloatView;
  status: {
    /** Initialize to zero or the size of an already populated prefix before first submission. */
    count: GraphDataView<'uint32'>;
  };
};

export function captureNeuralCache(id: string, cache: GPUNeuralKeyValueCacheState) {
  validateRequirement(id, Boolean(cache), 'cache must supply its shape, key, values and status');
  const state = captureConstructionFields(cache, [
    'capacity',
    'keyValueHeadCount',
    'queryWidth',
    'valueWidth',
    'key',
    'values',
    'status'
  ]);
  const {capacity, keyValueHeadCount, queryWidth, valueWidth} = state;
  for (const [name, size] of Object.entries({
    capacity,
    keyValueHeadCount,
    queryWidth,
    valueWidth
  })) {
    validateCapacity(id, `cache.${name}`, size, 1, NEURAL_MAXIMUM_WORD_COUNT);
  }
  validateRequirement(
    id,
    state.status != null && typeof state.status === 'object',
    'cache.status must supply count'
  );
  return Object.freeze({...state, status: captureConstructionFields(state.status, ['count'])});
}

export function getNeuralCacheBindings(
  id: string,
  cache: GPUNeuralKeyValueCacheState,
  access: 'read' | 'read_write'
) {
  const {capacity, keyValueHeadCount, queryWidth, valueWidth, key, values, status} = cache;
  return {
    key: neuralBinding(
      id,
      'cache.key',
      key,
      'float32',
      neuralElementCount(id, 'cache.key element count', keyValueHeadCount, capacity, queryWidth),
      access,
      'key'
    ),
    values: neuralBinding(
      id,
      'cache.values',
      values,
      'float32',
      neuralElementCount(id, 'cache.values element count', keyValueHeadCount, capacity, valueWidth),
      access,
      'inputValues'
    ),
    count: neuralBinding(id, 'cache.status.count', status.count, 'uint32', 1, access, 'cacheCount')
  };
}
