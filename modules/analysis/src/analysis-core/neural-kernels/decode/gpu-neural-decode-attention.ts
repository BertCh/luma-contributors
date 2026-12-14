// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {createContributorTransientView} from '../../kernels/contributor-transient-view';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../kernels/gpu-contributor-utils';
import {createWGSLKernelNode, getWGSLKernelBinding} from '../../kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../kernels/wgsl-common';
import type {GPUNeuralRotaryTable} from '../index';
import {getNeuralAttentionNodes, planNeuralAttention} from '../neural-attention-wgsl';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_WORKGROUP_SIZE,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from '../neural-kernel';
import {getNeuralRotaryShader} from '../neural-rotary-wgsl';
import {
  captureNeuralCache,
  getNeuralCacheBindings,
  type GPUNeuralKeyValueCacheState
} from './neural-cache-layout';

export type GPUNeuralDecodeAttentionProps = GPUNeuralKernelProps & {
  queryHeadCount: number;
  /** [queryHeadCount, cache.queryWidth], consecutive query heads per key/value head. */
  query: NeuralFloatView;
  cache: GPUNeuralKeyValueCacheState;
  /** Optional zero-based causal position, shared by all heads. Defaults to the end of the live prefix. */
  queryPosition?: GraphDataView<'uint32'>;
  /** Optional query rotation at queryPosition. Cache keys must already have their own rotation. */
  rotary?: GPUNeuralRotaryTable;
  /** Optional certificate from the preceding cache mutation. Zero suppresses the attention result. */
  cacheComplete?: GraphDataView<'uint32'>;
};

/**
 * Single-token causal attention with several query heads sharing each resident K/V head.
 * An optional query rotation reuses the shared rotary shader. Cache keys are rotated before append.
 * Compile-time: head counts, widths, capacity and optional view presence. Per-frame: view contents.
 * An empty prefix produces zeros. Invalid count, position or supplied cache certificate clears
 * complete and writes NaNs. Dispatch and summary scratch are sized by capacity.
 * Each included scaled dot product must be finite when converted to float32 before softmax
 * centering. A score outside that range writes NaNs for its query head and clears complete.
 */
export class GPUNeuralDecodeAttention extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralDecodeAttentionProps) {
    const {
      id = 'neural-decode-attention',
      device,
      output,
      queryHeadCount,
      query,
      cache: cachePort,
      queryPosition,
      rotary,
      cacheComplete
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'queryHeadCount',
      'query',
      'cache',
      'queryPosition',
      'rotary',
      'cacheComplete'
    ]);
    const cache = captureNeuralCache(id, cachePort);
    const {capacity, keyValueHeadCount, queryWidth, valueWidth} = cache;
    validateCapacity(
      id,
      'queryHeadCount',
      queryHeadCount,
      keyValueHeadCount,
      NEURAL_MAXIMUM_WORD_COUNT
    );
    validateRequirement(
      id,
      queryHeadCount % keyValueHeadCount === 0,
      'queryHeadCount must be a multiple of cache.keyValueHeadCount'
    );
    const cached = getNeuralCacheBindings(id, cache, 'read');
    const queryLength = neuralElementCount(id, 'query element count', queryHeadCount, queryWidth);
    const queryBinding = neuralBinding(id, 'query', query, 'float32', queryLength);
    const maskInputs = [cached.count];
    const positionBinding =
      queryPosition === undefined
        ? undefined
        : neuralBinding(id, 'queryPosition', queryPosition, 'uint32', 1);
    if (positionBinding) maskInputs.push(positionBinding);
    if (cacheComplete !== undefined) {
      maskInputs.push(neuralBinding(id, 'cacheComplete', cacheComplete, 'uint32', 1));
    }
    validateRequirement(
      id,
      rotary === undefined || positionBinding !== undefined,
      'queryPosition must be supplied with rotary'
    );
    const rotation =
      rotary === undefined
        ? undefined
        : getNeuralRotaryShader(id, rotary, queryWidth, {query: capacity});
    // Reinterpret consecutive query heads as query rows of the same K/V head. No repeated
    // K/V tensor or head-by-position mask needs to be materialized.
    const plan = {
      batchSize: 1,
      headCount: keyValueHeadCount,
      queryCount: queryHeadCount / keyValueHeadCount,
      keyCount: capacity,
      queryWidth,
      valueWidth,
      maskStrides: [0, 0, 0, 1],
      parameters: false,
      recoverCancelledDot: queryWidth > 1
    };
    const layout = planNeuralAttention(id, device, plan);
    const outputLength = neuralElementCount(
      id,
      'output.values element count',
      queryHeadCount,
      valueWidth
    );
    const computeNodeCount = 2 + layout.mergePasses + Number(Boolean(rotation));
    validateCommandNodeBudget(id, computeNodeCount + 2);

    super(id, device, output, outputLength, {
      bindings: [
        queryBinding,
        cached.key,
        cached.values,
        ...maskInputs,
        ...(rotation?.bindings ?? [])
      ],
      invocationCount: Math.max(capacity, layout.invocationCount, rotation ? queryLength : 0),
      workgroupSize: [NEURAL_WORKGROUP_SIZE, 1],
      workgroupStorageBytes: layout.tile.bytes,
      computeNodeCount,
      bindingCount: 5,
      createProducer: values => ({
        getCommandNodes: graph => {
          const maskBytes = capacity * Float32Array.BYTES_PER_ELEMENT;
          validateGPUStorageBindingByteLength(
            device,
            id,
            'causal mask scratch',
            maskBytes,
            'reduce cache.capacity'
          );
          validateMaximumCount(
            id,
            'causal mask scratch byteLength',
            maskBytes,
            device.limits.maxBufferSize
          );
          if (rotation) {
            const queryBytes = queryLength * Float32Array.BYTES_PER_ELEMENT;
            validateGPUStorageBindingByteLength(
              device,
              id,
              'rotated query scratch',
              queryBytes,
              'reduce queryHeadCount or cache.queryWidth'
            );
            validateMaximumCount(
              id,
              'rotated query scratch byteLength',
              queryBytes,
              device.limits.maxBufferSize
            );
          }
          const mask = createContributorTransientView(
            graph,
            `${id}-internal-causal-mask`,
            'float32',
            capacity
          );
          const buildMask = createWGSLKernelNode(graph, {
            id: `${id}-causal-mask`,
            operation: id,
            invocationCount: capacity,
            workgroupSize: NEURAL_WORKGROUP_SIZE,
            bindings: [...maskInputs, getWGSLKernelBinding('mask', mask, 'read_write')],
            body: `
  let liveCount = cacheCount[cacheCountOffset];
  ${queryPosition === undefined ? '' : 'let position = queryPosition[queryPositionOffset];'}
  let valid = liveCount <= ${capacity}u
    ${queryPosition === undefined ? '' : `&& position < ${capacity}u`}
    ${cacheComplete === undefined ? '' : '&& cacheComplete[cacheCompleteOffset] == 1u'};
  var word = 0x7fc00000u;
  if (valid) {
    let included = index < liveCount ${queryPosition === undefined ? '' : '&& index <= position'};
    word = select(0xff800000u, 0u, included);
  }
  mask[maskOffset + index] = bitcast<f32>(word);`
          });
          const nodes = [buildMask];
          let attentionQuery = queryBinding;
          if (rotation && positionBinding) {
            const rotatedQuery = createContributorTransientView(
              graph,
              `${id}-internal-rotated-query`,
              'float32',
              queryLength
            );
            nodes.push(
              createWGSLKernelNode(graph, {
                id: `${id}-rotate-query`,
                operation: id,
                invocationCount: queryLength,
                workgroupSize: NEURAL_WORKGROUP_SIZE,
                bindings: [
                  queryBinding,
                  positionBinding,
                  ...rotation.bindings,
                  getWGSLKernelBinding('rotatedQuery', rotatedQuery, 'read_write')
                ],
                declarations: GET_NAN_WGSL + rotation.declarations,
                body: `
  let position = queryPosition[queryPositionOffset];
  let channel = index % ${queryWidth}u;
  var value = getNaN();
  if (position < ${capacity}u) { value = rotate_query(index - channel, channel, position); }
  rotatedQuery[rotatedQueryOffset + index] = value;`
              })
            );
            attentionQuery = neuralBinding(id, 'query', rotatedQuery, 'float32', queryLength);
          }
          return [
            ...nodes,
            ...getNeuralAttentionNodes(
              graph,
              `${id}-internal-attention`,
              plan,
              layout,
              [
                attentionQuery,
                cached.key,
                cached.values,
                neuralBinding(id, 'mask', mask, 'float32', capacity)
              ],
              values
            )
          ];
        }
      })
    });
  }
}
