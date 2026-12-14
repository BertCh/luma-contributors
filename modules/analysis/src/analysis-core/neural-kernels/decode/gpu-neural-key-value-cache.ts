// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort, GPUOverflowStatusPort} from '../../contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../../kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../kernels/wgsl-kernel-nodes';
import {
  neuralBinding,
  neuralElementCount,
  NEURAL_WORKGROUP_SIZE,
  type NeuralFloatView
} from '../neural-kernel';
import {validateDecodeBindings, validateDecodeDispatch} from './decode-validation';
import {
  captureNeuralCache,
  getNeuralCacheBindings,
  type GPUNeuralKeyValueCacheState
} from './neural-cache-layout';

export type GPUNeuralKeyValueCacheOutput = {
  /** Keys, values and the live length in `cache.status.count`. */
  cache: GPUNeuralKeyValueCacheState;
  /** complete certifies the requested mutation. overflow means the requested append did not fit. */
  status: Required<GPUCompletenessStatusPort> & Pick<GPUOverflowStatusPort, 'overflow'>;
};

type GPUNeuralKeyValueCacheBaseProps = {
  id?: string;
  device: Device;
  output: GPUNeuralKeyValueCacheOutput;
};

export type GPUNeuralKeyValueCacheProps = GPUNeuralKeyValueCacheBaseProps &
  (
    | {
        operation: 'append';
        /** Defaults to one token; the whole batch must fit to update the cache. */
        tokenCount?: number;
        /** [keyValueHeadCount, tokenCount, queryWidth] */
        key: NeuralFloatView;
        /** [keyValueHeadCount, tokenCount, valueWidth] */
        inputValues: NeuralFloatView;
      }
    | {
        operation: 'rewind';
        /** Requested retained prefix length. Zero clears the live prefix. */
        rewindCount: GraphDataView<'uint32'>;
      }
  );

/**
 * Appends caller-produced rows to persistent K/V storage or shortens the live prefix.
 * Failed mutations leave all state unchanged. Rewind leaves the inaccessible key/value tail
 * in place. Compile-time: operation, shapes and append token count. Per-frame: view contents.
 * Order updates and readers of one cache on the same queue. No views are allocated or destroyed.
 */
export class GPUNeuralKeyValueCache implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly views: Readonly<Record<string, GraphDataView>>;
  private readonly append?: {
    bindings: readonly ReturnType<typeof neuralBinding>[];
    invocationCount: number;
    body: string;
  };
  private readonly publish: {
    bindings: readonly ReturnType<typeof neuralBinding>[];
    body: string;
  };

  constructor(props: GPUNeuralKeyValueCacheProps) {
    const constructionProps: GPUNeuralKeyValueCacheBaseProps & {
      operation: GPUNeuralKeyValueCacheProps['operation'];
      key?: NeuralFloatView;
      inputValues?: NeuralFloatView;
      tokenCount?: number;
      rewindCount?: GraphDataView<'uint32'>;
    } = props;
    const {
      id = 'neural-key-value-cache',
      device,
      output,
      operation,
      key,
      inputValues,
      tokenCount = 1,
      rewindCount
    } = captureConstructionFields(constructionProps, [
      'id',
      'device',
      'output',
      'operation',
      'key',
      'inputValues',
      'tokenCount',
      'rewindCount'
    ]);
    validateRequirement(
      id,
      operation === 'append' || operation === 'rewind',
      'operation must be append or rewind'
    );
    validateRequirement(id, Boolean(output), 'output must supply cache and status');
    const fields = captureConstructionFields(output, ['cache', 'status']);
    const cache = captureNeuralCache(id, fields.cache);
    const {capacity, keyValueHeadCount, queryWidth, valueWidth} = cache;
    const state = getNeuralCacheBindings(id, cache, 'read_write');
    validateRequirement(
      id,
      Boolean(fields.status) && typeof fields.status === 'object',
      'output.status must supply complete and overflow'
    );
    const status = captureWritableStatusFields(id, fields.status, ['complete', 'overflow']);
    const complete = neuralBinding(
      id,
      'output.status.complete',
      status.complete,
      'uint32',
      1,
      'read_write'
    );
    const overflow = neuralBinding(
      id,
      'output.status.overflow',
      status.overflow,
      'uint32',
      1,
      'read_write'
    );
    const publishBindings = [state.count, complete, overflow];
    const inputs: Record<string, GraphDataView> = {};
    let update: string;

    if (operation === 'append') {
      validateRequirement(id, key !== undefined, 'key must supply a packed float32 view');
      validateRequirement(
        id,
        inputValues !== undefined,
        'inputValues must supply a packed float32 view'
      );
      validateCapacity(id, 'tokenCount', tokenCount, 1, capacity);
      const appendKeyLength = neuralElementCount(
        id,
        'key element count',
        keyValueHeadCount,
        tokenCount,
        queryWidth
      );
      const appendValueLength = neuralElementCount(
        id,
        'inputValues element count',
        keyValueHeadCount,
        tokenCount,
        valueWidth
      );
      const appendKey = neuralBinding(id, 'key', key, 'float32', appendKeyLength, 'read', 'newKey');
      const appendValues = neuralBinding(
        id,
        'inputValues',
        inputValues,
        'float32',
        appendValueLength,
        'read',
        'newValues'
      );
      inputs['key'] = key;
      inputs['inputValues'] = inputValues;
      const fits = `oldCount <= ${capacity - tokenCount}u`;
      this.append = {
        bindings: [
          {...state.count, access: 'read'},
          state.key,
          state.values,
          appendKey,
          appendValues
        ],
        invocationCount: Math.max(appendKeyLength, appendValueLength),
        body: `
  let oldCount = cacheCount[cacheCountOffset];
  if (!(${fits})) { return; }
  if (index < ${appendKeyLength}u) {
    let head = index / ${tokenCount * queryWidth}u;
    let withinHead = index % ${tokenCount * queryWidth}u;
    let destination = (head * ${capacity}u + oldCount) * ${queryWidth}u + withinHead;
    key[keyOffset + destination] = newKey[newKeyOffset + index];
  }
  if (index < ${appendValueLength}u) {
    let head = index / ${tokenCount * valueWidth}u;
    let withinHead = index % ${tokenCount * valueWidth}u;
    let destination = (head * ${capacity}u + oldCount) * ${valueWidth}u + withinHead;
    inputValues[inputValuesOffset + destination] = newValues[newValuesOffset + index];
  }`
      };
      update = `
  let succeeded = ${fits};
  let capacityExceeded = !succeeded;
  if (succeeded) { cacheCount[cacheCountOffset] = oldCount + ${tokenCount}u; }`;
    } else {
      validateRequirement(id, rewindCount !== undefined, 'rewindCount must supply one uint32 word');
      inputs['rewindCount'] = rewindCount;
      publishBindings.push(neuralBinding(id, 'rewindCount', rewindCount, 'uint32', 1));
      update = `
  let requested = rewindCount[rewindCountOffset];
  let succeeded = oldCount <= ${capacity}u && requested <= oldCount;
  let capacityExceeded = false;
  if (succeeded) { cacheCount[cacheCountOffset] = requested; }`;
    }

    const outputs = {
      'cache.key': cache.key,
      'cache.values': cache.values,
      'cache.status.count': cache.status.count,
      'output.status.complete': status.complete,
      'output.status.overflow': status.overflow
    };
    validateDecodeBindings(id, device, inputs, outputs);
    validateDecodeDispatch(
      id,
      device,
      this.append?.invocationCount ?? 1,
      NEURAL_WORKGROUP_SIZE,
      Math.max(publishBindings.length, this.append?.bindings.length ?? 0)
    );
    this.device = device;
    this.id = id;
    this.views = {...inputs, ...outputs};
    this.estimatedCommandNodeCount = this.append ? 2 : 1;
    this.publish = {
      bindings: publishBindings,
      body: `
  let oldCount = cacheCount[cacheCountOffset];
  ${update}
  complete[completeOffset] = select(0u, 1u, succeeded);
  overflow[overflowOffset] = select(0u, 1u, capacityExceeded);`
    };
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>) {
    const {id, append, publish} = this;
    validateRequirement(id, graph.device === this.device, 'graph.device must match device');
    validateGraphChunkBindingRanges(graph, id, this.views);
    const nodes = [];
    if (append) {
      nodes.push(
        createWGSLKernelNode(graph, {
          ...append,
          id: `${id}-append`,
          operation: id,
          workgroupSize: NEURAL_WORKGROUP_SIZE
        })
      );
    }
    // Count is read by every append lane, so publish it only in a subsequent dispatch.
    nodes.push(
      createWGSLKernelNode(graph, {
        ...publish,
        id: `${id}-publish`,
        operation: id,
        invocationCount: 1,
        workgroupSize: NEURAL_WORKGROUP_SIZE
      })
    );
    return nodes;
  }
}
