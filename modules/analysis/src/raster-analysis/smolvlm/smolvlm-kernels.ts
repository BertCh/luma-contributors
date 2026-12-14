// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeuralMatMul} from '../../analysis-core/neural-kernels/index';
import {SMOLVLM_WORD_BYTES, SMOLVLM_WORKGROUP_SIZE} from './smolvlm-parameters';
import {preflightSmolVLMStorage} from './smolvlm-weights';

export const SMOLVLM_COUNT = 0;
export const SMOLVLM_HEALTH = 1;
export const SMOLVLM_STOPPED = 2;
export const SMOLVLM_STATE_WORDS = 3;

export type SmolVLMFloatView = GraphDataView<'float32'>;
export type SmolVLMUintView = GraphDataView<'uint32'>;
export type SmolVLMKernelContext<Parameters> = ReturnType<
  typeof createSmolVLMKernelContext<Parameters>
>;

export function smolVLMFloatSlice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: SmolVLMFloatView,
  first: number,
  length: number
) {
  if (first === 0 && length === view.length) return view;
  return graph.createDataView(view.buffer, {
    format: 'float32',
    byteOffset: view.byteOffset + first * SMOLVLM_WORD_BYTES,
    length
  });
}

export function createSmolVLMKernelContext<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  scope: string,
  weights: ReadonlyMap<string, SmolVLMFloatView>,
  state: SmolVLMUintView
) {
  const {device} = graph;
  const nodes: GPUCommandNode<Parameters>[] = [];
  let ordinal = 0;
  const name = (label: string) => `${id}-${scope}-${ordinal++}-${label}`;
  const allocate = <Format extends 'float32' | 'uint32'>(
    label: string,
    format: Format,
    length: number
  ) => {
    preflightSmolVLMStorage(device, id, label, length * SMOLVLM_WORD_BYTES);
    return createContributorTransientView(graph, name(`internal-${label}`), format, length);
  };
  const floats = (label: string, length: number) => allocate(label, 'float32', length);
  const uints = (label: string, length = 1) => allocate(label, 'uint32', length);
  function kernel(label: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) {
    nodes.push(
      createWGSLKernelNode(graph, {
        workgroupSize: SMOLVLM_WORKGROUP_SIZE,
        ...props,
        id: name(label),
        operation: id
      })
    );
  }

  const complete = uints('kernel-complete');
  const weight = (tensor: string) => weights.get(tensor)!;

  function check(status: SmolVLMUintView) {
    kernel('accumulate-completeness', {
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('state', state, 'read_write'),
        getWGSLKernelBinding('stageComplete', status)
      ],
      body: `state[stateOffset + ${SMOLVLM_HEALTH}u] &= u32(stageComplete[stageCompleteOffset] == 1u);`
    });
  }

  function checked(producer: GPUCommandNodeProducer<Parameters>, status = complete) {
    nodes.push(...producer.getCommandNodes(graph));
    check(status);
  }

  function matrix(
    label: string,
    input: SmolVLMFloatView,
    rowCount: number,
    columnCount: number,
    tensor: string,
    options: {bias?: boolean; residual?: SmolVLMFloatView; activation?: 'gelu'} = {}
  ) {
    const values = floats(label, rowCount * columnCount);
    checked(
      new GPUNeuralMatMul({
        id: name(label),
        device,
        rowCount,
        innerWidth: input.length / rowCount,
        columnCount,
        left: input,
        right: {format: 'float32', values: weight(`${tensor}.weight`)},
        transposeRight: true,
        bias: options.bias ? weight(`${tensor}.bias`) : undefined,
        residual: options.residual,
        activation: options.activation,
        output: {values, status: {complete}}
      })
    );
    return values;
  }

  /** Reorder [position, head, channel] and [head, position, channel] without changing values. */
  function permuteHeads(
    label: string,
    input: SmolVLMFloatView,
    rowCount: number,
    headCount: number,
    width: number,
    toHeadMajor: boolean
  ) {
    if (rowCount === 1 || headCount === 1) return input;
    const values = floats(label, input.length);
    const outerCount = toHeadMajor ? rowCount : headCount;
    const innerCount = toHeadMajor ? headCount : rowCount;
    kernel(label, {
      invocationCount: input.length,
      bindings: [
        getWGSLKernelBinding('inputValues', input),
        getWGSLKernelBinding('values', values, 'read_write')
      ],
      body: `
  let channel = index % ${width}u;
  let row = index / ${width}u;
  let source = (row % ${outerCount}u * ${innerCount}u + row / ${outerCount}u) * ${width}u + channel;
  values[valuesOffset + index] = inputValues[inputValuesOffset + source];`
    });
    return values;
  }

  return {
    graph,
    device,
    nodes,
    name,
    floats,
    uints,
    kernel,
    state,
    complete,
    weight,
    check,
    checked,
    matrix,
    permuteHeads
  };
}
