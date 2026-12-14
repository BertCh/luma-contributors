// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {VertexFormat} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ERFC_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPUNeuralFlashAttention,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm
} from '../../analysis-core/neural-kernels/index';
import type {GPUFlorence2Weights} from './florence2-weights';

export type Florence2FloatView = GraphDataView<'float32'>;
export type Florence2UintView = GraphDataView<'uint32'>;
export type Florence2Binding = Parameters<typeof getWGSLKernelBinding>;
type Tensor = {values: Florence2FloatView; rows: number; width: number};

/** Model-local graph declaration helpers. All tensor storage has a single graph owner. */
export class Florence2Nodes<Parameters> {
  readonly nodes: GPUCommandNode<Parameters>[] = [];
  readonly complete: Florence2UintView;
  readonly kernelComplete: Florence2UintView;
  readonly epsilon: Florence2FloatView;
  private sequence = 0;

  constructor(
    readonly graph: GPUCommandGraph<Parameters>,
    private readonly id: string,
    readonly weights: GPUFlorence2Weights
  ) {
    this.complete = this.scratch('complete', 'uint32', 1);
    this.kernelComplete = this.scratch('kernel-complete', 'uint32', 1);
    this.epsilon = this.scratch('layer-norm-epsilon', 'float32', 1);
    this.kernel(
      'epsilon',
      1,
      [['destination', this.epsilon, 'read_write']],
      'destination[destinationOffset] = 0.00001;'
    );
  }

  name(label: string): string {
    return `${this.id}-internal-${this.sequence++}-${label}`;
  }

  scratch<Format extends VertexFormat>(label: string, format: Format, length: number) {
    return createContributorTransientView(this.graph, this.name(label), format, length);
  }

  float(label: string, length: number): Florence2FloatView {
    return this.scratch(label, 'float32', length);
  }

  kernel(
    label: string,
    invocationCount: number,
    bindings: Florence2Binding[],
    body: string,
    declarations?: string
  ) {
    this.nodes.push(
      createWGSLKernelNode(this.graph, {
        id: this.name(label),
        operation: 'Florence2',
        invocationCount,
        bindings: bindings.map(binding => getWGSLKernelBinding(...binding)),
        body,
        declarations
      })
    );
  }

  weight(name: string): Florence2FloatView {
    return this.weights[name];
  }

  output(values: Florence2FloatView) {
    return {values, status: {complete: this.kernelComplete}};
  }

  add(producer: GPUCommandNodeProducer<Parameters>): void {
    this.nodes.push(...producer.getCommandNodes(this.graph));
    this.kernel(
      'accumulate-complete',
      1,
      [
        ['stageComplete', this.kernelComplete],
        ['complete', this.complete, 'read_write']
      ],
      'complete[completeOffset] &= stageComplete[stageCompleteOffset];'
    );
  }

  linear(
    source: Tensor,
    name: string,
    width: number,
    options: {residual?: Florence2FloatView; projection?: boolean} = {}
  ): Tensor {
    const {rows} = source;
    const result = {values: this.float('linear', rows * width), rows, width};
    const {projection, residual} = options;
    this.add(
      new GPUNeuralMatMul({
        id: this.name('linear'),
        device: this.graph.device,
        rowCount: rows,
        columnCount: width,
        innerWidth: source.width,
        left: source.values,
        right: {format: 'float32', values: this.weight(projection ? name : `${name}.weight`)},
        transposeRight: !projection,
        bias: projection ? undefined : this.weight(`${name}.bias`),
        residual,
        output: this.output(result.values)
      })
    );
    return result;
  }

  normalize(source: Tensor, name: string, residual?: Florence2FloatView): Tensor {
    const {rows, width} = source;
    const result = {...source, values: this.float('normalize', rows * width)};
    this.add(
      new GPUNeuralResidualLayerNorm({
        id: this.name('normalize'),
        device: this.graph.device,
        rowCount: rows,
        width,
        input: source.values,
        residual,
        scale: this.weight(`${name}.weight`),
        shift: this.weight(`${name}.bias`),
        parameters: this.epsilon,
        output: this.output(result.values)
      })
    );
    return result;
  }

  feedForward(
    source: Tensor,
    first: string,
    second: string,
    width: number,
    residual?: Florence2FloatView
  ): Tensor {
    const hidden = this.linear(source, first, width);
    const values = this.float('gelu', hidden.rows * width);
    this.kernel(
      'gelu',
      hidden.rows * width,
      [
        ['source', hidden.values],
        ['destination', values, 'read_write']
      ],
      `
        let value = source[sourceOffset + index];
        destination[destinationOffset + index] = value * (0.5 * erfcValue(-value * 0.7071067811865476));
      `,
      ERFC_VALUE_WGSL
    );
    return this.linear({...hidden, values}, second, source.width, {residual});
  }

  attention(
    batchSize: number,
    headCount: number,
    queryCount: number,
    keyCount: number,
    headWidth: number,
    query: Florence2FloatView,
    key: Florence2FloatView,
    values: Florence2FloatView
  ): Florence2FloatView {
    const result = this.float('attention', batchSize * headCount * queryCount * headWidth);
    this.add(
      new GPUNeuralFlashAttention({
        id: this.name('attention'),
        device: this.graph.device,
        output: this.output(result),
        batchSize,
        headCount,
        queryCount,
        keyCount,
        queryWidth: headWidth,
        valueWidth: headWidth,
        query,
        key,
        inputValues: values
      })
    );
    return result;
  }

  moveHeads(source: Tensor, headCount: number, toHeadMajor: boolean): Tensor {
    const {rows, width} = source;
    const headWidth = width / headCount;
    if (rows === 1 || headCount === 1) return source;
    const values = this.float('attention-layout', rows * width);
    this.kernel(
      'attention-layout',
      rows * width,
      [
        ['source', source.values],
        ['destination', values, 'read_write']
      ],
      `
      let channel = index % ${width}u;
      let row = index / ${width}u;
      let headIndex = channel / ${headWidth}u;
      let headChannel = channel % ${headWidth}u;
      let headMajor = (headIndex * ${rows}u + row) * ${headWidth}u + headChannel;
      destination[destinationOffset + ${toHeadMajor ? 'headMajor' : 'index'}] =
        source[sourceOffset + ${toHeadMajor ? 'index' : 'headMajor'}];
    `
    );
    return {...source, values};
  }
}
