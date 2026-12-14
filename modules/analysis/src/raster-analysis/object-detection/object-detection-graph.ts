// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralMatMul,
  type GPUNeuralActivationKind
} from '../../analysis-core/neural-kernels/index';
import {getDepthLayerNormBody} from '../monocular-depth/monocular-depth-kernels';
import type {ImageObjectDetectionWeightLayout} from './object-detection-parameters';

export type DetectionFloatView = GraphDataView<'float32'>;
type DetectionBinding = readonly [
  name: string,
  view: GraphDataView,
  access?: 'read' | 'read_write' | 'atomic'
];

export class ObjectDetectionGraph<Parameters> {
  readonly nodes: GPUCommandNode<Parameters>[] = [];
  private readonly tensors = new Map<string, DetectionFloatView>();
  private serial = 0;

  constructor(
    readonly graph: GPUCommandGraph<Parameters>,
    private readonly id: string,
    private readonly layout: ImageObjectDetectionWeightLayout,
    private readonly buffers: readonly DetectionFloatView[],
    private readonly namespace = id
  ) {}

  name(stage: string): string {
    return `${this.namespace}-${stage}-${this.serial++}`;
  }

  floats(name: string, length: number): DetectionFloatView {
    return createContributorTransientView(this.graph, this.name(name), 'float32', length);
  }

  integers(name: string, length: number): GraphDataView<'uint32'> {
    return createContributorTransientView(this.graph, this.name(name), 'uint32', length);
  }

  weight(name: string): DetectionFloatView {
    const existing = this.tensors.get(name);
    if (existing) return existing;
    const {buffer, offset, shape} = this.layout.tensors[name];
    const shard = this.buffers[buffer];
    const tensor = this.graph.createDataView(shard.buffer, {
      format: 'float32',
      byteOffset: shard.byteOffset + offset * 4,
      length: shape.reduce((size, axis) => size * axis, 1)
    });
    this.tensors.set(name, tensor);
    return tensor;
  }

  slice(source: DetectionFloatView, start: number, length: number): DetectionFloatView {
    return this.graph.createDataView(source.buffer, {
      format: 'float32',
      byteOffset: source.byteOffset + start * 4,
      length
    });
  }

  dispatch(
    name: string,
    invocationCount: number,
    bindings: readonly DetectionBinding[],
    body: string,
    declarations?: string,
    workgroupSize = 64,
    guardIndex = true
  ): void {
    this.nodes.push(
      createWGSLKernelNode(this.graph, {
        id: this.name(name),
        operation: this.id,
        invocationCount,
        bindings: bindings.map(([binding, view, access]) =>
          getWGSLKernelBinding(binding, view, access)
        ),
        body,
        declarations,
        workgroupSize,
        guardIndex
      })
    );
  }

  write(
    name: string,
    length: number,
    bindings: readonly DetectionBinding[],
    body: string,
    declarations?: string
  ): DetectionFloatView {
    const destination = this.floats(name, length);
    this.dispatch(
      name,
      length,
      [...bindings, ['destination', destination, 'read_write']],
      body,
      declarations
    );
    return destination;
  }

  add(producer: GPUCommandNodeProducer<Parameters>): void {
    this.nodes.push(...producer.getCommandNodes(this.graph));
  }

  recordNeuralStatus(status: GraphDataView<'uint32'>, invalid: GraphDataView<'uint32'>): void {
    this.dispatch(
      'check-neural-status',
      1,
      [
        ['complete', status],
        ['invalid', invalid, 'atomic']
      ],
      'if (complete[completeOffset] == 0u) { atomicOr(&invalid[invalidOffset], 1u); }'
    );
  }

  linear(
    name: string,
    source: DetectionFloatView,
    dimensions: readonly [rows: number, inputWidth: number, outputWidth: number],
    invalid: GraphDataView<'uint32'>,
    activation: GPUNeuralActivationKind = 'identity',
    hasBias = true
  ): DetectionFloatView {
    const [rowCount, innerWidth, columnCount] = dimensions;
    const values = this.floats('linear-values', rowCount * columnCount);
    const complete = this.integers('linear-complete', 1);
    this.add(
      new GPUNeuralMatMul({
        id: this.name('linear'),
        device: this.graph.device,
        output: {values, status: {complete}},
        rowCount,
        innerWidth,
        columnCount,
        left: source,
        right: {format: 'float32', values: this.weight(`${name}.weight`)},
        bias: hasBias ? this.weight(`${name}.bias`) : undefined,
        activation
      })
    );
    this.recordNeuralStatus(complete, invalid);
    return values;
  }

  normalize(
    name: string,
    source: DetectionFloatView,
    rows: number,
    width: number,
    epsilon: '1e-5' | '1e-6',
    residual?: DetectionFloatView
  ): DetectionFloatView {
    const sum = residual ? this.sum(source, residual) : source;
    const destination = this.floats('norm-values', rows * width);
    this.dispatch(
      'layer-norm',
      rows,
      [
        ['source', sum],
        ['gain', this.weight(`${name}.weight`)],
        ['shift', this.weight(`${name}.bias`)],
        ['destination', destination, 'read_write']
      ],
      getDepthLayerNormBody(width, 0).replace('sqrt(1e-6)', `sqrt(${epsilon})`)
    );
    return destination;
  }

  sum(first: DetectionFloatView, second: DetectionFloatView): DetectionFloatView {
    return this.write(
      'residual-sum',
      first.length,
      [
        ['first', first],
        ['second', second]
      ],
      'destination[destinationOffset + index] = first[firstOffset + index] + second[secondOffset + index];'
    );
  }

  boxHead(
    name: string,
    source: DetectionFloatView,
    rows: number,
    width: number,
    invalid: GraphDataView<'uint32'>
  ): DetectionFloatView {
    const first = this.linear(`${name}.layers.0`, source, [rows, width, width], invalid, 'relu');
    const second = this.linear(`${name}.layers.1`, first, [rows, width, width], invalid, 'relu');
    return this.linear(`${name}.layers.2`, second, [rows, width, 4], invalid);
  }
}
