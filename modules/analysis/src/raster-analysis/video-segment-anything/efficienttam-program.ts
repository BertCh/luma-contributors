// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GPUNeuralFlashAttention} from '../../analysis-core/neural-kernels/index';
import {
  getMobileSAMCommandNodes,
  MobileSAMProgram,
  type MobileSAMBindings,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';

type Attention = {
  step: number;
  name: string;
  query: MobileSAMTensor;
  key: MobileSAMTensor;
  value: MobileSAMTensor;
  result: MobileSAMTensor;
  rows: number;
  keys: number;
  width: number;
  batches: number;
  heads: number;
  chunkRows: number;
  complete: MobileSAMTensor<'uint32'>;
  mask?: MobileSAMTensor;
};

const SELF_ATTENTION_QUERY_CHUNK = 32;
// At minimum WebGPU workgroup memory, four queries leave room in the transient budget
// for graph allocation reuse as well as the two live summaries.
const CROSS_ATTENTION_QUERY_CHUNK = 4;

export class EfficientTAMProgram extends MobileSAMProgram {
  private readonly attentions: Attention[] = [];
  readonly invalidAttention = this.allocate('invalid-neural-attention', 1, 'uint32');

  attend(
    name: string,
    query: MobileSAMTensor,
    key: MobileSAMTensor,
    value: MobileSAMTensor,
    rows: number,
    keys: number,
    width: number,
    batches: number,
    heads: number,
    mask?: MobileSAMTensor
  ) {
    const result = this.allocate(name, batches * heads * rows * width, 'float32');
    const chunkRows = mask
      ? CROSS_ATTENTION_QUERY_CHUNK
      : batches === 1 && heads === 1
        ? SELF_ATTENTION_QUERY_CHUNK
        : rows;
    const complete = this.allocate(`${name}-completeness`, Math.ceil(rows / chunkRows), 'uint32');
    const hasPreviousAttention = this.attentions.length !== 0;
    this.attentions.push({
      step: this.steps.length,
      name,
      query,
      key,
      value,
      result,
      rows,
      keys,
      width,
      batches,
      heads,
      chunkRows,
      complete,
      mask
    });
    const failure = this.invalidAttention;
    this.kernel(
      `${name}-collect-completeness`,
      {complete},
      {failure},
      1,
      /* wgsl */ `
      var invalid = ${hasPreviousAttention ? 'failure[failureOffset]' : '0u'};
      for (var chunk = 0u; chunk < ${complete.length}u; chunk++) {
        invalid |= u32(complete[completeOffset + chunk] != 1u);
      }
      failure[failureOffset] = invalid;
    `
    );
    return result;
  }

  override get estimatedCommandNodeCount() {
    // A tile contains at least one key; the shared primitive publishes one finite-result certificate
    // per query slice alongside its dispatch and bounded binary merge tree.
    return (
      super.estimatedCommandNodeCount +
      this.attentions.reduce(
        (sum, attention) =>
          sum +
          Math.ceil(attention.rows / attention.chunkRows) *
            (8 + Math.ceil(Math.log2(attention.keys))),
        0
      )
    );
  }

  lower<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    id: string,
    device: Device,
    bindings: MobileSAMBindings
  ): readonly GPUCommandNode<Parameters>[] {
    const resident: MobileSAMBindings = {...bindings};
    for (const tensor of this.scratch) {
      resident[tensor.name] = createContributorTransientView(
        graph,
        `${id}-${tensor.name}`,
        tensor.format,
        tensor.length
      );
    }

    const floatView = (tensor: MobileSAMTensor) =>
      resident[tensor.name] as GraphDataView<'float32'>;
    const slice = (tensor: MobileSAMTensor, first: number, length: number) => {
      const view = floatView(tensor);
      return first === 0 && length === view.length
        ? view
        : graph.createDataView(view.buffer, {
            format: 'float32',
            byteOffset: view.byteOffset + first * 4,
            length
          });
    };

    // Construct all attention slices before declaring any commands so the shared kernel can
    // preflight its own tile layouts and device limits.
    const stages = this.attentions.map(attention => {
      const {
        name,
        query,
        key,
        value,
        result,
        rows,
        keys,
        width,
        batches,
        heads,
        chunkRows,
        complete,
        mask
      } = attention;
      return Array.from({length: Math.ceil(rows / chunkRows)}, (_, chunk) => {
        const first = chunk * chunkRows;
        const count = Math.min(chunkRows, rows - first);
        const length = batches * heads * count * width;
        const certificates = resident[complete.name] as GraphDataView<'uint32'>;
        return new GPUNeuralFlashAttention({
          id: `${id}-${name}-${chunk}`,
          device,
          batchSize: batches,
          headCount: heads,
          queryCount: count,
          keyCount: keys,
          queryWidth: width,
          valueWidth: width,
          query: slice(query, first * width, length),
          key: floatView(key),
          inputValues: floatView(value),
          mask: mask ? {values: floatView(mask), shape: [1, 1, 1, keys]} : undefined,
          output: {
            values: slice(result, first * width, length),
            status: {
              complete: graph.createDataView(certificates.buffer, {
                format: 'uint32',
                byteOffset: certificates.byteOffset + chunk * 4,
                length: 1
              })
            }
          }
        });
      });
    });

    const lowerSteps = (first: number, end: number) => {
      if (first === end) return [];
      const part = new MobileSAMProgram();
      const ports: MobileSAMBindings = {};
      const take = (tensor: MobileSAMTensor<'float32' | 'uint32'>) => {
        ports[tensor.name] = resident[tensor.name];
      };
      for (const step of this.steps.slice(first, end)) {
        part.steps.push(step);
        switch (step.kind) {
          case 'kernel':
            for (const tensor of [...Object.values(step.reads), ...Object.values(step.writes)])
              take(tensor);
            break;
          case 'multiply': {
            const weight = this.weightTensor(step.weight);
            part.weightGroups.set(step.weight.group, weight);
            take(weight);
            take(step.input);
            take(step.result);
            break;
          }
          case 'reduce':
            take(step.input);
            take(step.result);
            break;
          case 'add':
            take(step.input);
            take(step.residual);
            take(step.result);
            break;
        }
      }
      return getMobileSAMCommandNodes(graph, id, device, part, ports);
    };

    const nodes: GPUCommandNode<Parameters>[] = [];
    let first = 0;
    for (const [stage, attention] of this.attentions.entries()) {
      nodes.push(...lowerSteps(first, attention.step));
      let previousSlice: string | undefined;
      for (const producer of stages[stage]) {
        const sliceNodes = producer.getCommandNodes(graph);
        // The status publisher depends on the final merge. Its completion ends the slice's
        // scratch lifetime before the next slice's tile dispatch can start in a later wave.
        for (const node of sliceNodes) {
          nodes.push(
            previousSlice
              ? {
                  ...node,
                  dependsOn: [...(node.dependsOn ?? []), previousSlice]
                }
              : node
          );
        }
        previousSlice = sliceNodes[sliceNodes.length - 1].id;
      }
      first = attention.step;
    }
    nodes.push(...lowerSteps(first, this.steps.length));
    return nodes;
  }
}
