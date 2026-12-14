// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {GPUNeuralFlashAttention} from '../../analysis-core/neural-kernels/index';
import {
  getMobileSAMCommandNodes,
  MobileSAMProgram,
  preflightMobileSAMProgram,
  type MobileSAMBindings,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';

// Shared attention fits 16 keys of width 96 in the WebGPU minimum 16 KiB workgroup.
const ATTENTION_TILE_KEYS = 16;
const ATTENTION_MINIMUM_WORKGROUP_BYTES = 16384;
const ATTENTION_MAXIMUM_HEAD_WIDTH = 96;
const ATTENTION_SUMMARY_WORDS = 3;
// Seven 256-wide key/value pairs fit with the reduction scratch in 16 KiB.
const VIDEO_ATTENTION_MINIMUM_TILE_KEYS = 7;
const VIDEO_ATTENTION_MAXIMUM_HEAD_WIDTH = 256;

type AttentionShape = {
  windowCount: number;
  headCount: number;
  queryCount: number;
  keyCount: number;
  headWidth: number;
};
type Attention = AttentionShape & {
  kind: 'attention';
  name: string;
  query: MobileSAMTensor;
  key: MobileSAMTensor;
  values: MobileSAMTensor;
  result: MobileSAMTensor;
  complete: MobileSAMTensor<'uint32'>;
  queryChunkRows: number;
  mask?: MobileSAMTensor;
};
type Sum = {
  kind: 'sum';
  name: string;
  source: MobileSAMTensor<'uint32'>;
  result: MobileSAMTensor<'uint32'>;
};
type DeferredStep = Attention | Sum;

/** Extends the shared SAM graph plan at sites that need batched attention or a sum reduction. */
export class SAM2Program extends MobileSAMProgram {
  readonly deferred = new Map<number, DeferredStep[]>();
  readonly attentionCompletes: MobileSAMTensor<'uint32'>[] = [];

  private append(step: DeferredStep) {
    const index = this.steps.length;
    const steps = this.deferred.get(index) ?? [];
    steps.push(step);
    this.deferred.set(index, steps);
  }

  attention(
    name: string,
    shape: AttentionShape,
    query: MobileSAMTensor,
    key: MobileSAMTensor,
    values: MobileSAMTensor,
    video?: {queryChunkRows: number; mask?: MobileSAMTensor}
  ) {
    const result = this.allocate(name, query.length, 'float32');
    const queryChunkRows = Math.min(shape.queryCount, video?.queryChunkRows ?? shape.queryCount);
    const chunkCount = Math.ceil(shape.queryCount / queryChunkRows);
    const complete = this.allocate(`${name}-complete`, chunkCount, 'uint32');
    this.append({
      kind: 'attention',
      name,
      ...shape,
      query,
      key,
      values,
      result,
      complete,
      queryChunkRows,
      mask: video?.mask
    });
    if (chunkCount === 1) {
      this.attentionCompletes.push(complete);
    } else {
      const invalid = this.allocate(`${name}-invalid-chunks`, chunkCount, 'uint32');
      this.kernel(
        invalid.name,
        {complete},
        {invalid},
        chunkCount,
        /* wgsl */ `
        invalid[invalidOffset + index] = u32(complete[completeOffset + index] != 1u);
      `
      );
      const anyInvalid = this.reduce(`${name}-any-invalid-chunks`, invalid);
      const certificate = this.allocate(`${name}-all-complete`, 1, 'uint32');
      this.kernel(
        certificate.name,
        {anyInvalid},
        {certificate},
        1,
        /* wgsl */ `
        certificate[certificateOffset] = u32(anyInvalid[anyInvalidOffset] == 0u);
      `
      );
      this.attentionCompletes.push(certificate);
    }
    return result;
  }

  sum(name: string, source: MobileSAMTensor<'uint32'>) {
    const result = this.allocate(name, 1, 'uint32');
    this.append({kind: 'sum', name, source, result});
    return result;
  }

  override get estimatedCommandNodeCount() {
    let count = super.estimatedCommandNodeCount;
    for (const steps of this.deferred.values()) {
      for (const step of steps) {
        count +=
          step.kind === 'sum'
            ? 4
            : Math.ceil(step.queryCount / step.queryChunkRows) *
              (3 + Math.ceil(Math.log2(step.keyCount)));
      }
    }
    return count;
  }
}

export function preflightSAM2Program(
  id: string,
  device: Device,
  program: SAM2Program,
  bindings: MobileSAMBindings
) {
  validateCommandNodeBudget(id, program.estimatedCommandNodeCount);
  preflightMobileSAMProgram(id, device, program, bindings);
  for (const steps of program.deferred.values()) {
    for (const step of steps) {
      if (step.kind !== 'attention') continue;
      const {name, windowCount, headCount, queryCount, keyCount, headWidth, queryChunkRows} = step;
      const wide = headWidth > ATTENTION_MAXIMUM_HEAD_WIDTH;
      if (wide || queryChunkRows < queryCount || step.mask) {
        validateRequirement(
          id,
          windowCount === 1 && headCount === 1,
          `${name} video attention must have one window and one head`
        );
      }
      validateMaximumCount(id, `${name} head width`, headWidth, VIDEO_ATTENTION_MAXIMUM_HEAD_WIDTH);
      validateMaximumCount(
        id,
        `${name} workgroup storage bytes`,
        ATTENTION_MINIMUM_WORKGROUP_BYTES,
        device.limits.maxComputeWorkgroupStorageSize,
        'maxComputeWorkgroupStorageSize'
      );
      const tileCount = Math.ceil(
        keyCount / (wide ? VIDEO_ATTENTION_MINIMUM_TILE_KEYS : ATTENTION_TILE_KEYS)
      );
      if (tileCount <= 1) continue;
      const summaryByteLength =
        windowCount *
        headCount *
        queryChunkRows *
        tileCount *
        (headWidth + ATTENTION_SUMMARY_WORDS) *
        Float32Array.BYTES_PER_ELEMENT;
      validateMaximumCount(
        id,
        `${name} summary byteLength`,
        summaryByteLength,
        device.limits.maxBufferSize
      );
      validateGPUStorageBindingByteLength(
        device,
        id,
        `${name} summary`,
        summaryByteLength,
        'use a device with a larger storage binding'
      );
    }
  }
}

export function getSAM2CommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  device: Device,
  program: SAM2Program,
  bindings: MobileSAMBindings
): readonly GPUCommandNode<Parameters>[] {
  validateRequirement(
    id,
    graph.device === device,
    'graph.device must match the construction device'
  );
  validateGraphChunkBindingRanges(graph, id, bindings);
  const resident = {...bindings};
  for (const tensor of program.scratch) {
    resident[tensor.name] = createTransientView(
      graph,
      `${id}-${tensor.name}`,
      tensor.format,
      tensor.length
    );
  }
  const resolve = <Format extends 'float32' | 'uint32'>(tensor: MobileSAMTensor<Format>) =>
    resident[tensor.name] as GraphDataView<Format>;
  const nodes: GPUCommandNode<Parameters>[] = [];
  let first = 0;
  const lowerShared = (end: number) => {
    if (end === first) return;
    const shared = new MobileSAMProgram();
    shared.steps.push(...program.steps.slice(first, end));
    for (const [group, tensor] of program.weightGroups) shared.weightGroups.set(group, tensor);
    nodes.push(...getMobileSAMCommandNodes(graph, id, device, shared, resident));
    first = end;
  };
  for (const [index, steps] of program.deferred) {
    lowerShared(index);
    for (const step of steps) {
      if (step.kind === 'sum') {
        nodes.push(
          ...new GPUReduction({
            id: `${id}-${step.name}`,
            operation: 'sum',
            input: resolve(step.source),
            output: resolve(step.result)
          }).getCommandNodes(graph)
        );
      } else {
        const slice = <Format extends 'float32' | 'uint32'>(
          tensor: MobileSAMTensor<Format>,
          firstWord: number,
          length: number
        ) => {
          const view = resolve(tensor);
          return firstWord === 0 && length === view.length
            ? view
            : graph.createDataView(view.buffer, {
                format: tensor.format,
                byteOffset: view.byteOffset + firstWord * Float32Array.BYTES_PER_ELEMENT,
                length
              });
        };
        let previousChunk: string | undefined;
        for (let firstRow = 0; firstRow < step.queryCount; firstRow += step.queryChunkRows) {
          const queryCount = Math.min(step.queryChunkRows, step.queryCount - firstRow);
          const firstWord = firstRow * step.headWidth;
          const length = queryCount * step.headWidth * step.headCount * step.windowCount;
          const chunk = firstRow / step.queryChunkRows;
          const chunkNodes = new GPUNeuralFlashAttention({
            id: `${id}-${step.name}${step.complete.length > 1 ? `-chunk-${chunk}` : ''}`,
            device,
            batchSize: step.windowCount,
            headCount: step.headCount,
            queryCount,
            keyCount: step.keyCount,
            queryWidth: step.headWidth,
            valueWidth: step.headWidth,
            query: slice(step.query, firstWord, length),
            key: resolve(step.key),
            inputValues: resolve(step.values),
            ...(step.mask && {
              mask: {values: resolve(step.mask), shape: [1, 1, 1, step.keyCount] as const}
            }),
            output: {
              values: slice(step.result, firstWord, length),
              status: {complete: slice(step.complete, chunk, 1)}
            }
          }).getCommandNodes(graph);
          // Finish each query chunk before allocating the next chunk's live tile summaries.
          for (const node of chunkNodes) {
            nodes.push(
              previousChunk
                ? {...node, dependsOn: [...(node.dependsOn ?? []), previousChunk]}
                : node
            );
          }
          previousChunk = chunkNodes[chunkNodes.length - 1].id;
        }
      }
    }
  }
  lowerShared(program.steps.length);
  return nodes;
}
