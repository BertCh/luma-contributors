// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_BACKGROUND_LABEL} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_METRIC_ROWS
} from './perception-metrics-parameters';

export type GPUPerceptionLabelMaskStackProps = {
  id?: string;
  /** Row-major label image. Zero is a slot, and the shared missing label marks background. */
  labels: GraphDataView<'uint32'>;
  /** Number of slot-indexed binary planes to write. */
  objectCount: number;
  /** Instance-major uint32 mask stack with labels.length cells per plane. */
  output: GraphDataView<'uint32'>;
};

/**
 * Adapts shared slot labels to binary mask planes for mask IoU or point containment.
 * Mode and shapes are fixed at construction. Label contents can change on replay.
 */
export class GPUPerceptionLabelMaskStack implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly labels: GraphDataView<'uint32'>;
  private readonly output: GraphDataView<'uint32'>;

  constructor({
    id = 'perception-label-mask-stack',
    labels,
    objectCount,
    output
  }: GPUPerceptionLabelMaskStackProps) {
    validateSinglePackedView(labels, ['uint32'], `${id} labels`, id);
    validateSinglePackedView(output, ['uint32'], `${id} output`, id);
    validateCapacity(id, 'labels.length', labels.length, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
    validateCapacity(id, 'objectCount', objectCount, 0, MAXIMUM_PERCEPTION_METRIC_INSTANCES);
    const stackLength = labels.length * objectCount;
    validateCapacity(
      id,
      'labels.length * objectCount',
      stackLength,
      0,
      MAXIMUM_PERCEPTION_METRIC_ROWS
    );
    validateViewLength(id, 'output', output, stackLength);
    validateGraphOutputsDisjointFromInputs(id, {output}, {labels});
    this.id = id;
    this.labels = labels;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, labels, output} = this;
    if (!output.length) {
      validateGraphViewsBelongToGraph(id, graph, [labels, output]);
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, {labels, output});
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-expand`,
        operation: 'GPUPerceptionLabelMaskStack',
        invocationCount: output.length,
        bindings: [
          getWGSLKernelBinding('labels', labels),
          getWGSLKernelBinding('masks', output, 'read_write')
        ],
        declarations: 'override CELL_COUNT: u32;',
        constants: {CELL_COUNT: labels.length},
        body: /* wgsl */ `
        let label = labels[labelsOffset + index % CELL_COUNT];
        let slot = index / CELL_COUNT;
        masks[masksOffset + index] = u32(label != ${GPU_BACKGROUND_LABEL}u && label == slot);`
      })
    ];
  }
}
