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
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_PERCEPTION_METRIC_INSTANCES,
  MAXIMUM_PERCEPTION_METRIC_ROWS
} from './perception-metrics-parameters';

/** Bounds clip declaration and matches the object trajectories' maximum clip length. */
export const MAXIMUM_PERCEPTION_MASK_LABEL_FRAME_COUNT = 256;

export type GPUPerceptionMaskLabel = {
  /** Slot in a common clip-wide object table. Omit intentionally absent objects from a frame's list. */
  slot: number;
  /** One SAM-style logit per pixel. Finite logits at least the smallest normal float32 are foreground. */
  maskLogits: GraphDataView<'float32'>;
  /** The mask is usable only when this producer certificate is exactly one. */
  complete: GPUStatusScalar;
};

export type GPUPerceptionMaskLabelStackProps = {
  id?: string;
  cellCount: number;
  objectCount: number;
  /** One list in frame order. A slot can appear at most once in each list. */
  frames: readonly (readonly GPUPerceptionMaskLabel[])[];
  /** Optional whole-mask-clip producer certificate. */
  inputComplete?: GPUStatusScalar;
  output: {
    /** Packed [frame, y, x]. Highest eligible logit wins, with ties going to the lowest slot. */
    labels: GraphDataView<'uint32'>;
    /** One only when the supplied clip and every listed mask are certified. */
    status: {complete: GPUStatusScalar};
  };
};

/**
 * Builds a single resident clip of exclusive labels from per-frame mask producers.
 * Shape, slots and views are fixed at declaration. Logits and certificates can change on replay.
 */
export class GPUPerceptionMaskLabelStack implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUPerceptionMaskLabelStackProps;
  private readonly ports: Record<string, GraphDataView | undefined>;

  constructor({
    id = 'gpu-perception-mask-label-stack',
    cellCount,
    objectCount,
    frames,
    inputComplete,
    output
  }: GPUPerceptionMaskLabelStackProps) {
    validateRequirement(
      id,
      output != null && output.status != null,
      'output must supply labels and status.complete'
    );
    const {
      labels,
      status: {complete}
    } = output;
    const identity = {id, contributor: 'GPUPerceptionMaskLabelStack'};
    validateCapacity(
      id,
      'frames.length',
      frames.length,
      1,
      MAXIMUM_PERCEPTION_MASK_LABEL_FRAME_COUNT
    );
    validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_PERCEPTION_METRIC_ROWS);
    validateCapacity(id, 'objectCount', objectCount, 0, MAXIMUM_PERCEPTION_METRIC_INSTANCES);
    const labelCount = frames.length * cellCount;
    validateCapacity(
      id,
      'frames.length * cellCount',
      labelCount,
      1,
      MAXIMUM_PERCEPTION_METRIC_ROWS
    );
    validateSinglePackedView(labels, ['uint32'], identity, 'output.labels');
    validateViewLength(id, 'output.labels', labels, labelCount);
    validateSinglePackedView(complete, ['uint32'], identity, 'output.status.complete');
    validateViewLength(id, 'output.status.complete', complete, 1);
    const inputs: Record<string, GraphDataView> = {};
    if (inputComplete !== undefined) {
      validateSinglePackedView(inputComplete, ['uint32'], identity, 'inputComplete');
      validateViewLength(id, 'inputComplete', inputComplete, 1);
      inputs['inputComplete'] = inputComplete;
    }
    const capturedFrames = frames.map((frame, frameIndex) => {
      validateCapacity(id, `frames[${frameIndex}].length`, frame.length, 0, objectCount);
      const slots = new Set<number>();
      return frame
        .map(({slot, maskLogits, complete: maskComplete}, maskIndex) => {
          const path = `frames[${frameIndex}][${maskIndex}]`;
          validateCapacity(id, `${path}.slot`, slot, 0, objectCount - 1);
          validateRequirement(id, !slots.has(slot), `${path}.slot must be unique within its frame`);
          slots.add(slot);
          validateSinglePackedView(maskLogits, ['float32'], identity, `${path}.maskLogits`);
          validateViewLength(id, `${path}.maskLogits`, maskLogits, cellCount);
          validateSinglePackedView(maskComplete, ['uint32'], identity, `${path}.complete`);
          validateViewLength(id, `${path}.complete`, maskComplete, 1);
          inputs[`${path}.maskLogits`] = maskLogits;
          inputs[`${path}.complete`] = maskComplete;
          return {slot, maskLogits, complete: maskComplete};
        })
        .sort((first, second) => first.slot - second.slot);
    });
    const outputs = {'output.labels': labels, 'output.status.complete': complete};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    this.id = id;
    this.estimatedCommandNodeCount =
      1 + frames.length + capturedFrames.reduce((sum, frame) => sum + frame.length, 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.ports = {...inputs, ...outputs};
    this.props = {
      cellCount,
      objectCount,
      frames: capturedFrames,
      inputComplete,
      output: {labels, status: {complete}}
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id} = this;
    const {
      cellCount,
      frames,
      inputComplete,
      output: {
        labels,
        status: {complete}
      }
    } = this.props;
    validateGraphChunkBindingRanges(graph, id, this.ports);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'bestLogit',
      cellCount * Float32Array.BYTES_PER_ELEMENT,
      'reduce cellCount'
    );
    const bestLogit = createContributorTransientView(
      graph,
      `${id}-internal-best-logit`,
      'float32',
      cellCount
    );
    const binding = getWGSLKernelBinding;
    const operation = 'GPUPerceptionMaskLabelStack';
    const nodes = [
      createWGSLKernelNode(graph, {
        id: `${id}-initialize-status`,
        operation,
        invocationCount: 1,
        bindings: [
          binding('clipComplete', complete, 'read_write'),
          ...(inputComplete ? [binding('inputComplete', inputComplete)] : [])
        ],
        body: inputComplete
          ? 'clipComplete[clipCompleteOffset] = u32(inputComplete[inputCompleteOffset] == 1u);'
          : 'clipComplete[clipCompleteOffset] = 1u;'
      })
    ];
    for (const [frameIndex, masks] of frames.entries()) {
      const labelBase = frameIndex * cellCount;
      const writable = [
        binding('labels', labels, 'read_write'),
        binding('bestLogit', bestLogit, 'read_write')
      ];
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-clear-${frameIndex}`,
          operation,
          invocationCount: cellCount,
          bindings: writable,
          declarations: 'override LABEL_BASE: u32;',
          constants: {LABEL_BASE: labelBase},
          body: /* wgsl */ `
          labels[labelsOffset + LABEL_BASE + index] = ${GPU_BACKGROUND_LABEL}u;
          bestLogit[bestLogitOffset + index] = 0.0;`
        })
      );
      for (const {slot, maskLogits, complete: maskComplete} of masks) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-frame-${frameIndex}-slot-${slot}`,
            operation,
            invocationCount: cellCount,
            bindings: [
              ...writable,
              binding('logits', maskLogits),
              binding('maskComplete', maskComplete),
              binding('clipComplete', complete, 'read_write')
            ],
            declarations: IS_FINITE_VALUE_WGSL + 'override LABEL_BASE: u32; override SLOT: u32;',
            constants: {LABEL_BASE: labelBase, SLOT: slot},
            body: /* wgsl */ `
            if (maskComplete[maskCompleteOffset] != 1u) {
              if (index == 0u) { clipComplete[clipCompleteOffset] = 0u; }
              return;
            }
            let logit = logits[logitsOffset + index];
            let bestWord = bestLogitOffset + index;
            // Ignore subnormals consistently on devices with or without flush-to-zero.
            if (isFiniteValue(logit) && logit >= bitcast<f32>(0x00800000u) && logit > bestLogit[bestWord]) {
              bestLogit[bestWord] = logit;
              labels[labelsOffset + LABEL_BASE + index] = SLOT;
            }`
          })
        );
      }
    }
    return nodes;
  }
}
