// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateOption} from '../kernels/analysis-validation-error';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../kernels/wgsl-kernel-nodes';
import {GPU_POSE_RECORD_LAYOUT, GPU_QUATERNION_POSE_RECORD_LAYOUT} from './camera-geometry';
import {getPoseRecordConvertKernel} from './pose-record-convert-kernels';

export {GPU_POSE_RECORD_CONVERT_ROW_STATUS} from './pose-record-convert-kernels';

const OPERATION = 'GPUPoseRecordConvert';
const MODES = ['matrixToQuaternion', 'quaternionToMatrix', 'invert'] as const;

/** The longest record must fit in one default WebGPU storage binding. */
export const MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT = Math.floor(
  getCoreBindingElementLimit(Float32Array.BYTES_PER_ELEMENT) / GPU_POSE_RECORD_LAYOUT.wordCount
);

export type GPUPoseRecordConvertMode = (typeof MODES)[number];

export type GPUPoseRecordConvertOutput = {
  /** Caller-owned packed float32 destination, exactly poseCount records in the result layout. */
  records: GraphDataView<'float32'>;
  /** One GPU_POSE_RECORD_CONVERT_ROW_STATUS code per pose. */
  rowStatus: GraphDataView<'uint32'>;
};

export type GPUPoseRecordConvertProps = {
  id?: string;
  /** Packed source-to-target poses in the format selected by mode. */
  records: GraphDataView<'float32'>;
  /** Converts the representation, or inverts the direction of a matrix record. */
  mode: GPUPoseRecordConvertMode;
  poseCount: number;
  output: GPUPoseRecordConvertOutput;
};

/**
 * Converts or inverts a batch of local metric rigid transforms in one GPU pass. The two
 * format conversions preserve the direction. Inversion swaps source and target. The
 * 7-word format is (qx, qy, qz, qw, tx, ty, tz). Matrix-to-quaternion chooses nonnegative w,
 * then a positive largest axis component for exact half turns (ties prefer x, y, then z).
 * Matrix validation checks both rows and columns. Quaternion validation uses the squared norm
 * after truncating component magnitudes to multiples of 2^-24. Inversion bounds every input
 * and output translation component by 2^125 metres to keep float32 dot products finite.
 * A row that fails validation produces NaNs and `invalidInput`.
 *
 * Compile-time: id, mode, poseCount and view shapes. Per-frame: all view contents.
 * Empty batches declare no work. The caller owns all buffers and names the frame direction.
 */
export class GPUPoseRecordConvert implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<
    Omit<GPUPoseRecordConvertProps, 'output'> & {output: Readonly<GPUPoseRecordConvertOutput>}
  >;

  constructor(inputProps: GPUPoseRecordConvertProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'records',
      'mode',
      'poseCount',
      'output'
    ]);
    const id = props.id ?? 'pose-record-convert';
    this.id = id;
    const {records, mode, poseCount} = props;
    validateOption(id, 'mode', mode, MODES);
    validateCapacity(id, 'poseCount', poseCount, 0, MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT);
    validateRequirement(
      id,
      typeof props.output === 'object' && props.output !== null,
      'output must supply records and rowStatus'
    );
    const output = captureConstructionFields(props.output, ['records', 'rowStatus']);
    const matrixWords = GPU_POSE_RECORD_LAYOUT.wordCount;
    const quaternionWords = GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount;
    const inputWordCount = mode === 'quaternionToMatrix' ? quaternionWords : matrixWords;
    const outputWordCount = mode === 'matrixToQuaternion' ? quaternionWords : matrixWords;
    const identity = {id, contributor: OPERATION};
    validateSinglePackedView(records, ['float32'], identity, 'records');
    validateSinglePackedView(output.records, ['float32'], identity, 'output.records');
    validateSinglePackedView(output.rowStatus, ['uint32'], identity, 'output.rowStatus');
    validateViewLength(id, 'records', records, poseCount * inputWordCount);
    validateViewLength(id, 'output.records', output.records, poseCount * outputWordCount);
    validateViewLength(id, 'output.rowStatus', output.rowStatus, poseCount);
    if (poseCount > 0) {
      const outputs = {'output.records': output.records, 'output.rowStatus': output.rowStatus};
      validateGraphOutputsDisjointFromInputs(id, outputs, {records});
      validateDisjointWritableViews(id, outputs);
    }
    this.props = Object.freeze({id, records, mode, poseCount, output});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {records, mode, poseCount, output} = props;
    if (poseCount === 0) {
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, {
      records,
      'output.records': output.records,
      'output.rowStatus': output.rowStatus
    });
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-convert`,
        operation: OPERATION,
        variant: mode,
        bindings: [
          {name: 'inputRecords', view: records, type: 'f32', access: 'read'},
          {name: 'convertedRecords', view: output.records, type: 'f32', access: 'read_write'},
          {name: 'rowStatus', view: output.rowStatus, type: 'u32', access: 'read_write'}
        ],
        invocationCount: poseCount,
        ...getPoseRecordConvertKernel(mode)
      })
    ];
  }
}
