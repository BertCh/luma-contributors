// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_POSE_RECORD_LAYOUT,
  GPU_QUATERNION_POSE_RECORD_LAYOUT
} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  GPUPoseRecordConvert,
  MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT,
  type GPUPoseRecordConvertMode
} from '../../../src/analysis-core/contracts/gpu-pose-record-convert';
import type {KernelAuditCase} from '../kernel-audit/kernel-audit-context';

const AUDIT_MODES: readonly GPUPoseRecordConvertMode[] = [
  'matrixToQuaternion',
  'quaternionToMatrix',
  'invert'
];

/** Declaration-only maximal batches, one per shader variant. The harness allocates no storage. */
export const POSE_RECORD_CONVERT_AUDIT_CASES: readonly KernelAuditCase[] = AUDIT_MODES.map(
  mode => ({
    exportName: 'GPUPoseRecordConvert',
    name: `${mode} at the maximum pose count`,
    build: context => {
      const poseCount = MAXIMUM_GPU_POSE_RECORD_CONVERT_COUNT;
      const matrixWords = GPU_POSE_RECORD_LAYOUT.wordCount;
      const quaternionWords = GPU_QUATERNION_POSE_RECORD_LAYOUT.wordCount;
      const inputWords = mode === 'quaternionToMatrix' ? quaternionWords : matrixWords;
      const outputWords = mode === 'matrixToQuaternion' ? quaternionWords : matrixWords;
      context.graph.add(
        new GPUPoseRecordConvert({
          mode,
          poseCount,
          records: context.view('float32', poseCount * inputWords),
          output: {
            records: context.view('float32', poseCount * outputWords),
            rowStatus: context.view('uint32', poseCount)
          }
        })
      );
    }
  })
);
