// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUTrajectoryThinningOutput} from './gpu-trajectory-thinning';
import type {TrajectoryThinningOperationProps} from './gpu-trajectory-thinning-operation';

const THINNING_STATUS_FIELDS = ['count', 'overflow', 'requiredCount', 'candidateOverflow'] as const;
type ThinningStatusField = (typeof THINNING_STATUS_FIELDS)[number];
type ThinningOutput = GPUTrajectoryThinningOutput | TrajectoryThinningOperationProps['output'];

/** @internal Capture declared destinations and status fields. */
// Typed callers provide a complete status. Older untyped callers can reach the empty fallback and
// still receive the existing constructor diagnostics in the direct and named forms.
export function snapshotThinningOutput<Output extends ThinningOutput>(
  id: string,
  input: Output
): Pick<
  Output,
  'sourceRows' | 'sourceSelectionMask' | 'trackOffsets' | 'positions' | 'timestamps'
> & {
  status: Readonly<Pick<Output['status'], ThinningStatusField>>;
};
export function snapshotThinningOutput<Output extends ThinningOutput>(id: string, input: Output) {
  const output = captureConstructionFields(input, [
    'sourceRows',
    'sourceSelectionMask',
    'trackOffsets',
    'status',
    'positions',
    'timestamps'
  ]);
  validateRequirement(id, output.sourceRows !== undefined, 'output.sourceRows is required');
  const {status} = output;
  const emptyStatus: Partial<Record<ThinningStatusField, never>> = {};
  return {
    ...output,
    status:
      status == null
        ? captureConstructionFields(emptyStatus, THINNING_STATUS_FIELDS)
        : captureConstructionFields(status, THINNING_STATUS_FIELDS)
  };
}
