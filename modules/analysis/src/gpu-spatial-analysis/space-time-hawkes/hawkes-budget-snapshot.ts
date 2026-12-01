// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
import {
  HAWKES_FIELDS,
  HAWKES_OUTPUT_FIELDS,
  HAWKES_STATUS_FIELDS,
  snapshotSpaceTimeHawkesProps,
  type HawkesConstructionSnapshot
} from './space-time-hawkes-construction';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpaceTimeHawkesProps} from './gpu-space-time-hawkes';
import type {SpaceTimeHawkesOperationProps} from './gpu-space-time-hawkes-operation';

const HAWKES_BUDGET_STATUS_FIELDS = [...HAWKES_STATUS_FIELDS, 'maximumIterations'] as const;
type HawkesBudgetProps = GPUSpaceTimeHawkesProps | SpaceTimeHawkesOperationProps;

/** Capture the additive budget diagnostic along with the established declared-field snapshot. @internal */
export function snapshotHawkesBudgetProps<Props extends HawkesBudgetProps>(
  props: Props
): HawkesConstructionSnapshot<Props, (typeof HAWKES_BUDGET_STATUS_FIELDS)[number]>;
export function snapshotHawkesBudgetProps(props: HawkesBudgetProps) {
  // Capture getters on their original receiver once, including inherited/non-enumerable fields.
  const fields = captureConstructionFields(props, HAWKES_FIELDS);
  const output = captureConstructionFields(fields.output, HAWKES_OUTPUT_FIELDS);
  const status =
    output.status && captureConstructionFields(output.status, HAWKES_BUDGET_STATUS_FIELDS);
  const captured = snapshotSpaceTimeHawkesProps({
    ...fields,
    ...('rowCount' in props ? {rowCount: props.rowCount} : {}),
    output: {...output, status}
  });
  return Object.freeze({
    ...captured,
    output: Object.freeze({
      ...captured.output,
      status:
        status &&
        Object.freeze({...captured.output.status, maximumIterations: status.maximumIterations})
    })
  });
}
