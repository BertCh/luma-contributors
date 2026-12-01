// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotSpaceTimeTemporalContext} from '../space-time-tests/space-time-construction';
import type {GPUSpaceTimeHawkesProps} from './gpu-space-time-hawkes';
import type {SpaceTimeHawkesOperationProps} from './gpu-space-time-hawkes-operation';

type HawkesProps = GPUSpaceTimeHawkesProps | SpaceTimeHawkesOperationProps;

export const HAWKES_FIELDS = [
  'id',
  'positions',
  'times',
  'parameters',
  'spatialContext',
  'temporalContext',
  'maximumIterations',
  'maximumParents',
  'output'
] as const satisfies readonly (keyof HawkesProps)[];

export const HAWKES_OUTPUT_FIELDS = [
  'estimates',
  'logLikelihood',
  'fittedLogLikelihood',
  'backgroundProbability',
  'status'
] as const satisfies readonly (keyof HawkesProps['output'])[];

export const HAWKES_STATUS_FIELDS = [
  'converged',
  'iterationLimitReached',
  'iterationCount',
  'candidateOverflow',
  'invalidCount',
  'approximation'
] as const satisfies readonly (keyof NonNullable<HawkesProps['output']['status']>)[];

type HawkesSnapshotInput = Pick<HawkesProps, Exclude<(typeof HAWKES_FIELDS)[number], 'output'>> & {
  rowCount?: number;
  output: Pick<HawkesProps['output'], Exclude<(typeof HAWKES_OUTPUT_FIELDS)[number], 'status'>> & {
    status?: Pick<
      NonNullable<HawkesProps['output']['status']>,
      (typeof HAWKES_STATUS_FIELDS)[number] | 'maximumIterations'
    >;
  };
};

type HawkesStatusSnapshot<Status, StatusKeys> = Status extends object
  ? Readonly<Pick<Status, Extract<keyof Status, StatusKeys>>>
  : Status;

type HawkesOutputSnapshot<Output, StatusKeys> = {
  readonly [Field in keyof Output as Field extends (typeof HAWKES_OUTPUT_FIELDS)[number]
    ? Field
    : never]: Field extends 'status'
    ? HawkesStatusSnapshot<Output[Field], StatusKeys>
    : Output[Field];
};

export type HawkesConstructionSnapshot<Props, StatusKeys> = {
  readonly [Field in keyof Props as Field extends (typeof HAWKES_FIELDS)[number] | 'rowCount'
    ? Field
    : never]: Field extends 'output'
    ? HawkesOutputSnapshot<Props[Field], StatusKeys>
    : Field extends 'spatialContext'
      ? ReturnType<typeof snapshotConstructionSpatialContext> | undefined
      : Field extends 'temporalContext'
        ? ReturnType<typeof snapshotSpaceTimeTemporalContext> | undefined
        : Props[Field];
};

/** Capture only declared construction options; parameter/data buffers remain live. @internal */
export function snapshotSpaceTimeHawkesProps<Props extends HawkesSnapshotInput>(
  props: Props
): HawkesConstructionSnapshot<Props, (typeof HAWKES_STATUS_FIELDS)[number]>;
export function snapshotSpaceTimeHawkesProps(props: HawkesSnapshotInput) {
  const captured = captureConstructionFields(props, HAWKES_FIELDS);
  const output = captureConstructionFields(captured.output, HAWKES_OUTPUT_FIELDS);
  const status = output.status;
  return Object.freeze({
    ...captured,
    ...('rowCount' in props ? {rowCount: props.rowCount} : {}),
    spatialContext:
      captured.spatialContext && snapshotConstructionSpatialContext(captured.spatialContext),
    temporalContext:
      captured.temporalContext && snapshotSpaceTimeTemporalContext(captured.temporalContext),
    output: Object.freeze({
      ...output,
      status: status && captureConstructionFields(status, HAWKES_STATUS_FIELDS)
    })
  });
}
