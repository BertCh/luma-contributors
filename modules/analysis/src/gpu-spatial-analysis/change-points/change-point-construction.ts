// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

type ChangePointOutputDescriptor = {
  statistic?: unknown;
  changeSlice?: unknown;
  pValues?: unknown;
  changePointCount?: unknown;
  changePoints?: unknown;
  requiredChangePointCounts?: unknown;
  optimalCost?: unknown;
  status?: {overflow?: unknown};
};

type ChangePointDescriptor = {
  id?: string;
  values?: unknown;
  parameters?: unknown;
  layout?: unknown;
  cellCount?: number;
  sliceCount?: number;
  cost?: unknown;
  maximumChangePoints?: number;
  output: ChangePointOutputDescriptor;
};

const CHANGE_POINT_FIELDS = [
  'id',
  'values',
  'parameters',
  'layout',
  'cellCount',
  'sliceCount',
  'cost',
  'maximumChangePoints',
  'output'
] as const satisfies readonly (keyof ChangePointDescriptor)[];

const CHANGE_POINT_OUTPUT_FIELDS = [
  'statistic',
  'changeSlice',
  'pValues',
  'changePointCount',
  'changePoints',
  'requiredChangePointCounts',
  'optimalCost',
  'status'
] as const satisfies readonly (keyof ChangePointOutputDescriptor)[];

const CHANGE_POINT_STATUS_FIELDS = ['overflow'] as const satisfies readonly (keyof NonNullable<
  ChangePointOutputDescriptor['status']
>)[];

type ChangePointStatusSnapshot<Status> = Status extends object
  ? Readonly<Pick<Status, Extract<keyof Status, (typeof CHANGE_POINT_STATUS_FIELDS)[number]>>>
  : Status;

type ChangePointOutputSnapshot<Output> = {
  readonly [Field in keyof Output as Extract<
    Field,
    (typeof CHANGE_POINT_OUTPUT_FIELDS)[number]
  >]: Field extends 'status' ? ChangePointStatusSnapshot<Output[Field]> : Output[Field];
};

type ChangePointConstructionSnapshot<Props> = {
  readonly [Field in keyof Props as Extract<
    Field,
    (typeof CHANGE_POINT_FIELDS)[number]
  >]: Field extends 'output' ? ChangePointOutputSnapshot<Props[Field]> : Props[Field];
};

/** Captures direct and named-operation descriptors, preserving GPU view identities. @internal */
export function snapshotChangePointProps<Props extends ChangePointDescriptor>(
  props: Props
): ChangePointConstructionSnapshot<Props> {
  const captured = captureConstructionFields(props, CHANGE_POINT_FIELDS);
  const output = captureConstructionFields(captured.output, CHANGE_POINT_OUTPUT_FIELDS);
  return Object.freeze({
    ...captured,
    output: Object.freeze({
      ...output,
      ...(output.status
        ? {status: captureConstructionFields(output.status, CHANGE_POINT_STATUS_FIELDS)}
        : {})
    })
  }) as ChangePointConstructionSnapshot<Props>;
}
