// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

type SegmentSnapInputFields = [
  'id',
  'spatialContext',
  'positions',
  'lineOffsets',
  'referencePositions'
];
type SegmentSnapPolicyFields = [
  'tolerance',
  'maximumVerticesPerLine',
  'searchStructure',
  'candidateCapacity',
  'candidateOverflowPolicy',
  'output'
];
type SegmentSnapFields =
  | readonly [...SegmentSnapInputFields, ...SegmentSnapPolicyFields]
  | readonly [
      ...SegmentSnapInputFields,
      'rowCount',
      'referenceCount',
      'lineCount',
      ...SegmentSnapPolicyFields
    ];

type SegmentSnapConstruction = Partial<
  Record<Exclude<SegmentSnapFields[number], 'spatialContext' | 'output'>, unknown>
> & {
  spatialContext?: GPUSpatialContext;
  output: {
    positions: unknown;
    sourceEdges: unknown;
    counts: unknown;
    validity?: unknown;
    issueCode?: unknown;
    candidateOverflow?: unknown;
    status?: {candidateOverflow?: unknown};
  };
};

type SegmentSnapOutput<Props extends SegmentSnapConstruction> = Readonly<
  Pick<Props['output'], Exclude<keyof SegmentSnapConstruction['output'], 'status'>> & {
    status?: Readonly<Pick<NonNullable<Props['output']['status']>, 'candidateOverflow'>>;
  }
>;

type SegmentSnapSpatialContext<Props extends SegmentSnapConstruction> = Props extends {
  spatialContext: infer Context;
}
  ? {
      spatialContext:
        | ReturnType<typeof snapshotConstructionSpatialContext>
        | Extract<Context, undefined>;
    }
  : {spatialContext?: ReturnType<typeof snapshotConstructionSpatialContext>};

type SegmentSnapSnapshot<
  Props extends SegmentSnapConstruction,
  Fields extends SegmentSnapFields
> = Fields extends SegmentSnapFields
  ? Readonly<
      Pick<Props, Exclude<Fields[number], 'spatialContext' | 'output'>> &
        SegmentSnapSpatialContext<Props> & {output: SegmentSnapOutput<Props>}
    >
  : never;

/** Capture validated policy and port maps without cloning caller-owned graph views. @internal */
export function snapshotSegmentSnapConstruction<
  Props extends SegmentSnapConstruction,
  const Fields extends SegmentSnapFields
>(props: Props, fields: Fields): SegmentSnapSnapshot<Props, Fields>;
export function snapshotSegmentSnapConstruction<Props extends SegmentSnapConstruction>(
  props: Props,
  fields: SegmentSnapFields
) {
  const snapshot = captureConstructionFields(props, fields);
  const output = captureConstructionFields(snapshot.output, [
    'positions',
    'sourceEdges',
    'counts',
    'validity',
    'issueCode',
    'candidateOverflow',
    'status'
  ]);
  return Object.freeze({
    ...snapshot,
    ...(snapshot.spatialContext
      ? {spatialContext: snapshotConstructionSpatialContext(snapshot.spatialContext)}
      : {}),
    output: Object.freeze({
      ...output,
      ...(output.status
        ? {status: captureConstructionFields(output.status, ['candidateOverflow'])}
        : {})
    })
  });
}
