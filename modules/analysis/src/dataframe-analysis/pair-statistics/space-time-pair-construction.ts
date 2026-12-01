// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

/** Capture caller frame getters before passing plain fields to the shared deep-copy helper. */
function snapshotPairSpatialContext(context: GPUSpatialContext): GPUSpatialContext {
  const captured = captureConstructionFields(context, [
    'coordinateSpace',
    'metric',
    'units',
    'sphereRadius',
    'ellipsoid',
    'edgeModel',
    'datum',
    'gridFamily',
    'gridResolution',
    'frame'
  ]);
  return snapshotConstructionSpatialContext({
    ...captured,
    ...(captured.frame
      ? {
          frame: captureConstructionFields(captured.frame, [
            'id',
            'kind',
            'origin',
            'crs',
            'signature',
            'unit',
            'axisOrder',
            'areaOfUse',
            'anchor',
            'precision'
          ])
        }
      : {})
  });
}

/** Capture temporal metadata, including calendar steps, without copying any live data. */
function snapshotSpaceTimeTemporalContext(context: GPUTemporalContext): GPUTemporalContext {
  const captured = captureConstructionFields(context, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const axis = captured.axis;
  // Preserve invalid declarations for the named temporal-context validator to reject.
  if (!axis) return captured;
  const capturedKind = captureConstructionFields(axis, ['kind']);
  const kind = capturedKind.kind;
  if (kind !== 'regular' && kind !== 'irregular') return captured;
  if (kind === 'irregular') return Object.freeze({...captured, axis: Object.freeze({kind})});
  const capturedStep = captureConstructionFields(
    axis as Extract<GPUTemporalContext['axis'], {kind: 'regular'}>,
    ['step']
  );
  const step = capturedStep.step;
  return Object.freeze({
    ...captured,
    axis: Object.freeze({
      kind,
      step:
        step && typeof step === 'object'
          ? captureConstructionFields(step, ['calendarUnit', 'interval'])
          : step
    })
  });
}

type SpaceTimePairInput = {
  gridSize: readonly [number, number];
  spatialContext?: GPUSpatialContext;
  temporalContext?: GPUTemporalContext;
  output: object;
};

type TupleContains<
  Keys extends readonly PropertyKey[],
  Key extends PropertyKey
> = Keys extends readonly [infer Head, ...infer Tail extends readonly PropertyKey[]]
  ? [Head] extends [Key]
    ? true
    : TupleContains<Tail, Key>
  : false;

type PairFieldTuple<Keys extends readonly PropertyKey[]> = Keys &
  (false extends TupleContains<Keys, 'gridSize'> | TupleContains<Keys, 'output'>
    ? never
    : unknown) &
  (number extends Keys['length'] ? never : unknown);

type NormalizedPairKey = 'gridSize' | 'spatialContext' | 'temporalContext' | 'output';

function capturePairFields<
  Props extends SpaceTimePairInput,
  const Keys extends readonly (keyof Props)[]
>(
  props: Props,
  fields: PairFieldTuple<Keys>
): Readonly<
  Pick<Props, Keys[number] | 'gridSize' | 'output'> &
    Partial<Pick<SpaceTimePairInput, 'spatialContext' | 'temporalContext'>>
>;
function capturePairFields<
  Props extends SpaceTimePairInput,
  const Keys extends readonly (keyof Props)[]
>(props: Props, fields: Keys & (number extends Keys['length'] ? never : unknown)) {
  return captureConstructionFields<Props, Keys>(props, fields);
}

function capturePairGridSize<Width extends number, Height extends number>(
  gridSize: readonly [Width, Height]
) {
  return Object.freeze([...gridSize] as const);
}

/** @internal Capture topology and metadata, retaining the live graph views and their buffers. */
export function snapshotSpaceTimePairProps<
  Props extends SpaceTimePairInput,
  const Keys extends readonly (keyof Props)[],
  const OutputKeys extends readonly (keyof Props['output'])[]
>(
  props: Props,
  fields: PairFieldTuple<Keys>,
  outputFields: OutputKeys & (number extends OutputKeys['length'] ? never : unknown)
): Readonly<
  Omit<Pick<Props, Keys[number]>, NormalizedPairKey> & {
    gridSize: readonly [Props['gridSize'][0], Props['gridSize'][1]];
    spatialContext: Readonly<GPUSpatialContext> | undefined;
    temporalContext: Readonly<GPUTemporalContext> | undefined;
    output: Readonly<Pick<Props['output'], OutputKeys[number]>>;
  }
> {
  const captured = capturePairFields<Props, Keys>(props, fields);
  return Object.freeze({
    ...captured,
    gridSize: capturePairGridSize<Props['gridSize'][0], Props['gridSize'][1]>(captured.gridSize),
    spatialContext: captured.spatialContext && snapshotPairSpatialContext(captured.spatialContext),
    temporalContext:
      captured.temporalContext && snapshotSpaceTimeTemporalContext(captured.temporalContext),
    output: captureConstructionFields<Props['output'], OutputKeys>(captured.output, outputFields)
  });
}
