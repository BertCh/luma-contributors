// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  isGraphDataView,
  isGraphVectorView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

import {
  captureConstructionFieldSubset,
  captureConstructionFields,
  isRootObjectPrototype,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';

const NEIGHBORHOOD_STATUS_FIELDS = ['overflow', 'candidateOverflow', 'complete'] as const;
const NEIGHBORHOOD_WEIGHTS_FIELDS = ['offsets', 'neighbors', 'status'] as const;
const CONDITIONING_FIELDS = [
  'indices',
  'values',
  'mask',
  'neighborhoods',
  'neighborCount',
  'neighborhoodOffsets',
  'status'
] as const;
const METADATA_FIELDS = [
  'covariance',
  'coregionalization',
  'coregionalizationModels',
  'means',
  'grid',
  'indexBounds',
  'indexGridSize',
  'temporalContext',
  'queryTemporalContext'
] as const;

/** Option wrappers may expose inherited or non-enumerable getters; capture each once. */
function getInterpolationObjectFields(value: object): string[] {
  const fields = new Set<string>();
  for (
    let prototype: object | null = value;
    prototype && !isRootObjectPrototype(prototype);
    prototype = Object.getPrototypeOf(prototype)
  ) {
    for (const field of Object.getOwnPropertyNames(prototype)) {
      if (field !== 'constructor') fields.add(field);
    }
  }
  return [...fields];
}

/** Capture plain option metadata recursively; this is never applied to a graph view or buffer. */
function snapshotInterpolationMetadata(value: unknown): unknown {
  if (Array.isArray(value)) {
    return Object.freeze(value.map(item => snapshotInterpolationMetadata(item)));
  }
  if (ArrayBuffer.isView(value)) return structuredClone(value);
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const captured = captureConstructionFieldSubset(record, getInterpolationObjectFields(record));
    return Object.freeze(
      Object.fromEntries(
        Object.entries(captured).map(([key, item]) => [key, snapshotInterpolationMetadata(item)])
      )
    );
  }
  return value;
}

type CapturedPorts<Ports, Fields> = Ports extends object
  ? Readonly<Pick<Ports, Extract<keyof Ports, Fields>>>
  : Ports;

type CapturedOutputStatus<Status, Fields> = Status extends GraphDataView | GraphVectorView
  ? Status
  : [Fields] extends [never]
    ? Status
    : CapturedPorts<Status, Fields>;

type CapturedOutput<Ports, StatusFields> = {
  readonly [Field in keyof Ports]: Field extends 'status'
    ? CapturedOutputStatus<Ports[Field], StatusFields>
    : Ports[Field];
};

type NeighborhoodStatusField = (typeof NEIGHBORHOOD_STATUS_FIELDS)[number];

type CapturedWeightsPorts<Ports> = {
  readonly [Field in keyof Ports]: Field extends 'status'
    ? CapturedPorts<Ports[Field], NeighborhoodStatusField>
    : Ports[Field];
};

type CapturedMetadataArray<Elements extends readonly unknown[]> = {
  readonly [Index in keyof Elements]: CapturedMetadata<Elements[Index]>;
};

type CapturedMetadata<Value> = Value extends ArrayBufferView
  ? ArrayBufferView
  : Value extends readonly [...infer Elements]
    ? CapturedMetadataArray<Elements>
    : Value extends (...args: never[]) => unknown
      ? Value
      : Value extends object
        ? {
            readonly [Field in keyof Value as Exclude<Field, symbol>]: CapturedMetadata<
              Value[Field]
            >;
          }
        : Value;

type CapturedSpatialContext<Context> = Context extends GPUSpatialContext
  ? Readonly<GPUSpatialContext>
  : Context;

type CapturedInterpolationProps<Props, Ports, StatusFields> = {
  readonly [Field in keyof Props]: Field extends 'output'
    ? CapturedOutput<CapturedPorts<Props[Field], Ports>, StatusFields>
    : Field extends 'neighborhoodWeights'
      ? CapturedWeightsPorts<
          CapturedPorts<Props[Field], (typeof NEIGHBORHOOD_WEIGHTS_FIELDS)[number]>
        >
      : Field extends 'neighborhoodStatus'
        ? CapturedPorts<Props[Field], NeighborhoodStatusField>
        : Field extends 'conditioning'
          ? CapturedWeightsPorts<CapturedPorts<Props[Field], (typeof CONDITIONING_FIELDS)[number]>>
          : Field extends 'spatialContext'
            ? CapturedSpatialContext<Props[Field]>
            : Field extends (typeof METADATA_FIELDS)[number]
              ? CapturedMetadata<Props[Field]>
              : Props[Field];
};

type NeighborhoodView<Weights, Field extends 'neighbors' | 'offsets'> =
  Weights extends Record<Field, infer View> ? View & GraphDataView : GraphDataView;

type NormalizeNeighborhood<Props, Weights> = Weights extends object
  ? Omit<Props, 'neighborhoods' | 'neighborhoodOffsets'> & {
      readonly neighborhoods: NeighborhoodView<Weights, 'neighbors'>;
      readonly neighborhoodOffsets: NeighborhoodView<Weights, 'offsets'>;
    }
  : Props;

type WithNormalizedNeighborhood<Props> = 'neighborhoodWeights' extends keyof Props
  ? NormalizeNeighborhood<Props, Props['neighborhoodWeights']>
  : Props;

type InterpolationSnapshot<Props, Fields, Ports, StatusFields> = Props extends object
  ? WithNormalizedNeighborhood<
      CapturedInterpolationProps<Pick<Props, Extract<keyof Props, Fields>>, Ports, StatusFields>
    >
  : never;

/** @internal Snapshot compile-time options while retaining live graph views and caller buffers. */
export function snapshotInterpolationConstructionProps<
  Props extends object,
  const Keys extends readonly (keyof Props)[],
  const OutputKeys extends readonly string[],
  const StatusKeys extends readonly string[] = readonly []
>(
  props: Props,
  fields: Keys & (number extends Keys['length'] ? never : unknown),
  outputFields: OutputKeys & (number extends OutputKeys['length'] ? never : unknown),
  statusFields?: StatusKeys & (number extends StatusKeys['length'] ? never : unknown)
): InterpolationSnapshot<Props, Keys[number], OutputKeys[number], StatusKeys[number]>;
export function snapshotInterpolationConstructionProps<
  Props extends object,
  const Keys extends readonly (keyof Props)[],
  const OutputKeys extends readonly string[],
  const StatusKeys extends readonly string[]
>(
  props: Props,
  fields: Keys & (number extends Keys['length'] ? never : unknown),
  outputFields: OutputKeys & (number extends OutputKeys['length'] ? never : unknown),
  statusFields:
    | (StatusKeys & (number extends StatusKeys['length'] ? never : unknown))
    | undefined = undefined
) {
  const captured = captureConstructionFields<Props, Keys>(props, fields);
  const result = {...captured} as Record<string, unknown>;
  for (const field of METADATA_FIELDS) {
    if (field in result) result[field] = snapshotInterpolationMetadata(result[field]);
  }
  const spatialContext = result['spatialContext'] as GPUSpatialContext | undefined;
  if (spatialContext) result['spatialContext'] = snapshotConstructionSpatialContext(spatialContext);
  const neighborhoodWeights = result['neighborhoodWeights'];
  if (neighborhoodWeights && typeof neighborhoodWeights === 'object') {
    const weights = {
      ...captureConstructionFields(
        neighborhoodWeights as Record<string, unknown>,
        NEIGHBORHOOD_WEIGHTS_FIELDS
      )
    };
    validateRequirement(
      String(result['id'] ?? 'Interpolation'),
      isGraphDataView(weights['offsets']) && isGraphDataView(weights['neighbors']),
      'neighborhoodWeights must supply packed offsets and neighbors graph views'
    );
    if (weights['status'])
      weights['status'] = captureConstructionFields(
        weights['status'] as Record<string, unknown>,
        NEIGHBORHOOD_STATUS_FIELDS
      );
    for (const [legacy, field] of [
      ['neighborhoods', 'neighbors'],
      ['neighborhoodOffsets', 'offsets']
    ] as const) {
      validateRequirement(
        String(result['id'] ?? 'Interpolation'),
        !result[legacy] || result[legacy] === weights[field],
        `${legacy} must agree with neighborhoodWeights.${field}`
      );
      result[legacy] = weights[field];
    }
    result['neighborhoodWeights'] = Object.freeze(weights);
  }
  if (result['neighborhoodStatus'])
    result['neighborhoodStatus'] = captureConstructionFields(
      result['neighborhoodStatus'] as Record<string, unknown>,
      NEIGHBORHOOD_STATUS_FIELDS
    );
  // Capture declared ports only; arbitrary prototype methods are not graph views.
  const output = result['output'];
  if (output && typeof output === 'object') {
    const record = output as Record<string, unknown>;
    const copy: Record<string, unknown> = {
      ...captureConstructionFields<Record<string, unknown>, OutputKeys>(record, outputFields)
    };
    const status = copy['status'];
    // Scalar status views stay live; wrapper objects (including initially empty ones) are captured.
    if (
      statusFields !== undefined &&
      statusFields.length > 0 &&
      status &&
      typeof status === 'object' &&
      !isGraphDataView(status) &&
      !isGraphVectorView(status)
    ) {
      copy['status'] = captureConstructionFields<Record<string, unknown>, StatusKeys>(
        status as Record<string, unknown>,
        statusFields
      );
    }
    result['output'] = Object.freeze(copy);
  }
  const conditioning = result['conditioning'];
  if (conditioning && typeof conditioning === 'object') {
    const copy = {
      ...captureConstructionFields(conditioning as Record<string, unknown>, CONDITIONING_FIELDS)
    };
    if (copy['status'])
      copy['status'] = captureConstructionFields(
        copy['status'] as Record<string, unknown>,
        NEIGHBORHOOD_STATUS_FIELDS
      );
    result['conditioning'] = Object.freeze(copy);
  }
  return Object.freeze(result);
}
