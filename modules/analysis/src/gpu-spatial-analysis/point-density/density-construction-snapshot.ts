// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  isGraphDataView,
  isGraphVectorView
} from '../../analysis-core/kernels/gpu-contributor-utils';

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';

type DensityMetadataSchema = {
  readonly [field: string]: DensityMetadataSchema | 'tuple' | null;
};

const SPATIAL_CONTEXT_SCHEMA = {
  coordinateSpace: null,
  metric: null,
  units: null,
  sphereRadius: null,
  ellipsoid: {semiMajorAxis: null, flattening: null},
  edgeModel: null,
  datum: null,
  gridFamily: null,
  gridResolution: null,
  frame: {
    id: null,
    kind: null,
    origin: 'tuple',
    crs: null,
    signature: null,
    unit: {name: null, metersPerUnit: null, degreesPerUnit: null},
    axisOrder: null,
    areaOfUse: 'tuple',
    anchor: null,
    precision: null
  }
} as const satisfies DensityMetadataSchema;
const TEMPORAL_CONTEXT_SCHEMA = {
  unit: null,
  epoch: null,
  encoding: null,
  timeZone: null,
  axis: {kind: null, step: {calendarUnit: null, interval: null}}
} as const satisfies DensityMetadataSchema;
const GRID_SCHEMA = {
  width: null,
  height: null,
  affine: 'tuple',
  pixelInterpretation: null,
  coordinateReferenceSystem: {authority: null, wellKnownText: null, projectionJson: null},
  level: null,
  levelZeroOrigin: 'tuple'
} as const satisfies DensityMetadataSchema;

/** Copy only declared tuple elements; application properties and back-references are not metadata. */
function snapshotDensityTuple(value: unknown): unknown {
  if (Array.isArray(value)) return Object.freeze([...value]);
  if (ArrayBuffer.isView(value)) return structuredClone(value);
  return value;
}

/** Explicit schemas avoid reading unrelated getters or following application-layer cycles. */
function snapshotDensityMetadata(value: unknown, schema: DensityMetadataSchema): unknown {
  if (!value || typeof value !== 'object') return value;
  const captured = captureConstructionFieldSubset(
    value as Record<string, unknown>,
    Object.keys(schema)
  );
  return Object.freeze(
    Object.fromEntries(
      Object.entries(captured).map(([field, item]) => {
        const nested = schema[field];
        return [
          field,
          nested === 'tuple'
            ? snapshotDensityTuple(item)
            : nested
              ? snapshotDensityMetadata(item, nested)
              : item
        ];
      })
    )
  );
}

type Tuple<Keys extends readonly PropertyKey[]> = Keys &
  (number extends Keys['length'] ? never : unknown);

type DensityStatusSnapshot<Status, Keys> = [Keys] extends [never]
  ? Status
  : Status extends GraphDataView | GraphVectorView
    ? Status
    : Status extends object
      ? Readonly<Pick<Status, Extract<keyof Status, Keys>>>
      : Status;

type DensityOutputSnapshot<Output, OutputKeys, StatusKeys> = {
  readonly [Field in keyof Output as Field extends OutputKeys
    ? Field
    : never]: Field extends 'status'
    ? DensityStatusSnapshot<Output[Field], StatusKeys>
    : Output[Field];
};

const SMOOTHING_SCHEMA = {
  kernel: null,
  separableKernel: {horizontal: null, vertical: null},
  kernelWidth: null,
  kernelHeight: null,
  strategy: null
} as const satisfies DensityMetadataSchema;
const STUDY_WINDOW_SCHEMA = {
  kind: null,
  id: null,
  spatialContext: SPATIAL_CONTEXT_SCHEMA,
  getViews: null
} as const satisfies DensityMetadataSchema;

const METADATA_SCHEMAS = {
  grid: GRID_SCHEMA,
  spatialContext: SPATIAL_CONTEXT_SCHEMA,
  temporalContext: TEMPORAL_CONTEXT_SCHEMA,
  smoothing: SMOOTHING_SCHEMA,
  studyWindow: STUDY_WINDOW_SCHEMA
};
const TUPLE_FIELDS = ['indexBounds', 'indexGridSize', 'bounds', 'gridSize'] as const;

type CopiedArrayView<Value, View = ArrayBufferView> = View extends ArrayBufferView
  ? Value extends View
    ? View
    : never
  : never;

type DensityTupleSnapshot<Value> = Value extends readonly unknown[]
  ? readonly [...Value]
  : Value extends ArrayBufferView
    ? CopiedArrayView<Value>
    : Value;

type BoundDensityMethod<Method> = Method extends (...parameters: infer Parameters) => infer Result
  ? (...parameters: Parameters) => Result
  : Method;
// The spatial-context copy has exactly the declared context fields (frozen tuples included), which is
// the published GPUSpatialContext shape that snapshotConstructionSpatialContext also returns.
type DensitySpatialContextSnapshot<Value> = Value extends undefined ? Value : GPUSpatialContext;

type DensityMetadataSnapshot<Value, Schema> = Value extends object
  ? {
      readonly [Field in keyof Value as Field extends keyof Schema
        ? Field
        : never]: Field extends keyof Schema
        ? Schema[Field] extends typeof SPATIAL_CONTEXT_SCHEMA
          ? DensitySpatialContextSnapshot<Value[Field]>
          : Schema[Field] extends 'tuple'
            ? DensityTupleSnapshot<Value[Field]>
            : Schema[Field] extends DensityMetadataSchema
              ? DensityMetadataSnapshot<Value[Field], Schema[Field]>
              : Field extends 'getViews'
                ? BoundDensityMethod<Value[Field]>
                : Value[Field]
        : never;
    }
  : Value;

/** @internal Frozen projection returned by {@link snapshotDensityConstructionProps}. */
export type DensityConstructionSnapshot<Props, Keys, OutputKeys, StatusKeys> = {
  readonly [Field in keyof Props as Field extends Keys ? Field : never]: Field extends 'output'
    ? DensityOutputSnapshot<Props[Field], OutputKeys, StatusKeys>
    : Field extends 'spatialContext'
      ? DensitySpatialContextSnapshot<Props[Field]>
      : Field extends keyof typeof METADATA_SCHEMAS
        ? DensityMetadataSnapshot<Props[Field], (typeof METADATA_SCHEMAS)[Field]>
        : Field extends (typeof TUPLE_FIELDS)[number]
          ? DensityTupleSnapshot<Props[Field]>
          : Props[Field];
};

function hasDensityStatusFields<Keys extends readonly string[]>(
  fields: Tuple<Keys> | readonly []
): fields is Tuple<Keys> {
  return fields.length > 0;
}

/** @internal Snapshot compile-time options while retaining live graph views and caller buffers. */
export function snapshotDensityConstructionProps<
  Props extends {output: object},
  const Keys extends readonly (keyof Props)[],
  const OutputKeys extends readonly Extract<keyof Props['output'], string>[],
  const StatusKeys extends readonly string[] = readonly []
>(
  props: Props,
  fields: Tuple<Keys>,
  outputFields: Tuple<OutputKeys>,
  statusFields?: Tuple<StatusKeys>
): DensityConstructionSnapshot<Props, Keys[number], OutputKeys[number], StatusKeys[number]>;
export function snapshotDensityConstructionProps<
  Props extends {output: object},
  const Keys extends readonly (keyof Props)[],
  const OutputKeys extends readonly Extract<keyof Props['output'], string>[],
  const StatusKeys extends readonly string[]
>(
  props: Props,
  fields: Tuple<Keys>,
  outputFields: Tuple<OutputKeys>,
  statusFields: Tuple<StatusKeys> | readonly [] = []
) {
  const captured = captureConstructionFields<Props, Keys>(props, fields);
  const result = {...captured} as Record<string, unknown>;
  for (const [field, schema] of Object.entries({
    grid: GRID_SCHEMA,
    spatialContext: SPATIAL_CONTEXT_SCHEMA,
    temporalContext: TEMPORAL_CONTEXT_SCHEMA
  })) {
    if (field in result) result[field] = snapshotDensityMetadata(result[field], schema);
  }
  for (const field of TUPLE_FIELDS) {
    if (field in result) result[field] = snapshotDensityTuple(result[field]);
  }
  const smoothing = result['smoothing'];
  if (smoothing && typeof smoothing === 'object') {
    const copy = {
      ...captureConstructionFields(smoothing as Record<string, unknown>, [
        'kernel',
        'separableKernel',
        'kernelWidth',
        'kernelHeight',
        'strategy'
      ])
    };
    const separable = copy['separableKernel'];
    if (separable && typeof separable === 'object') {
      copy['separableKernel'] = captureConstructionFields(separable as Record<string, unknown>, [
        'horizontal',
        'vertical'
      ]);
    }
    result['smoothing'] = Object.freeze(copy);
  }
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
      hasDensityStatusFields<StatusKeys>(statusFields) &&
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
  const window = result['studyWindow'];
  if (window && typeof window === 'object') {
    const record = window as {
      kind: string;
      id: string;
      spatialContext: object;
      getViews: (...parameters: unknown[]) => unknown;
    };
    const capturedWindow = captureConstructionFields(record, [
      'kind',
      'id',
      'spatialContext',
      'getViews'
    ]);
    result['studyWindow'] = Object.freeze({
      ...capturedWindow,
      spatialContext: snapshotDensityMetadata(
        capturedWindow.spatialContext,
        SPATIAL_CONTEXT_SCHEMA
      ),
      getViews:
        typeof capturedWindow.getViews === 'function'
          ? capturedWindow.getViews.bind(window)
          : capturedWindow.getViews
    });
  }
  return Object.freeze(result);
}
