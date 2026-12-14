// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  isGraphDataView,
  isGraphVectorView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** All declared branch keys, preserving the constructor's independently inferred row views. @internal */
export type DataframePropKeys<Props> = Props extends unknown ? keyof Props : never;

/** At least one actual terminal output; undefined alone does not select a writer. @internal */
export type DataframeOutputSelection<Output> = {
  [Key in keyof Output]-?: Output & Required<Pick<Output, Key>>;
}[keyof Output];

/** Reject misspellings, then capture option values and nested port maps without cloning resources. @internal */
export function captureDataframeConstructorProps<
  Props extends object,
  const Keys extends readonly (keyof Props)[]
>(id: string, props: Props, allowedKeys: Keys & (number extends Keys['length'] ? never : unknown)) {
  let prototype: object | null = props;
  while (prototype !== null && !isDataframeObjectPrototype(prototype)) {
    for (const key of Reflect.ownKeys(prototype)) {
      if (prototype !== props && key === 'constructor') continue;
      validateRequirement(
        id,
        typeof key === 'string' && allowedKeys.some(allowed => allowed === key),
        `unknown prop ${String(key)}; accepted props: ${allowedKeys.join(', ')}`
      );
    }
    prototype = Object.getPrototypeOf(prototype);
  }
  const captured = captureConstructionFields<Props, Keys>(props, allowedKeys);
  return captureOptions(captured) as DataframeConstructorSnapshot<Pick<Props, Keys[number]>>;
}

// Declared nested fields are read through property access, including inherited accessors and
// non-enumerable properties. Remaining own option metadata is retained without cloning resources.
const NESTED_OPTION_FIELDS = {
  temporalContext: ['unit', 'epoch', 'encoding', 'timeZone', 'axis'],
  axis: ['kind', 'step'],
  step: ['calendarUnit', 'interval'],
  periods: ['kind', 'step', 'origin', 'count', 'width'],
  origin: ['year', 'month', 'day', 'hour'],
  columns: ['year', 'month', 'dayOfMonth', 'hour'],
  timeZone: ['transitions', 'offsets'],
  model: [
    'featureCount',
    'treeCount',
    'nodeCount',
    'outputCount',
    'maximumDepth',
    'task',
    'transform'
  ],
  output: [
    'year',
    'month',
    'dayOfMonth',
    'hour',
    'minute',
    'weekday',
    'dayOfYear',
    'isoWeek',
    'isoWeekYear',
    'quarter',
    'hourWeekdayCounts',
    'periods',
    'keys',
    'predictions',
    'validity',
    'scores',
    'leafIndices',
    'status'
  ],
  status: ['invalidCount'],
  rasterStack: ['bands', 'grid'],
  bands: ['id', 'format', 'storage', 'validity', 'scale', 'offset', 'noDataValue'],
  storage: ['kind', 'values', 'texture'],
  grid: ['width', 'height', 'affine', 'pixelInterpretation']
} as const;

type NestedOptionFields = typeof NESTED_OPTION_FIELDS;
/** Shape of a copied descriptor, with live resource views preserved. @internal */
export type DataframeConstructorSnapshot<Value> = {
  readonly [Key in keyof Value]: DataframeOptionSnapshot<Value[Key], Key>;
};

type DataframeOptionSnapshot<Value, Name> = Value extends GraphDataView | GraphVectorView
  ? Value
  : Value extends readonly unknown[]
    ? {readonly [Index in keyof Value]: DataframeOptionSnapshot<Value[Index], Name>}
    : Name extends keyof NestedOptionFields
      ? Value extends object
        ? DataframeConstructorSnapshot<
            Pick<Value, Extract<keyof Value, NestedOptionFields[Name][number]>>
          >
        : Value
      : Value;

function captureOptions(value: unknown, name = ''): unknown {
  if (!value || typeof value !== 'object' || isGraphDataView(value) || isGraphVectorView(value))
    return value;
  if (Array.isArray(value)) return Object.freeze(value.map(child => captureOptions(child, name)));
  const prototype = Object.getPrototypeOf(value);
  const declaredFields = Object.hasOwn(NESTED_OPTION_FIELDS, name)
    ? NESTED_OPTION_FIELDS[name as keyof NestedOptionFields]
    : undefined;
  if (!declaredFields && prototype !== null && !isDataframeObjectPrototype(prototype)) return value;
  const ownFields = Reflect.ownKeys(value);
  const declared = new Set<PropertyKey>(declaredFields);
  const fields = new Set<PropertyKey>([...ownFields, ...declared]);
  const entries: [PropertyKey, unknown][] = [];
  for (const field of fields) {
    const fieldValue = Reflect.get(value, field);
    if (!declared.has(field) || fieldValue !== undefined || field in value) {
      entries.push([field, captureOptions(fieldValue, String(field))]);
    }
  }
  return Object.freeze(Object.fromEntries(entries));
}

/** Recognize the intrinsic Object prototype by identity with its own native constructor's prototype. */
function isDataframeObjectPrototype(prototype: object): boolean {
  if (Object.getPrototypeOf(prototype) !== null) return false;
  const objectConstructor = Object.getOwnPropertyDescriptor(prototype, 'constructor')?.value;
  return (
    typeof objectConstructor === 'function' &&
    objectConstructor.prototype === prototype &&
    Function.prototype.toString.call(objectConstructor) === Function.prototype.toString.call(Object)
  );
}
