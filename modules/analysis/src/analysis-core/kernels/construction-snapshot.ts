// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext, GPUSpatialFrame} from '../contracts/spatial-context';
import {Buffer} from '@luma.gl/core';
import {GraphBufferHandle, GraphDataView, GraphVectorView} from '@luma.gl/graph/gpu-core';
import {type AnalysisValidationIdentity, validateRequirement} from './analysis-validation-error';

const constructionSpatialContextSnapshots = new WeakSet<GPUSpatialContext>();

/** @internal Recognize any realm's Object.prototype without reading a caller's constructor getter. */
export function isRootObjectPrototype(value: object): boolean {
  if (value === Object.prototype) return true;
  if (Object.getPrototypeOf(value) !== null) return false;
  const objectConstructor = Object.getOwnPropertyDescriptor(value, 'constructor')?.value;
  return (
    typeof objectConstructor === 'function' &&
    Function.prototype.toString.call(objectConstructor) ===
      Function.prototype.toString.call(Object) &&
    objectConstructor.prototype === value
  );
}

/** @internal True for a plain record's prototype: null or any realm's Object.prototype. */
export function isPlainRecordPrototype(prototype: object | null): boolean {
  return prototype === null || isRootObjectPrototype(prototype);
}

/**
 * Copy and freeze the listed fields once, including inherited and non-enumerable getters, keeping
 * absent fields distinct from explicitly undefined ones. Callers type the result through
 * {@link captureConstructionFields} or {@link captureConstructionFieldSubset}.
 */
function copyConstructionFields<Props extends object>(
  props: Props,
  fields: readonly (keyof Props)[]
): object {
  const entries: [keyof Props, unknown][] = [];
  for (const field of fields) {
    const value = props[field];
    // A proxy may supply a value without reporting membership. Only an undefined value needs
    // the presence check, so absent fields remain distinct from explicitly undefined fields.
    if (value !== undefined || field in props) entries.push([field, value]);
  }
  return Object.freeze(Object.fromEntries(entries));
}

/** @internal Capture and freeze a tuple's selected fields, preserving property presence and value identity. */
export function captureConstructionFields<
  Props extends object,
  const Keys extends readonly (keyof Props)[]
>(
  props: Props,
  fields: Keys & (number extends Keys['length'] ? never : unknown)
): Readonly<Pick<Props, Keys[number]>> {
  return copyConstructionFields(props, fields) as Readonly<Pick<Props, Keys[number]>>;
}

/**
 * @internal Capture and freeze fields whose list is computed at run time (filtered, branch-dependent
 * or caller-supplied). Every captured field is typed optional, because the list may omit any of
 * them; prefer {@link captureConstructionFields} whenever the list can be a literal tuple.
 */
export function captureConstructionFieldSubset<Props extends object, Key extends keyof Props>(
  props: Props,
  fields: readonly Key[]
): Readonly<Partial<Pick<Props, Key>>> {
  return copyConstructionFields(props, fields) as Readonly<Partial<Pick<Props, Key>>>;
}

/**
 * What a status field's value must be to count as a declared destination: `'views'` (direct
 * contributors: a graph view or buffer) or `'resource-names'` (named graph operations, whose
 * status fields name graph resources: also any string).
 */
export type WritableStatusDestinations = 'views' | 'resource-names';

/** Result of {@link inspectProperty}: a data value, an accessor (never invoked) or absent. */
type InspectedProperty = {kind: 'data'; value: unknown} | {kind: 'accessor'} | {kind: 'absent'};

/** Find a property along the prototype chain from descriptors only, never invoking an accessor. */
function inspectProperty(value: object, key: string): InspectedProperty {
  for (
    let record: object | null = value;
    record !== null;
    record = Object.getPrototypeOf(record) as object | null
  ) {
    const descriptor = Object.getOwnPropertyDescriptor(record, key);
    if (descriptor) {
      return 'value' in descriptor ? {kind: 'data', value: descriptor.value} : {kind: 'accessor'};
    }
  }
  return {kind: 'absent'};
}

function getDataProperty(value: object, key: string): unknown {
  const property = inspectProperty(value, key);
  return property.kind === 'data' ? property.value : undefined;
}

/** Own data value at `key` without invoking an accessor (array elements included). */
function getOwnDataValue(value: object, key: string): unknown {
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  return descriptor && 'value' in descriptor ? descriptor.value : undefined;
}

/** A luma `Buffer` or a graph buffer handle (imported or transient graph storage). */
function isGPUStorage(value: unknown): boolean {
  return value instanceof Buffer || value instanceof GraphBufferHandle;
}

/**
 * @internal True when `value` can receive GPU writes, so an unwritten status field holding it is
 * a dropped destination (lead rule of 2026-12-02): a luma `Buffer` instance, a published
 * `GraphDataView` or `GraphVectorView` instance, or a view-shaped object whose `buffer` data
 * property is a luma `Buffer` or graph buffer handle (with `byteOffset` and `format` present), or a
 * non-empty vector-shaped object whose own `data` entries are such views. Everything else is
 * metadata: a CPU attachment whose `buffer` is an `ArrayBuffer`, a JSON-like record with `format`,
 * `data` and `chunks`, labels, numbers. Decided from property descriptors only: no getter is
 * invoked, including array element getters.
 */
export function isGPUStatusDestination(value: unknown): boolean {
  if (!value || typeof value !== 'object') return false;
  if (value instanceof Buffer) return true;
  if (value instanceof GraphDataView || value instanceof GraphVectorView) return true;
  if (isViewShapeOnGPUStorage(value)) return true;
  const data = getOwnDataValue(value, 'data');
  if (!Array.isArray(data) || data.length === 0) return false;
  for (let index = 0; index < data.length; index++) {
    const chunk = getOwnDataValue(data, String(index));
    if (
      !(chunk instanceof GraphDataView) &&
      !(chunk && typeof chunk === 'object' && isViewShapeOnGPUStorage(chunk))
    ) {
      return false;
    }
  }
  return true;
}

function isViewShapeOnGPUStorage(value: object): boolean {
  return (
    isGPUStorage(getDataProperty(value, 'buffer')) &&
    inspectProperty(value, 'byteOffset').kind !== 'absent' &&
    inspectProperty(value, 'format').kind !== 'absent'
  );
}

function isWritableStatusDestination(
  value: unknown,
  destinations: WritableStatusDestinations
): boolean {
  if (destinations === 'resource-names' && typeof value === 'string') return true;
  return isGPUStatusDestination(value);
}

/**
 * @internal Throw unless every writable status destination the caller declared has a writer.
 *
 * A destination is an unsupported status field whose data value is a GPU view or buffer (see
 * {@link isGPUStatusDestination}); plain non-view metadata on a status object (a label, a number,
 * `undefined`, a CPU attachment) is ignored, as the cell-table status layout pins. An unsupported
 * ACCESSOR is ignored without being read, as at bed78b077 (getters that return views are the
 * roadmap row "Accessor-mutating callers"); supported getters keep their single read in the
 * capture that follows.
 *
 * Walks `status` and its prototype chain up to (not including) any realm's `Object.prototype`,
 * so own, inherited and non-enumerable fields are all seen; enumerable fields added to
 * `Object.prototype` itself are seen too. Lookup follows JavaScript: the nearest record that owns
 * a key decides it, so an own `complete: undefined` shadows an inherited `complete` view. Symbol
 * keys and an inherited function-valued `constructor` (a class prototype's) are never
 * destinations; a non-function inherited `constructor` is checked like any other key.
 *
 * Named graph operations pass `destinations: 'resource-names'`, so a string resource name is a
 * destination too.
 *
 * The message starts with the contributor ID, names the field path (`output.status.complete`)
 * and lists the supported fields (contributor contract, rule 9).
 */
export function validateWritableStatusFields(
  id: AnalysisValidationIdentity,
  status: object,
  supportedFields: readonly PropertyKey[],
  path = 'output.status',
  destinations: WritableStatusDestinations = 'views'
): void {
  // Property lookup stops at the first record that owns a key, so a nearer declaration (for
  // example an own `complete: undefined`) shadows any inherited one.
  const seenKeys = new Set<string>();
  for (
    let record: object | null = status;
    record !== null;
    record = Object.getPrototypeOf(record) as object | null
  ) {
    const isRoot = isRootObjectPrototype(record);
    for (const key of Reflect.ownKeys(record)) {
      if (typeof key === 'symbol' || seenKeys.has(key)) continue;
      const descriptor = Object.getOwnPropertyDescriptor(record, key);
      if (!descriptor) continue;
      seenKeys.add(key);
      if (supportedFields.includes(key)) continue;
      if (isRoot && !descriptor.enumerable) continue;
      // A class prototype's `constructor` is a function; any other inherited value named
      // `constructor` (for example a view on a parent record) is checked like every key.
      if (
        record !== status &&
        key === 'constructor' &&
        'value' in descriptor &&
        typeof descriptor.value === 'function'
      )
        continue;
      if (!('value' in descriptor)) continue;
      if (!isWritableStatusDestination(descriptor.value, destinations)) continue;
      validateRequirement(
        id,
        false,
        `${path}.${key} has no writer; supported fields: ${supportedFields.map(String).join(', ')}`
      );
    }
    if (isRoot) break;
  }
}

/**
 * Keys a lookup on `status` resolves (own or inherited) with their data value, from descriptors
 * only; an accessor maps to `undefined` (never invoked).
 */
function listResolvableStatusValues(status: object): Map<string, unknown> {
  const values = new Map<string, unknown>();
  for (
    let record: object | null = status;
    record !== null;
    record = Object.getPrototypeOf(record) as object | null
  ) {
    const isRoot = isRootObjectPrototype(record);
    for (const key of Reflect.ownKeys(record)) {
      if (typeof key !== 'string' || values.has(key)) continue;
      const descriptor = Object.getOwnPropertyDescriptor(record, key);
      if (!descriptor || (isRoot && !descriptor.enumerable)) continue;
      values.set(key, 'value' in descriptor ? descriptor.value : undefined);
    }
    if (isRoot) break;
  }
  return values;
}

/**
 * @internal Validate a writable status object with {@link validateWritableStatusFields}, capture
 * and freeze exactly the supported fields with {@link captureConstructionFields}, then reject a
 * GPU destination that a getter added or removed during the capture (supported or not) and
 * validate again.
 * Callers that capture status records some other way keep the adversarial-accessor limits recorded
 * in the roadmap row "Accessor-mutating callers".
 *
 * Use this instead of a bare capture whenever a construction snapshot copies a caller-owned
 * status record, so a declared destination such as `complete` is never silently dropped.
 */
export function captureWritableStatusFields<
  Status extends object,
  const Keys extends readonly (keyof Status & string)[]
>(
  id: AnalysisValidationIdentity,
  status: Status,
  supportedFields: Keys & (number extends Keys['length'] ? never : unknown),
  path = 'output.status',
  destinations: WritableStatusDestinations = 'views'
): Readonly<Pick<Status, Keys[number]>> {
  validateWritableStatusFields(id, status, supportedFields, path, destinations);
  const valuesBefore = listResolvableStatusValues(status);
  const captured = copyConstructionFields(status, supportedFields);
  // A supported getter runs during the capture and could add or remove a field (for example
  // `this.complete = view`, or install a supported `requiredCount` after it was found absent).
  // Reject an added or removed field only when its data value is a GPU destination; a memo such
  // as `this.cache = {...}` is fine.
  const valuesAfter = listResolvableStatusValues(status);
  const changedKey = [...valuesAfter.keys(), ...valuesBefore.keys()].find(
    key =>
      valuesBefore.has(key) !== valuesAfter.has(key) &&
      isWritableStatusDestination(
        valuesAfter.has(key) ? valuesAfter.get(key) : valuesBefore.get(key),
        destinations
      )
  );
  validateRequirement(
    id,
    changedKey === undefined,
    `${path}.${changedKey} was added or removed while ${path} was being read; supply status records whose getters do not change their fields`
  );
  validateWritableStatusFields(id, status, supportedFields, path, destinations);
  return captured as Readonly<Pick<Status, Keys[number]>>;
}

/** @internal Copy and freeze context metadata without cloning graph views or buffers. */
export function snapshotConstructionSpatialContext(context: GPUSpatialContext): GPUSpatialContext {
  // Only reuse snapshots produced here. A caller-frozen descriptor may still have changing
  // getters or mutable nested metadata, so Object.isFrozen alone is insufficient.
  if (constructionSpatialContextSnapshots.has(context)) return context;
  const snapshot = captureConstructionFields(context, [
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
  const frame =
    snapshot.frame &&
    captureConstructionFields(snapshot.frame, [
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
    ]);
  const origin = frame?.origin;
  const areaOfUse = frame?.areaOfUse;
  const unit = frame?.unit;
  const resolved = Object.freeze({
    ...snapshot,
    ...(snapshot.ellipsoid
      ? {
          ellipsoid: captureConstructionFields(snapshot.ellipsoid, ['semiMajorAxis', 'flattening'])
        }
      : {}),
    ...(frame
      ? {
          frame: Object.freeze({
            ...frame,
            ...(origin
              ? {origin: Object.freeze([...origin]) as unknown as GPUSpatialFrame['origin']}
              : {}),
            ...(areaOfUse
              ? {areaOfUse: Object.freeze([...areaOfUse]) as GPUSpatialFrame['areaOfUse']}
              : {}),
            ...(unit
              ? {
                  unit: captureConstructionFields(unit, ['name', 'metersPerUnit', 'degreesPerUnit'])
                }
              : {})
          })
        }
      : {})
  });
  constructionSpatialContextSnapshots.add(resolved);
  return resolved;
}
