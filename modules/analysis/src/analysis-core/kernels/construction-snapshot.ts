// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUTemporalContext} from '../contracts/temporal-context';
import type {GPUSpatialContext, GPUSpatialFrame} from '../contracts/spatial-context';
import {Buffer} from '@luma.gl/core/api';
import {
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {type AnalysisValidationIdentity, validateRequirement} from './analysis-validation-error';

const constructionSpatialContextSnapshots = new WeakSet<GPUSpatialContext>();

/** Recognize any realm's Object.prototype without reading a caller's constructor getter. */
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

/** True for a plain record's prototype, which is null or any realm's Object.prototype. */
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
  fields: readonly (keyof Props)[],
  readField: (field: keyof Props) => unknown = field => props[field]
): object {
  const entries: [keyof Props, unknown][] = [];
  for (const field of fields) {
    const value = readField(field);
    // A proxy may supply a value without reporting membership. Only an undefined value needs
    // the presence check, so absent fields remain distinct from explicitly undefined fields.
    if (value !== undefined || field in props) entries.push([field, value]);
  }
  return Object.freeze(Object.fromEntries(entries));
}

// A contributor can accept disjoint geometry or storage layouts. Include the fields of
// every alternative, while retaining the original union in the captured result.
type ConstructionKeys<RecordType> = RecordType extends unknown ? keyof RecordType & string : never;
type ConstructionValue<RecordType, Key> = RecordType extends unknown
  ? Key extends keyof RecordType
    ? NonNullable<RecordType[Key]>
    : never
  : never;

type ConstructionRule<Value> =
  | true
  | ((value: Value, id: string) => Value)
  | ([Value] extends [object] ? ConstructionRules<Value> : never);

type ConstructionRules<RecordType, Omitted extends string = never> = {
  [Key in Exclude<ConstructionKeys<RecordType>, Omitted>]-?: ConstructionRule<
    ConstructionValue<RecordType, Key>
  >;
};

/**
 * Capture the complete declared configuration before validation. A true leaf borrows a graph
 * resource or copies a scalar. Nested rules copy port maps. Functions handle domain-specific
 * records such as grids and arrays of columns. Only the rule keys are enumerated.
 * @internal
 */
export function captureContributorProps<Props extends {id?: string}>(
  input: Props,
  defaultId: string,
  fields: NoInfer<ConstructionRules<Props, 'id'>>
): {id: string; props: Readonly<Props>} {
  const suppliedId = input.id;
  const id = suppliedId ?? defaultId;
  const captured = captureRecord(input, fields as RecordRules, id, {suppliedId});
  return {id, props: captured as Readonly<Props>};
}

type RecordRules = {
  [field: string]: true | RecordRules | ((value: unknown, id: string) => unknown);
};

function captureRecord(
  input: object,
  rules: RecordRules,
  id: string,
  root?: {suppliedId: string | undefined}
): object {
  const keys = Object.keys(rules);
  if (root) keys.unshift('id');
  const source = input as Record<string, unknown>;
  return copyConstructionFields(source, keys, key => {
    if (root && key === 'id') return root.suppliedId;
    const value = source[key];
    const rule = rules[key];
    if (value === undefined || value === null || rule === true) return value;
    if (typeof rule === 'function') return rule(value, id);
    return typeof value === 'object' ? captureRecord(value, rule, id) : value;
  });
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
 * What counts as a declared destination. `'views'` accepts graph views and buffers.
 * `'resource-names'` also accepts string graph resource names. `'cpu-rows'` also accepts typed
 * array status rows for CPU HAC.
 */
export type WritableStatusDestinations = 'views' | 'resource-names' | 'cpu-rows';

type PreparedStatusRecord = {
  source: object;
  read: (field: PropertyKey) => unknown;
  map: (value: unknown) => unknown;
  dataDescriptors: 'effective' | 'declared';
  snapshots?: Map<string, object>;
};

const preparedStatusRecords = new WeakMap<object, PreparedStatusRecord>();

/** @internal Keep status validation on live descriptors when a recipe uses a lazy facade. */
export function registerPreparedStatusRecord(facade: object, record: PreparedStatusRecord): void {
  preparedStatusRecords.set(facade, record);
}

/** @internal Retains a shared status capture and its descriptor baseline without rereading getters. */
export type WritableStatusFieldCache = {
  snapshot?: {fields: object; declarations: ReadonlyMap<string, unknown>};
};

type WritableStatusCaptureOptions = {
  cache?: WritableStatusFieldCache;
  beforeRead?: () => void;
  afterRead?: () => void;
};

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
function getOwnDataValue(value: object, key: PropertyKey): unknown {
  const descriptor = Object.getOwnPropertyDescriptor(value, key);
  return descriptor && 'value' in descriptor ? descriptor.value : undefined;
}

/** Finds a public class prototype across package conditions without reading `value.constructor`. */
function hasResourcePrototype(value: object, name: string): boolean {
  for (
    let prototype = Object.getPrototypeOf(value) as object | null;
    prototype !== null;
    prototype = Object.getPrototypeOf(prototype) as object | null
  ) {
    const resourceConstructor = getOwnDataValue(prototype, 'constructor');
    if (
      typeof resourceConstructor === 'function' &&
      getOwnDataValue(resourceConstructor, 'name') === name &&
      getOwnDataValue(resourceConstructor, 'prototype') === prototype
    ) {
      return true;
    }
  }
  return false;
}

/** Tests registry ownership via the published, non-owning view factory. */
function isRegisteredGraphBuffer(value: object): boolean {
  const graph = getOwnDataValue(value, 'graph');
  if (
    !graph ||
    typeof graph !== 'object' ||
    typeof getOwnDataValue(value, 'id') !== 'string' ||
    typeof getOwnDataValue(value, 'byteLength') !== 'number' ||
    !(graph instanceof GPUCommandGraph || hasResourcePrototype(graph, 'GPUCommandGraph'))
  ) {
    return false;
  }
  try {
    // luma.gl 10.0 has no public membership query. The zero-row range needs no allocation and
    // the factory checks that the registry contains this exact handle before creating the view.
    GPUCommandGraph.prototype.createDataView.call(graph, value as GraphDataView['buffer'], {
      format: 'uint32',
      length: 0
    });
    return true;
  } catch {
    return false;
  }
}

/**
 * @internal True when `value` can receive GPU writes, so an unwritten status field holding it is
 * a dropped destination (lead rule of 2026-12-02): a luma `Buffer` instance, a published
 * `GraphDataView` or `GraphVectorView` instance, or a view-shaped object whose `buffer` data
 * property is a luma `Buffer` or graph buffer handle (with `byteOffset` and `format` present), or a
 * nonempty vector with a declared row count whose `data` entries are such views. Everything else is
 * metadata: a CPU attachment whose `buffer` is an `ArrayBuffer`, a JSON-like record with `format`,
 * `data` and `chunks`, labels, numbers. Decided from property descriptors only: no getter is
 * invoked, including array element getters.
 */
export function isGPUStatusDestination(value: unknown): boolean {
  if (!value || typeof value !== 'object') return false;
  if (value instanceof GraphDataView || value instanceof GraphVectorView) return true;
  return isLumaBuffer(value) || isViewOnGPUStorage(value) || isVectorOnGPUStorage(value);
}

function isLumaBuffer(value: object): boolean {
  if (value instanceof Buffer) return true;
  // Core has no shared ESM/CommonJS brand. Identify the foreign Buffer base by its public
  // prototype and static API, without asking the candidate for its toStringTag or byteLength.
  for (
    let prototype = Object.getPrototypeOf(value) as object | null;
    prototype !== null;
    prototype = Object.getPrototypeOf(prototype) as object | null
  ) {
    const bufferConstructor = getOwnDataValue(prototype, 'constructor');
    if (
      typeof bufferConstructor === 'function' &&
      getOwnDataValue(bufferConstructor, 'prototype') === prototype &&
      getOwnDataValue(bufferConstructor, 'STORAGE') === Buffer.STORAGE &&
      getOwnDataValue(bufferConstructor, 'COPY_DST') === Buffer.COPY_DST &&
      typeof getOwnDataValue(prototype, 'clone') === 'function' &&
      typeof Object.getOwnPropertyDescriptor(prototype, Symbol.toStringTag)?.get === 'function'
    ) {
      return true;
    }
  }
  return false;
}

function isVectorOnGPUStorage(value: object): boolean {
  // The public GPUVectorLike contract requires a row count and chunks. Format and aggregate
  // layout may be inferred from those chunks. A provenance list need not declare either.
  const length = getDataProperty(value, 'length');
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length < 0) return false;
  const data = getDataProperty(value, 'data');
  if (!Array.isArray(data)) return false;
  const chunkCount = getOwnDataValue(data, 'length');
  // An empty foreign vector has neither a shared brand nor storage to look up. Treat it as
  // metadata rather than matching an empty manifest by its constructor name or layout.
  if (typeof chunkCount !== 'number' || chunkCount === 0) return false;
  for (let index = 0; index < chunkCount; index++) {
    const chunk = getOwnDataValue(data, String(index));
    if (
      !(chunk instanceof GraphDataView) &&
      !(chunk && typeof chunk === 'object' && isViewOnGPUStorage(chunk))
    ) {
      return false;
    }
  }
  return true;
}

function isViewOnGPUStorage(value: object): boolean {
  const buffer = getDataProperty(value, 'buffer');
  return (
    buffer !== null &&
    typeof buffer === 'object' &&
    inspectProperty(value, 'byteOffset').kind !== 'absent' &&
    inspectProperty(value, 'format').kind !== 'absent' &&
    (isLumaBuffer(buffer) || isRegisteredGraphBuffer(buffer))
  );
}

function isWritableStatusDestination(
  value: unknown,
  destinations: WritableStatusDestinations
): boolean {
  if (destinations === 'resource-names' && typeof value === 'string') return true;
  if (destinations === 'cpu-rows' && ArrayBuffer.isView(value)) return true;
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
  const prepared = preparedStatusRecords.get(status);
  validateWritableStatusDescriptors(
    id,
    prepared?.source ?? status,
    supportedFields,
    path,
    destinations,
    prepared?.dataDescriptors === 'effective' ? prepared.read : undefined
  );
}

function validateWritableStatusDescriptors(
  id: AnalysisValidationIdentity,
  status: object,
  supportedFields: readonly PropertyKey[],
  path: string,
  destinations: WritableStatusDestinations,
  readOwnDataField?: (field: string) => unknown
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
      const value =
        record === status && readOwnDataField ? readOwnDataField(key) : descriptor.value;
      if (!isWritableStatusDestination(value, destinations)) continue;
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
 * destination that a getter added or removed during the capture (supported or not) and validate
 * again. Clearing a declared destination in place and late writes to existing fields are also
 * checked. Recipe facades supply cached reads and keep their data-descriptor validation policy
 * while the mutation guard checks the caller's live descriptors.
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
  destinations: WritableStatusDestinations = 'views',
  readOrder: 'supported-order' | 'enumerable-first' = 'supported-order',
  options?: WritableStatusCaptureOptions
): Readonly<Pick<Status, Keys[number]>> {
  const prepared = preparedStatusRecords.get(status);
  if (!prepared) {
    return captureStatusFields(
      id,
      status,
      supportedFields,
      path,
      destinations,
      readOrder,
      options
    ) as Readonly<Pick<Status, Keys[number]>>;
  }

  // Both declarations share the raw snapshot. Map it anew to the shadow or caller graph.
  const snapshotKey = JSON.stringify([path, supportedFields, destinations, readOrder]);
  prepared.snapshots ??= new Map();
  const snapshots = prepared.snapshots;
  let captured = snapshots.get(snapshotKey);
  if (!captured) {
    captured = captureStatusFields(
      id,
      prepared.source,
      supportedFields,
      path,
      destinations,
      readOrder,
      options,
      prepared
    );
    snapshots.set(snapshotKey, captured);
  }
  return Object.freeze(
    Object.fromEntries(Object.entries(captured).map(([key, value]) => [key, prepared.map(value)]))
  ) as Readonly<Pick<Status, Keys[number]>>;
}

function captureStatusFields(
  id: AnalysisValidationIdentity,
  status: object,
  supportedFields: readonly string[],
  path: string,
  destinations: WritableStatusDestinations,
  readOrder: 'supported-order' | 'enumerable-first',
  options?: WritableStatusCaptureOptions,
  prepared?: PreparedStatusRecord
): object {
  const source = status as Readonly<Record<string, unknown>>;
  const readOwnDataField = prepared?.dataDescriptors === 'effective' ? prepared.read : undefined;
  const previous = options?.cache?.snapshot;
  const valuesBefore = listResolvableStatusValues(status);
  if (previous) {
    validateStatusDestinationChanges(
      id,
      path,
      destinations,
      supportedFields,
      previous.declarations,
      valuesBefore,
      previous.fields
    );
    validateWritableStatusDescriptors(id, status, supportedFields, path, destinations);
    return previous.fields;
  }
  options?.beforeRead?.();
  validateWritableStatusDescriptors(
    id,
    status,
    supportedFields,
    path,
    destinations,
    readOwnDataField
  );
  let fieldsToRead = supportedFields;
  if (readOrder === 'enumerable-first') {
    const enumerableFields = Object.keys(status).filter(key => supportedFields.includes(key));
    fieldsToRead = [
      ...enumerableFields,
      ...supportedFields.filter(field => !enumerableFields.includes(field))
    ];
  }
  const captured = copyConstructionFields(source, fieldsToRead, prepared?.read);
  options?.afterRead?.();
  const valuesAfter = listResolvableStatusValues(status);
  validateStatusDestinationChanges(
    id,
    path,
    destinations,
    supportedFields,
    valuesBefore,
    valuesAfter,
    captured
  );
  validateWritableStatusDescriptors(
    id,
    status,
    supportedFields,
    path,
    destinations,
    readOwnDataField
  );
  if (readOwnDataField) {
    // The final policy check may read a Proxy's newly declared metadata. Include that read in
    // the mutation guard as well. The recipe's get cache prevents rereads of earlier fields.
    validateStatusDestinationChanges(
      id,
      path,
      destinations,
      supportedFields,
      valuesBefore,
      listResolvableStatusValues(status),
      captured
    );
  }
  if (options?.cache) options.cache.snapshot = {fields: captured, declarations: valuesAfter};
  return captured;
}

function validateStatusDestinationChanges(
  id: AnalysisValidationIdentity,
  path: string,
  destinations: WritableStatusDestinations,
  supportedFields: readonly string[],
  valuesBefore: ReadonlyMap<string, unknown>,
  valuesAfter: ReadonlyMap<string, unknown>,
  captured: object
): void {
  // A supported getter runs during the capture and could add or remove a field (for example
  // `this.complete = view`, or install a supported `requiredCount` after it was found absent).
  // Reject an added or removed field only when its data value is a destination; a memo such
  // as `this.cache = {...}` is fine.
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
  // Inspect existing unsupported fields too. An effective recipe read can cache metadata before
  // a supported getter installs a live destination under the same key.
  const changedDestination = [...valuesAfter.keys()].find(field => {
    const before = valuesBefore.get(field);
    const after = valuesAfter.get(field);
    if (before === after) return false;
    const supported = supportedFields.includes(field);
    return isWritableStatusDestination(after, destinations)
      ? !supported || getOwnDataValue(captured, field) !== after
      : supported && isWritableStatusDestination(before, destinations);
  });
  validateRequirement(
    id,
    changedDestination === undefined,
    `${path}.${changedDestination} changed while ${path} was being read; supply status records whose getters do not change their destinations`
  );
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

/** Capture temporal metadata, including calendar steps, without copying any live data. @internal */
export function snapshotConstructionTemporalContext(
  context: GPUTemporalContext
): GPUTemporalContext {
  const captured = captureConstructionFields(context, [
    'unit',
    'epoch',
    'encoding',
    'timeZone',
    'axis'
  ]);
  const axis = captured.axis;
  // Preserve invalid declarations for the named temporal-context validator to reject.
  if (!axis || typeof axis !== 'object') return captured;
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
