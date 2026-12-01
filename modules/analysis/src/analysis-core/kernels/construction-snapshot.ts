// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSpatialContext, GPUSpatialFrame} from '../contracts/spatial-context';

const constructionSpatialContextSnapshots = new WeakSet<GPUSpatialContext>();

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
