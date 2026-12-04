// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

function isObject(value: unknown): value is Readonly<Record<string, unknown>> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function hasObjectMember(object: Readonly<Record<string, unknown>>, name: string): boolean {
  return Object.hasOwn(object, name) && isObject(object[name]);
}

/** Checks the top-level CRS shape before serialization. Callers supply a valid definition. */
export function isPROJJSONCRS(value: unknown): boolean {
  if (!isObject(value) || !Object.hasOwn(value, 'type')) return false;

  if (value['type'] === 'BoundCRS') {
    return (
      hasObjectMember(value, 'source_crs') &&
      hasObjectMember(value, 'target_crs') &&
      hasObjectMember(value, 'transformation')
    );
  }

  if (!Object.hasOwn(value, 'name') || typeof value['name'] !== 'string') return false;
  const hasDatum = Object.hasOwn(value, 'datum');
  const hasDatumEnsemble = Object.hasOwn(value, 'datum_ensemble');
  switch (value['type']) {
    case 'GeodeticCRS':
    case 'GeographicCRS':
    case 'VerticalCRS':
      return (
        hasDatum !== hasDatumEnsemble &&
        hasObjectMember(value, hasDatum ? 'datum' : 'datum_ensemble')
      );
    case 'EngineeringCRS':
    case 'ParametricCRS':
    case 'TemporalCRS':
      return hasObjectMember(value, 'datum');
    case 'ProjectedCRS':
    case 'DerivedEngineeringCRS':
    case 'DerivedGeodeticCRS':
    case 'DerivedGeographicCRS':
    case 'DerivedParametricCRS':
    case 'DerivedProjectedCRS':
    case 'DerivedTemporalCRS':
    case 'DerivedVerticalCRS':
      return (
        hasObjectMember(value, 'base_crs') &&
        hasObjectMember(value, 'conversion') &&
        hasObjectMember(value, 'coordinate_system')
      );
    case 'CompoundCRS':
      return (
        Object.hasOwn(value, 'components') &&
        Array.isArray(value['components']) &&
        value['components'].every(isObject)
      );
    default:
      return false;
  }
}
