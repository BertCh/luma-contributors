// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {isPlainRecordPrototype} from '../kernels/construction-snapshot';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import type {GPURepresentationFrame} from './representation-descriptor';

/** Resolves the registry identity and checks agreement among the supplied CRS declarations. @internal */
export function resolveRepresentationCRS(id: string, frame: GPURepresentationFrame, path: string) {
  const declared = frame.coordinateReferenceSystem;
  const contextual = frame.spatialContext?.frame?.crs;
  const name = `${path}.coordinateReferenceSystem`;
  validateRequirement(
    id,
    declared === undefined ||
      (isRecord(declared) &&
        (declared.authority === undefined || isNonEmptyText(declared.authority)) &&
        (declared.wellKnownText === undefined || isNonEmptyText(declared.wellKnownText)) &&
        (declared.projectionJson === undefined || isRecord(declared.projectionJson))),
    `${name} must contain valid authority, WKT or projection JSON metadata when supplied`
  );
  const authority = declared?.authority;
  const wellKnownText = declared?.wellKnownText;
  const projectionJson = declared?.projectionJson;
  validateRequirement(
    id,
    declared === undefined ||
      authority !== undefined ||
      wellKnownText !== undefined ||
      projectionJson !== undefined,
    `${name} must declare an authority, WKT or projection JSON`
  );

  // Apply the raster context rule to root identifiers only. IDs of base CRSs, datums and
  // operations describe components of the CRS and are independent of the root identifier.
  const serialized = serializeProjectionJSON(id, name, projectionJson);
  const captured: unknown = serialized === undefined ? undefined : JSON.parse(serialized);
  const jsonIdentifier = isRecord(captured) ? captured['id'] : undefined;
  const identifiers = [
    authority === undefined ? undefined : normalizeCRSIdentifier(authority),
    isRecord(jsonIdentifier)
      ? getAuthorityIdentifier(jsonIdentifier['authority'], jsonIdentifier['code'])
      : undefined,
    ...getWktRootIdentifiers(id, name, wellKnownText)
  ].filter(identifier => identifier !== undefined);
  const [declaredAuthority] = identifiers;
  validateRequirement(
    id,
    identifiers.every(identifier => identifier === declaredAuthority),
    `${name} authority identifiers must agree`
  );
  const contextualAuthority =
    contextual === undefined ? undefined : normalizeCRSIdentifier(contextual);
  validateRequirement(
    id,
    declaredAuthority === undefined ||
      contextualAuthority === undefined ||
      declaredAuthority === contextualAuthority,
    `${name}.authority must match ${path}.spatialContext.frame.crs when both are supplied`
  );
  return {
    authority: declaredAuthority ?? contextualAuthority,
    wellKnownText,
    projectionJson: serialized
  };
}

function getWktRootIdentifiers(id: string, name: string, text: string | undefined) {
  if (text === undefined) return [];
  let root: ReturnType<typeof parseWKTCRS>['root'] | undefined;
  try {
    root = parseWKTCRS(text).root;
  } catch {
    // Report syntax errors with the contributor and prop path.
  }
  validateRequirement(
    id,
    root !== undefined,
    `${name}.wellKnownText must contain valid CRS syntax`
  );
  return root.values.flatMap(value => {
    if (value.type !== 'node') return [];
    const keyword = value.keyword.toUpperCase();
    if (keyword !== 'AUTHORITY' && keyword !== 'ID') return [];
    const [authority, code] = value.values;
    return [
      getAuthorityIdentifier(
        authority?.type === 'string' ? authority.value : undefined,
        code?.type === 'number' || code?.type === 'string' ? code.value : undefined
      )
    ];
  });
}

function getAuthorityIdentifier(authority: unknown, code: unknown): string | undefined {
  return isNonEmptyText(authority) &&
    (isNonEmptyText(code) || (typeof code === 'number' && Number.isFinite(code)))
    ? normalizeCRSIdentifier(`${authority}:${code}`)
    : undefined;
}

function serializeProjectionJSON(
  id: string,
  path: string,
  value: Readonly<Record<string, unknown>> | undefined
) {
  if (value === undefined) return undefined;
  let serialized: string | undefined;
  try {
    serialized = encodeJSONValue(value, new Set());
  } catch {
    // Report invalid trees and cycles with the contributor and prop path.
  }
  validateRequirement(
    id,
    serialized !== undefined,
    `${path}.projectionJson must be serializable as JSON with finite numbers and defined values`
  );
  return serialized;
}

function encodeJSONValue(value: unknown, parents: Set<object>): string {
  if (
    value === null ||
    typeof value === 'string' ||
    typeof value === 'boolean' ||
    (typeof value === 'number' && Number.isFinite(value))
  ) {
    return JSON.stringify(value);
  }
  if (
    (!Array.isArray(value) && !isRecord(value)) ||
    parents.has(value) ||
    Object.getOwnPropertySymbols(value).length !== 0
  ) {
    throw new TypeError('Invalid JSON value');
  }
  parents.add(value);
  let members: string;
  if (Array.isArray(value)) {
    const keys = Object.keys(value);
    if (keys.length !== value.length || !keys.every((key, index) => key === String(index))) {
      throw new TypeError('Invalid JSON array');
    }
    members = `[${keys.map((_, index) => encodeJSONValue(value[index], parents)).join(',')}]`;
  } else {
    const keys = Object.keys(value);
    if (keys.length !== Object.getOwnPropertyNames(value).length) {
      throw new TypeError('Invalid JSON object');
    }
    const entries = keys
      .sort()
      .map(key => `${JSON.stringify(key)}:${encodeJSONValue(value[key], parents)}`);
    members = `{${entries.join(',')}}`;
  }
  parents.delete(value);
  return members;
}

function isRecord(value: unknown): value is Readonly<Record<string, unknown>> {
  return (
    value !== null &&
    typeof value === 'object' &&
    isPlainRecordPrototype(Object.getPrototypeOf(value))
  );
}

function isNonEmptyText(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}
