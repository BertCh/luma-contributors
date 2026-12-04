// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeCRSIdentifier, parseWKTCRS} from '@math.gl/geospatial/crs';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

const AUTHORITY_CODE = /^[A-Za-z][A-Za-z0-9_-]*:[A-Za-z0-9_.-]+$/;

function isObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function parseDefinition(value: unknown): unknown {
  if (typeof value === 'string' && value.trimStart().startsWith('{')) {
    try {
      const parsed: unknown = JSON.parse(value);
      if (isObject(parsed)) return parsed;
    } catch {
      // The value can still be retained as an opaque declaration.
    }
  }
  return value;
}

function getAuthorityCode(value: unknown): string | undefined {
  if (typeof value === 'string') {
    const identifier = normalizeCRSIdentifier(value);
    if (AUTHORITY_CODE.test(identifier)) return identifier;
    if (value.includes('[') || value.includes('(')) {
      try {
        const node = parseWKTCRS(value).root.values.find(
          entry => entry.type === 'node' && /^(ID|AUTHORITY)$/i.test(entry.keyword)
        );
        if (node?.type === 'node') {
          const [authority, code] = node.values;
          if (
            authority?.type === 'string' &&
            (code?.type === 'string' || code?.type === 'number')
          ) {
            return getAuthorityCodeFromParts(authority.value, code.value);
          }
        }
      } catch {
        // A definition without a comparable authority identifier remains opaque.
      }
    }
  } else if (isObject(value) && isObject(value['id'])) {
    return getAuthorityCodeFromParts(value['id']['authority'], value['id']['code']);
  }
  return undefined;
}

function getAuthorityCodeFromParts(authority: unknown, code: unknown): string | undefined {
  if (typeof authority !== 'string' || (typeof code !== 'string' && typeof code !== 'number')) {
    return undefined;
  }
  const identifier = normalizeCRSIdentifier(authority + ':' + code);
  return AUTHORITY_CODE.test(identifier) ? identifier : undefined;
}

function getComparableCode(value: unknown): string | undefined {
  const identifier = getAuthorityCode(value);
  // GeoArrow stores both of these geographic CRSs in longitude/latitude XY order.
  return identifier === 'OGC:CRS84' ? 'EPSG:4326' : identifier;
}

function hasDemonstrableConflict(first: unknown, second: unknown): boolean {
  const firstCode = getComparableCode(first);
  const secondCode = getComparableCode(second);
  return (
    firstCode !== undefined &&
    secondCode !== undefined &&
    firstCode.split(':')[0] === secondCode.split(':')[0] &&
    firstCode !== secondCode
  );
}

/** Retains field precedence and promotes an equivalent inline footer definition. */
export function resolveGeoArrowCRS(
  id: string,
  metadata: Readonly<Record<string, unknown>>,
  footerCRS: unknown,
  frameCRS: string | undefined
): Record<string, unknown> {
  const field = parseDefinition(metadata['crs']);
  const footer = parseDefinition(footerCRS);
  const frame = parseDefinition(frameCRS);
  validateRequirement(
    id,
    !hasDemonstrableConflict(field, footer),
    'geometryColumn CRS declarations in the field and file metadata must agree'
  );
  validateRequirement(
    id,
    !hasDemonstrableConflict(field, frame) && !hasDemonstrableConflict(footer, frame),
    'frame.crs must agree with the geometryColumn absolute CRS'
  );

  const resolved = {...metadata};
  const fieldCode = getComparableCode(field);
  const useInlineFooter =
    !isObject(field) &&
    isObject(footer) &&
    fieldCode !== undefined &&
    fieldCode === getComparableCode(footer);
  const absolute = useInlineFooter ? footer : (field ?? footer ?? frame);
  delete resolved['crs'];
  delete resolved['crs_type'];
  if (absolute === undefined) {
    if (field === null || footer === null) resolved['crs'] = null;
    return resolved;
  }
  if (isObject(absolute)) {
    resolved['crs'] = absolute;
    resolved['crs_type'] = 'projjson';
  } else if (typeof absolute === 'string') {
    const identifier = normalizeCRSIdentifier(absolute);
    resolved['crs'] = AUTHORITY_CODE.test(identifier) ? identifier : absolute;
    if (AUTHORITY_CODE.test(identifier)) resolved['crs_type'] = 'authority_code';
    else if (absolute === field && metadata['crs_type'] !== undefined) {
      resolved['crs_type'] = metadata['crs_type'];
    }
  }
  return resolved;
}
