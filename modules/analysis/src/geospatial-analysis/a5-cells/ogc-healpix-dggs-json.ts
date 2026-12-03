// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Ellipsoid, EllipsoidMetrics} from '@math.gl/geospatial/ellipsoid';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createDGGSJSONZoneData,
  MAXIMUM_DGGS_JSON_SUBZONES,
  readDGGSJSONCells,
  type DGGSJSONCellReadback,
  type DGGSJSONNumericProperty,
  type DGGSJSONZoneData
} from './dggs-json-zone-data';

const HEALPIX_DGGRS = 'https://www.opengis.net/def/dggrs/OGC/1.0/HEALPix';
/** The single-letter text ZIRS selects levels A–Z. */
const MAXIMUM_HEALPIX_TEXT_ORDER = 25;
/** The DGGRS' 52-bit sub-rhombus index permits 26 refinement levels below the root. */
const MAXIMUM_HEALPIX_ORDER = 26;
const WGS84_METRICS = new EllipsoidMetrics(Ellipsoid.WGS84.toSpheroid());

export type OGCHealpixDGGSJSONProps = {
  /** The keys were indexed on WGS84 authalic latitudes, using the 0° prime meridian. */
  latitudeModel: 'WGS84-authalic';
  /** NESTED keys or NUNIQ/UNIQ keys. Defaults to NESTED. */
  scheme?: 'nested' | 'uniq';
  /** NESTED index of the ancestral rhombus at ancestorOrder even for UNIQ data. */
  ancestor: bigint;
  ancestorOrder: number;
  /** Order of the supplied cells, at most 26 and at most ten levels finer than the ancestor. */
  order: number;
  cells: ArrayLike<bigint> | DGGSJSONCellReadback;
  properties: Readonly<Record<string, DGGSJSONNumericProperty>>;
};

/**
 * Exports OGC Annex B.8 HEALPix zone data, remapping NESTED/NUNIQ keys to the published textual
 * zone identifier and descendant scanline order. The input keys must represent the WGS84 DGGS.
 * To index geodetic observations, convert their latitudes before the point-to-cell stage.
 */
export function createOGCHealpixDGGSJSON(props: OGCHealpixDGGSJSONProps): DGGSJSONZoneData {
  const id = 'createOGCHealpixDGGSJSON';
  const {scheme = 'nested', order, ancestorOrder, ancestor, properties} = props;
  validateRequirement(
    id,
    props.latitudeModel === 'WGS84-authalic',
    "latitudeModel must be 'WGS84-authalic'"
  );
  validateRequirement(
    id,
    scheme === 'nested' || scheme === 'uniq',
    "scheme must be 'nested' or 'uniq'"
  );
  validateCapacity(id, 'ancestorOrder', ancestorOrder, 0, MAXIMUM_HEALPIX_TEXT_ORDER);
  validateCapacity(id, 'order', order, ancestorOrder, MAXIMUM_HEALPIX_ORDER);
  const depth = order - ancestorOrder;
  const subZones = 4 ** depth;
  validateCapacity(id, 'sub-zone count', subZones, 1, MAXIMUM_DGGS_JSON_SUBZONES);
  const ancestorShift = 2n * BigInt(ancestorOrder);
  const faceSize = 1n << ancestorShift;
  validateRequirement(
    id,
    typeof ancestor === 'bigint' && ancestor >= 0n && ancestor < 12n * faceSize,
    'ancestor must be a NESTED index at ancestorOrder'
  );
  const nestedFace = Number(ancestor >> ancestorShift);
  // In each latitude band NESTED starts at the prime meridian and Annex B.8 at the antimeridian.
  const ogcFace = (nestedFace & ~3) | ((nestedFace + 2) & 3);
  const levelLetter = String.fromCharCode('A'.charCodeAt(0) + ancestorOrder);
  const faceDigit = ogcFace.toString(16).toUpperCase();
  const subIndex = getScanlineSlot(ancestor & (faceSize - 1n), ancestorOrder)
    .toString(16)
    .toUpperCase();
  const descendantShift = 2n * BigInt(depth);
  const descendantMask = (1n << descendantShift) - 1n;
  const uniqMarker = scheme === 'uniq' ? 4n << (2n * BigInt(order)) : 0n;
  return createDGGSJSONZoneData(id, {
    dggrs: HEALPIX_DGGRS,
    zoneId: `${levelLetter}${faceDigit}-${subIndex}`,
    depth,
    subZones,
    cells: readDGGSJSONCells(id, props.cells, subZones),
    getSlot(cell) {
      if (typeof cell !== 'bigint') return undefined;
      const nested = cell - uniqMarker;
      if (nested < 0n || nested >> descendantShift !== ancestor) return undefined;
      return getScanlineSlot(nested & descendantMask, depth);
    },
    properties
  });
}

/** Converts WGS84 geodetic latitude in degrees to equal-area latitude in degrees. */
export function getWGS84AuthalicLatitude(latitude: number): number {
  validateRequirement(
    'getWGS84AuthalicLatitude',
    Number.isFinite(latitude) && Math.abs(latitude) <= 90,
    'latitude must be in [-90, 90] degrees'
  );
  return WGS84_METRICS.latitudeToAuxiliary(latitude, 'authalic');
}

function getScanlineSlot(morton: bigint, order: number): number {
  let eastNorth = 0;
  let westNorth = 0;
  for (let bit = 0; bit < order; bit++) {
    const stride = 2 ** bit;
    eastNorth += stride * Number(morton & 1n);
    westNorth += stride * Number((morton >> 1n) & 1n);
    morton >>= 2n;
  }
  const side = 2 ** order;
  // Scanlines advance northeast; successive lines advance southeast, opposite to westNorth.
  return (side - 1 - westNorth) * side + eastNorth;
}
