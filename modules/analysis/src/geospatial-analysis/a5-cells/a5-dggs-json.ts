// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {cellToChildren, getNumChildren, u64ToHex} from 'a5-js';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {A5_MAXIMUM_RESOLUTION, isA5CellAtResolution} from './a5-key-layout';
import {
  createDGGSJSONZoneData,
  MAXIMUM_DGGS_JSON_SUBZONES,
  readDGGSJSONCells,
  type DGGSJSONCellReadback,
  type DGGSJSONNumericProperty,
  type DGGSJSONZoneData
} from './dggs-json-zone-data';

export type A5DGGSJSONProps = {
  /** URI of a DGGRS defining A5 0.8 native hexadecimal IDs and ascending unsigned key order. */
  dggrs: string;
  /** Ancestral A5 cell at ancestorResolution. */
  ancestor: bigint;
  ancestorResolution: number;
  /** Single output resolution at or below the ancestral zone, at most 29. */
  resolution: number;
  cells: ArrayLike<bigint> | DGGSJSONCellReadback;
  properties: Readonly<Record<string, DGGSJSONNumericProperty>>;
};

/**
 * Writes OGC API – DGGS zone data for a caller-described A5 0.8 DGGRS. The document uses
 * the native hexadecimal ancestor ID and ascending uint64 child order. Missing cells are null.
 * A base face has five children at resolution 1; subsequent refinements have four.
 */
export function createA5DGGSJSON(props: A5DGGSJSONProps): DGGSJSONZoneData {
  const id = 'createA5DGGSJSON';
  const {dggrs: inputURI, ancestor, ancestorResolution, resolution, properties} = props;
  validateRequirement(
    id,
    typeof inputURI === 'string' && URL.canParse(inputURI),
    'dggrs must be an absolute URI for the A5 0.8 DGGRS'
  );
  const parsedURI = new URL(inputURI);
  const {href: dggrs, pathname, search, hash} = parsedURI;
  // WHATWG serialization can retain characters that RFC 3986 forbids in these components.
  validateRequirement(
    id,
    !/[^A-Za-z0-9:/?#\[\]@!$&'()*+,;=._~%\-]|%(?![0-9A-Fa-f]{2})/.test(dggrs) &&
      !/[\[\]]/.test(pathname + search + hash) &&
      !hash.slice(1).includes('#'),
    'dggrs must serialize as a URI with escaped characters and valid percent encodings'
  );
  validateCapacity(id, 'ancestorResolution', ancestorResolution, 0, A5_MAXIMUM_RESOLUTION);
  validateCapacity(id, 'resolution', resolution, ancestorResolution, A5_MAXIMUM_RESOLUTION);
  validateRequirement(
    id,
    isA5CellAtResolution(ancestor, ancestorResolution),
    'ancestor must be a native A5 key at ancestorResolution'
  );
  const subZones = getNumChildren(ancestorResolution, resolution);
  validateCapacity(id, 'sub-zone count', subZones, 1, MAXIMUM_DGGS_JSON_SUBZONES);
  const cells = readDGGSJSONCells(id, props.cells, subZones);
  const descendants = cellToChildren(ancestor, resolution);
  descendants.sort((first, second) => (first < second ? -1 : first > second ? 1 : 0));
  const slots = new Map(descendants.map((cell, index) => [cell, index]));
  return createDGGSJSONZoneData(id, {
    dggrs,
    zoneId: u64ToHex(ancestor),
    depth: resolution - ancestorResolution,
    subZones,
    cells,
    getSlot: cell => slots.get(cell),
    properties
  });
}
