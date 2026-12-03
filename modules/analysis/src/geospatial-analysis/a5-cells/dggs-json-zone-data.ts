// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPackedUint32Values,
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Limits one dense property to a million numeric or null values. */
export const MAXIMUM_DGGS_JSON_SUBZONES = 1_048_576;
const DGGS_JSON_SCHEMA_URI =
  'https://schemas.opengis.net/ogcapi/dggs/1.0/core/schemas/dggs-json/dggs-json.json';

export type DGGSJSONNumericProperty = {
  title?: string;
  unit?: string;
  /** Decoded numbers in sparse cell row order. Nonfinite values become null. Extra capacity is ignored. */
  values: ArrayLike<number>;
};

/**
 * Zone data uses null for missing items under OGC Requirement 24F. The published outer
 * schema specifies number items with the OpenAPI nullable keyword. Strict Draft 2020-12
 * validation still treats those items as numbers, so sparse packets fail that item constraint.
 */
export type DGGSJSONZoneData = {
  $schema: string;
  dggrs: string;
  zoneId: string;
  depths: number[];
  schema: {
    $schema: string;
    type: 'object';
    properties: Record<
      string,
      {type: 'number' | ['number', 'null']; title?: string; 'x-ogc-unit'?: string}
    >;
  };
  values: Record<
    string,
    {depth: number; shape: {count: number; subZones: number}; data: (number | null)[]}[]
  >;
};

type ReadbackWords = Uint32Array | Uint8Array | ArrayBuffer;
type ReadbackScalar = number | ReadbackWords;

/** Full output buffer and scalar readbacks for a capacity-bounded aggregation. */
export type DGGSJSONCellReadback = {
  /** Interleaved (low, high) words. Any tail past count is ignored. */
  cells: ReadbackWords;
  status: {
    count: ReadbackScalar;
    requiredCount: ReadbackScalar;
    overflow: ReadbackScalar;
    complete?: ReadbackScalar;
    candidateOverflow?: ReadbackScalar;
    inputIncomplete?: ReadbackScalar;
    unresolvedCount?: ReadbackScalar;
  };
};

/** Decodes only the live rows of a certified or nonoverflowing cell table. */
export function readDGGSJSONCells(
  id: string,
  source: ArrayLike<bigint> | DGGSJSONCellReadback,
  subZones: number
): ArrayLike<bigint> {
  if (!('cells' in source)) {
    validateCapacity(id, 'cells.length', source.length, 0, subZones);
    return source;
  }
  const {status} = source;
  const count = readScalar(id, 'count', status.count, subZones);
  const requiredCount = readScalar(id, 'requiredCount', status.requiredCount, 0xffffffff);
  const overflow = readScalar(id, 'overflow', status.overflow, 1);
  const complete =
    status.complete === undefined ? undefined : readScalar(id, 'complete', status.complete, 1);
  const loss = (['candidateOverflow', 'inputIncomplete', 'unresolvedCount'] as const).some(name => {
    const reported = status[name];
    return reported !== undefined && readScalar(id, name, reported, 0xffffffff) !== 0;
  });
  validateRequirement(
    id,
    count === requiredCount && overflow === 0 && complete !== 0 && !loss,
    'cells.status must describe a complete, nonoverflowing table'
  );
  const words = getPackedUint32Values(source.cells);
  validateRequirement(
    id,
    words.length % 2 === 0,
    'cells.cells must have whole low/high word pairs'
  );
  validateCapacity(id, 'cells.status.count', count, 0, words.length / 2);
  const cells = new BigUint64Array(count);
  for (let row = 0; row < count; row++) {
    cells[row] = BigInt(words[2 * row]) | (BigInt(words[2 * row + 1]) << 32n);
  }
  return cells;
}

/** Encodes one depth from independently computed zone slots. */
export function createDGGSJSONZoneData(
  id: string,
  props: {
    dggrs: string;
    zoneId: string;
    depth: number;
    subZones: number;
    cells: ArrayLike<bigint>;
    getSlot: (cell: bigint) => number | undefined;
    properties: Readonly<Record<string, DGGSJSONNumericProperty>>;
  }
): DGGSJSONZoneData {
  const {dggrs, zoneId, depth, subZones, cells, getSlot, properties} = props;
  const slots = new Uint32Array(cells.length);
  const occupied = new Uint8Array(subZones);
  for (let row = 0; row < cells.length; row++) {
    const slot = getSlot(cells[row]);
    validateRequirement(
      id,
      slot !== undefined && slot >= 0 && slot < subZones,
      `cells[${row}] must belong to zoneId at relative depth ${depth}`
    );
    validateRequirement(id, occupied[slot] === 0, `cells[${row}] duplicates a sub-zone`);
    occupied[slot] = 1;
    slots[row] = slot;
  }
  const schemaProperties: DGGSJSONZoneData['schema']['properties'] = Object.create(null);
  const values: DGGSJSONZoneData['values'] = Object.create(null);
  for (const [name, property] of Object.entries(properties)) {
    const valuesType = Object.prototype.toString.call(property.values);
    validateRequirement(
      id,
      !['[object ArrayBuffer]', '[object DataView]', '[object Uint8Array]'].includes(valuesType),
      `properties.${name}.values must be decoded numeric elements`
    );
    validateRequirement(
      id,
      property.values.length >= cells.length,
      `properties.${name}.values must have ${cells.length} values`
    );
    const data: (number | null)[] = new Array(subZones).fill(null);
    for (let row = 0; row < slots.length; row++) {
      const value = property.values[row];
      validateRequirement(
        id,
        typeof value === 'number',
        `properties.${name}.values[${row}] must be numeric`
      );
      data[slots[row]] = Number.isFinite(value) ? value : null;
    }
    schemaProperties[name] = {
      type: ['number', 'null'],
      ...(property.title === undefined ? {} : {title: property.title}),
      ...(property.unit === undefined ? {} : {'x-ogc-unit': property.unit})
    };
    values[name] = [{depth, shape: {count: subZones, subZones}, data}];
  }
  return {
    $schema: DGGS_JSON_SCHEMA_URI,
    dggrs,
    zoneId,
    depths: [depth],
    schema: {
      $schema: 'https://json-schema.org/draft/2020-12/schema',
      type: 'object',
      properties: schemaProperties
    },
    values
  };
}

function readScalar(id: string, name: string, input: ReadbackScalar, maximum: number): number {
  const words = typeof input === 'number' ? [input] : getPackedUint32Values(input);
  validateRequirement(id, words.length === 1, `cells.status.${name} must have one uint32 word`);
  const value = words[0];
  validateCapacity(id, `cells.status.${name}`, value, 0, maximum);
  return value;
}
