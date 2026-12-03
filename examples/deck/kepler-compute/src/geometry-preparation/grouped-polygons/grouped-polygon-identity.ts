// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DataType, makeVector, type Data, type Field, type Vector} from 'apache-arrow';

export const GROUPED_POLYGON_FEATURE_ID_METADATA = 'kepler:grouped-polygon-feature-id';

const utf8Decoder = new TextDecoder('utf-8', {ignoreBOM: true});
const chunkOffsetsByColumn = new WeakMap<Vector, Float64Array>();

export function getGroupedPolygonIdColumn(field: Field | undefined): string | undefined {
  return field?.metadata.get('ARROW:extension:name') === 'geoarrow.multipolygon'
    ? field.metadata.get(GROUPED_POLYGON_FEATURE_ID_METADATA)
    : undefined;
}

/** Read sequentially with one pass over the physical chunks. */
export function* iterateGroupedPolygonIds(column: Vector): IterableIterator<string | null> {
  for (const chunk of column.data) {
    if (isNumericIdType(chunk.type)) {
      const values = makeVector(chunk);
      for (let row = 0; row < chunk.length; row++) yield formatNumericId(values.get(row));
    } else {
      for (let row = 0; row < chunk.length; row++) yield readChunkId(chunk, row);
    }
  }
}

/** Resolve a picked row, tooltip row or dictionary key by indexed chunk boundaries. */
export function readGroupedPolygonId(column: Vector, row: number): string | null {
  if (!Number.isInteger(row) || row < 0 || row >= column.length) return null;
  if (isNumericIdType(column.type)) return formatNumericId(column.get(row));
  const chunks = column.data;
  if (chunks.length === 1) return readChunkId(chunks[0], row);
  let offsets = chunkOffsetsByColumn.get(column);
  if (!offsets) {
    offsets = new Float64Array(chunks.length + 1);
    for (let chunkIndex = 0; chunkIndex < chunks.length; chunkIndex++) {
      offsets[chunkIndex + 1] = offsets[chunkIndex] + chunks[chunkIndex].length;
    }
    chunkOffsetsByColumn.set(column, offsets);
  }
  // Find the first end offset above row, skipping empty chunks with repeated offsets.
  let lower = 0;
  let upper = chunks.length - 1;
  while (lower < upper) {
    const middle = lower + Math.floor((upper - lower) / 2);
    if (row < offsets[middle + 1]) upper = middle;
    else lower = middle + 1;
  }
  return readChunkId(chunks[lower], row - offsets[lower]);
}

function readChunkId(chunk: Data, row: number): string | null {
  if (!chunk.getValid(row)) return null;
  if (DataType.isDictionary(chunk.type)) {
    if (!chunk.dictionary) throw new Error('Dictionary source row requires its chunk dictionary');
    return readGroupedPolygonId(chunk.dictionary, Number(chunk.values[row]));
  }
  if (DataType.isUtf8(chunk.type) || DataType.isLargeUtf8(chunk.type)) {
    // Arrow's UTF-8 getter discards leading U+FEFF. Preserve it as part of the ID.
    return utf8Decoder.decode(
      chunk.values.subarray(Number(chunk.valueOffsets[row]), Number(chunk.valueOffsets[row + 1]))
    );
  }
  return null;
}

function isNumericIdType(type: DataType): boolean {
  return DataType.isInt(type) || DataType.isFloat(type);
}

function formatNumericId(value: unknown): string | null {
  return typeof value === 'bigint' || (typeof value === 'number' && Number.isSafeInteger(value))
    ? String(value)
    : null;
}
