// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {ContributorSeries} from './contributor-data';
import type {ContributorView} from './contributor-plan';

export type ContributorColumn = {
  label: string;
  /** Optional series identifier, unique within a chart and stable across refreshes. */
  id?: string;
  /** Optional output path from getContributorChartOptions, independent of display label. */
  field?: string;
  /** Set only on series with identical row identities and ordering. Enables comparisons. */
  rowGroup?: string | symbol;
  buffer: Pick<Buffer, 'byteLength' | 'readAsync'>;
  format: 'float32' | 'uint32' | 'sint32';
  /** Live rows after checking status, excluding capacity padding. */
  count: number;
  /** Offset of the first component and distance between successive rows, in bytes. */
  byteOffset?: number;
  byteStride?: number;
  noDataValue?: number;
  unit?: string;
  view?: ContributorView;
  categories?: Readonly<Record<number, string>>;
};

type ResultOwner = {retain(): () => void; isCurrent?(): boolean};

/** Explicit inspection only. Read at most 4,096 rows and 64 KiB, then detach from GPU storage. */
export async function readContributorSeries(
  owner: ResultOwner,
  {buffer, format, count, byteOffset = 0, byteStride = 4, noDataValue, ...series}: ContributorColumn
): Promise<ContributorSeries> {
  const end = byteOffset + (count ? (count - 1) * byteStride + 4 : 0);
  if (
    !Number.isSafeInteger(count) ||
    count < 0 ||
    !Number.isSafeInteger(byteOffset) ||
    byteOffset < 0 ||
    byteOffset % 4 ||
    !Number.isSafeInteger(byteStride) ||
    byteStride < 4 ||
    byteStride % 4 ||
    !Number.isSafeInteger(end) ||
    end > buffer.byteLength
  ) {
    throw new RangeError('Chart rows must be word-aligned and fit the source buffer');
  }
  const length = Math.min(count, 4096, 1 + Math.floor((65536 - 4) / byteStride));
  const values = new Float64Array(length);
  const sentinel =
    format === 'float32' && noDataValue !== undefined ? Math.fround(noDataValue) : noDataValue;
  function checkCurrent() {
    if (owner.isCurrent?.() === false) throw new Error('Chart result is no longer current');
  }
  checkCurrent();
  if (length) {
    const release = owner.retain();
    try {
      const bytes = await buffer.readAsync(byteOffset, (length - 1) * byteStride + 4);
      checkCurrent();
      const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
      const method =
        format === 'float32' ? 'getFloat32' : format === 'uint32' ? 'getUint32' : 'getInt32';
      for (let index = 0; index < length; index++) {
        const value = data[method](index * byteStride, true);
        values[index] = value === sentinel ? NaN : value;
      }
    } finally {
      release();
    }
  }
  return {...series, values, totalCount: count, validCount: count};
}
