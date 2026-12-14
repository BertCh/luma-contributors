// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';

type BrushResult = {mask: Buffer; isCurrent(): boolean; retain(): () => void};

// Readers can borrow a current selection until submission. Keeping an old row
// snapshot for undo never pins the WebGPU allocations or serializes a buffer.
const masks = new WeakMap<readonly number[], BrushResult>();
const validatedProfileRows = new WeakMap<readonly number[], number>();

export function rememberBrushMask(
  rows: readonly number[],
  values: readonly number[],
  result: BrushResult
) {
  if (result.mask.byteLength === values.length * 4) {
    masks.set(rows, result);
    // A compaction of sequential IDs is already distinct and in bounds.
    validatedProfileRows.set(rows, values.length);
  }
}

/** Validate an immutable selection at ingestion, independent of which column consumes it. */
export function validateProfileRows(rows: readonly number[], count: number) {
  if (validatedProfileRows.get(rows) === count) return;
  const seen = new Set<number>();
  for (const row of rows) {
    if (!Number.isInteger(row) || row < 0 || row >= count || seen.has(row))
      throw new Error('Inspector row IDs must be distinct indices into the source column.');
    seen.add(row);
  }
  validatedProfileRows.set(rows, count);
}

export function hasBrushMask(rows: readonly number[]) {
  const result = masks.get(rows);
  return Boolean(result && !result.mask.destroyed && result.isCurrent());
}

export function findBrushMask(device: Device, rows: readonly number[], count: number) {
  const result = masks.get(rows);
  if (
    !result ||
    result.mask.device !== device ||
    result.mask.byteLength !== count * 4 ||
    result.mask.destroyed ||
    !result.isCurrent()
  )
    return;
  return result;
}
