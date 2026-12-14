// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import type {GPUDataFrameQueryParameters} from '@luma.gl/graph/gpu-dataframe';
import type {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';

/** Only source-order projections can be intersected with original feature masks. */
export function addSelectionQuery(
  graph: GPUCommandGraph<GPUDataFrameQueryParameters>,
  query: GPUSQLQuery,
  rowCount: number,
  selectionField?: string
) {
  if (query.explain().execution !== 'projection' || !query.supportsGraphContribution)
    throw new Error(
      'Selection SQL requires a source-aligned SELECT without joins, grouping, sorting or paging.'
    );
  const id = 'selection-query';
  graph.add(query, {id});
  const result = graph.getContribution(id, query);
  if (
    !('selectionMask' in result) ||
    !result.selectionMask ||
    result.selectionMask.length !== rowCount
  )
    throw new Error('Selection SQL must have one input row per source row.');
  // A physical predicate mask can include the underlying zero of a null Arrow
  // value. Intersect the requested projected column's validity on the GPU.
  const validity =
    selectionField === undefined ? undefined : result.getColumn(selectionField).validity;
  return validity ? [result.selectionMask, validity] : [result.selectionMask];
}

export type SelectionBuffers = {mask: Buffer; rows: Buffer; count: Buffer};

export type ResidentSelection = SelectionBuffers & {
  isCurrent(): boolean;
  retain(): () => void;
  readCount(signal?: AbortSignal): Promise<number>;
  /** Offset is in the selected prefix. Pages stop at the last match. */
  readPage(offset: number, limit: number, signal?: AbortSignal): Promise<Uint32Array>;
  readRows(signal?: AbortSignal): Promise<Uint32Array>;
};

/** Share one count read per generation. Each page pins the buffers until its read settles. */
export function exposeSelection(
  buffers: SelectionBuffers,
  lifetime: Pick<ResidentSelection, 'isCurrent' | 'retain'>,
  capacity: number
): ResidentSelection {
  const {rows, count} = buffers;
  const {isCurrent, retain} = lifetime;
  let pending: Promise<number> | undefined;
  function check(signal?: AbortSignal) {
    signal?.throwIfAborted();
    if (!isCurrent()) throw new Error('The selected range has changed.');
  }

  async function readCount(signal?: AbortSignal) {
    check(signal);
    const release = retain();
    try {
      pending ??= count
        .readAsync(0, 4)
        .then(bytes => {
          const length = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getUint32(
            0,
            true
          );
          if (length > capacity) throw new Error('Invalid range selection count.');
          return length;
        })
        .catch(error => {
          pending = undefined;
          throw error;
        });
      const length = await pending;
      check(signal);
      return length;
    } finally {
      release();
    }
  }

  async function readPage(offset: number, limit: number, signal?: AbortSignal) {
    check(signal);
    if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(limit) || limit < 0)
      throw new RangeError('Selection offset and limit must be nonnegative safe integers.');
    if (!limit || offset >= capacity) return new Uint32Array();
    const release = retain();
    try {
      const length = Math.min(limit, (await readCount(signal)) - offset);
      check(signal);
      if (length <= 0) return new Uint32Array();
      const data = await rows.readAsync(offset * 4, length * 4);
      check(signal);
      if (data.byteLength !== length * 4) throw new Error('Incomplete selection page.');
      const aligned = data.byteOffset % 4 ? new Uint8Array(data) : data;
      return new Uint32Array(aligned.buffer, aligned.byteOffset, length);
    } finally {
      release();
    }
  }
  return {
    ...buffers,
    isCurrent,
    retain,
    readCount,
    readPage,
    readRows: signal => readPage(0, capacity, signal)
  };
}

/** Compare parameters by name and value, even for freshly constructed input objects. */
export function selectionParameterKey(parameters?: GPUDataFrameQueryParameters) {
  const entries = Object.entries(parameters ?? {}).sort(([left], [right]) =>
    left < right ? -1 : Number(left !== right)
  );
  return [entries.length, ...entries.flat()];
}
