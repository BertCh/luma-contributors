// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RunBuffer} from '../../../define-run';
import type {RunPeek} from '../../../interaction';
import type {RunRead} from '../../../run-readbacks';

function getTerrainDisplayRange(source: RunBuffer) {
  const {byteOffset, length, rowByteLength} = source.view;
  return {byteOffset, byteLength: length * rowByteLength};
}

/** Read just the packed uint32 view of a terrain display output. */
export async function readTerrainDisplayWords(read: RunRead, source: RunBuffer<'uint32'>) {
  const {byteOffset, byteLength} = getTerrainDisplayRange(source);
  const bytes = await read(source, byteOffset, byteLength);
  return new Uint32Array(
    bytes.buffer,
    bytes.byteOffset,
    bytes.byteLength / Uint32Array.BYTES_PER_ELEMENT
  );
}

/** Subscribe the terrain pointer to the same packed range used by the display read. */
export function peekTerrainDisplayView(peek: RunPeek, source: RunBuffer) {
  return peek(source, getTerrainDisplayRange(source));
}
