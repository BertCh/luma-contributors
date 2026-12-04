// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {detectDelimiter, parseCsvRows} from './csv-rows.mjs';

export {CSV_DELIMITERS} from './csv-rows.mjs';

/**
 * Incremental CSV record framing for resumable remote streams. Bytes may be split anywhere,
 * including inside a multi-byte character, a line or a quoted (multi-line) field; the incomplete
 * trailing record is carried to the next push. CSVLoader parses the header and completed chunks.
 * Fixed row counts keep the chunk ordinal, row offset and byte offset split-independent, which
 * lets {@link ResumeBatchDedupe} drop re-delivered chunks.
 */
export type CsvRowChunk = Readonly<{
  ordinal: number;
  /** Data rows (excluding the header) before this chunk. */
  rowOffset: number;
  /** UTF-8 byte offset just past the last record in this chunk. */
  byteEnd: number;
  rows: string[][];
  fingerprint: string;
}>;

const UTF8_BOM_BYTE_LENGTH = 3;
// Match the whole-file path, whose decoder consumes one BOM before the CSV reader strips another.
const MAXIMUM_LEADING_BOMS = 2;

function getUtf8Length(codePoint: number): number {
  return codePoint < 0x80 ? 1 : codePoint < 0x800 ? 2 : codePoint < 0x10000 ? 3 : 4;
}

function fingerprintRows(rows: readonly string[][]): string {
  let hash = 0x811c9dc5;
  for (const row of rows) {
    for (const value of row) {
      for (let index = 0; index < value.length; index++)
        hash = Math.imul(hash ^ value.charCodeAt(index), 0x01000193) >>> 0;
      hash = Math.imul(hash ^ 0x1f, 0x01000193) >>> 0;
    }
    hash = Math.imul(hash ^ 0x1e, 0x01000193) >>> 0;
  }
  return hash.toString(16);
}

export class CsvChunkParser {
  /** Header cells, set once the first record is complete. */
  header: string[] | undefined;
  /** Data rows emitted or buffered so far. */
  rowCount = 0;

  private readonly chunkRowCount: number;
  // Keep the leading BOM in the decoded stream so byte offsets include it.
  private readonly decoder = new TextDecoder('utf-8', {ignoreBOM: true});
  private delimiter: string | undefined;
  private waiting = '';
  private isFirstText = true;
  private recordText = '';
  private fieldStart = true;
  private inQuotes = false;
  private quotePending = false;
  private carriageReturnPending = false;
  private consumedBytes = 0;
  private pendingRecords: string[] = [];
  private chunkOrdinal = 0;
  private chunkRowOffset = 0;

  constructor(options: {chunkRowCount?: number; delimiter?: string} = {}) {
    this.chunkRowCount = options.chunkRowCount ?? 1000;
    this.delimiter = options.delimiter;
  }

  pushBytes(bytes: Uint8Array): CsvRowChunk[] {
    return this.pushText(this.decoder.decode(bytes, {stream: true}), false);
  }

  /** Flushes the final record (no trailing newline required) and the last partial chunk. */
  finish(): CsvRowChunk[] {
    return this.pushText(this.decoder.decode(), true);
  }

  private pushText(text: string, isFinal: boolean): CsvRowChunk[] {
    const chunks: CsvRowChunk[] = [];
    let incoming = text;
    if (this.delimiter === undefined) {
      this.waiting += incoming;
      const newline = this.waiting.indexOf('\n');
      // The delimiter comes from the first line (as in the whole-buffer decoder), so wait for it.
      if (newline < 0 && !isFinal) return chunks;
      this.delimiter = detectDelimiter(this.waiting.replace(/^\uFEFF{1,2}/, ''));
      incoming = this.waiting;
      this.waiting = '';
    }
    for (const character of incoming) this.consumeCharacter(character, chunks);
    if (isFinal) {
      this.quotePending = false;
      this.inQuotes = false;
      if (this.carriageReturnPending) {
        this.carriageReturnPending = false;
        this.endRecord(chunks, true);
      } else if (this.recordText.length) {
        this.endRecord(chunks, false);
      }
      if (this.pendingRecords.length) this.flushChunk(chunks);
    }
    return chunks;
  }

  private consumeCharacter(character: string, chunks: CsvRowChunk[]): void {
    if (
      this.isFirstText &&
      this.consumedBytes < UTF8_BOM_BYTE_LENGTH * MAXIMUM_LEADING_BOMS &&
      character === '\uFEFF'
    ) {
      this.consumedBytes += UTF8_BOM_BYTE_LENGTH;
      return;
    }
    this.isFirstText = false;
    if (this.carriageReturnPending) {
      this.carriageReturnPending = false;
      if (character === '\n') {
        this.consumedBytes++;
        this.endRecord(chunks, true);
        return;
      }
      this.endRecord(chunks, true);
    }
    this.consumedBytes += getUtf8Length(character.codePointAt(0)!);
    if (this.quotePending) {
      this.quotePending = false;
      if (character === '"') {
        this.recordText += character;
        return;
      }
      this.inQuotes = false;
    }
    if (this.inQuotes) {
      this.recordText += character;
      if (character === '"') this.quotePending = true;
      return;
    }
    if (character === '\r') {
      // Delay the chunk offset until the next character distinguishes CR from CRLF.
      this.carriageReturnPending = true;
    } else if (character === '\n') {
      this.endRecord(chunks, true);
    } else {
      this.recordText += character;
      this.inQuotes = character === '"' && this.fieldStart;
      this.fieldStart = character === this.delimiter;
    }
  }

  private endRecord(chunks: CsvRowChunk[], terminated: boolean): void {
    const completed = terminated ? `${this.recordText}\n` : this.recordText;
    this.recordText = '';
    this.fieldStart = true;
    if (!this.header) {
      this.header = parseCsvRows(completed, this.delimiter)[0];
      return;
    }
    this.pendingRecords.push(completed);
    this.rowCount++;
    if (this.pendingRecords.length >= this.chunkRowCount) this.flushChunk(chunks);
  }

  private flushChunk(chunks: CsvRowChunk[]): void {
    const rows = parseCsvRows(this.pendingRecords.join(''), this.delimiter);
    if (rows.length !== this.pendingRecords.length) {
      throw new Error('CSVLoader row count differs from the framed CSV records');
    }
    this.pendingRecords = [];
    chunks.push({
      ordinal: this.chunkOrdinal++,
      rowOffset: this.chunkRowOffset,
      byteEnd: this.consumedBytes,
      rows,
      fingerprint: fingerprintRows(rows)
    });
    this.chunkRowOffset += rows.length;
  }
}
