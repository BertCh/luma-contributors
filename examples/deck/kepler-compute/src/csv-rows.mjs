// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// @ts-check

import {CSVLoader} from '@loaders.gl/tables/csv/bundled';

export const CSV_DELIMITERS = /** @type {const} */ ([',', ';', '\t', '|']);

/** @param {string} text */
export function detectDelimiter(text) {
  const newline = text.indexOf('\n');
  const firstLine = text.slice(0, newline >= 0 ? newline : 4096);
  /** @type {string} */
  let best = ',';
  let bestCount = 0;
  for (const delimiter of CSV_DELIMITERS) {
    const count = firstLine.split(delimiter).length - 1;
    if (count > bestCount) {
      best = delimiter;
      bestCount = count;
    }
  }
  return best;
}

/**
 * Reads raw records, including any header and blank records, for Kepler's own Arrow inference.
 * @param {string} text
 * @param {string} [delimiter] Set by callers that already selected a delimiter or framed a stream.
 * @returns {string[][]}
 */
export function parseCsvRows(text, delimiter) {
  if (delimiter === undefined) {
    text = text.replace(/^\uFEFF/, '');
    delimiter = detectDelimiter(text);
  }
  if (!text) return [];

  // The row loader uses a single record terminator. Normalize mixed endings while shielding
  // quoted fields, including embedded CR/LF and doubled quotes, from the replacement.
  if (text.includes('\r')) {
    const escapedDelimiter = delimiter.replace(/[.*+?^${}()|[\]\\-]/g, '\\$&');
    const boundary = `[${escapedDelimiter}\\r\\n]`;
    const quotedFieldOrCarriageReturn = new RegExp(
      `(?<=^|${boundary})"(?:[^"]|"")*(?:"(?=${boundary}|$)|$)|\\r\\n?`,
      'g'
    );
    text = text.replace(quotedFieldOrCarriageReturn, match => (match[0] === '\r' ? '\n' : match));
  }

  // The installed row parser forwards delimiter and newline to its tokenizer.
  const csv = /** @type {const} */ ({
    shape: 'array-row-table',
    header: false,
    dynamicTyping: false,
    skipEmptyLines: false,
    schemaInference: 'first-batch',
    delimiter,
    delimitersToGuess: Array.of(delimiter),
    newline: '\n'
  });
  const table = CSVLoader.parseTextSync(text, {csv});
  if (!('shape' in table) || table.shape !== 'array-row-table') {
    throw new Error('CSVLoader did not return array rows');
  }
  const rows = table.data;
  const last = rows.at(-1);
  // A final record terminator closes the last record. The loader also emits a synthetic empty row.
  if (text.endsWith('\n') && last?.length === 1 && last[0] === '') rows.pop();
  return rows;
}
