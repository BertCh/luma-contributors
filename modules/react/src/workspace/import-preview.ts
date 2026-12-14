// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  type MapFeature,
  parseGeoJsonFeatures,
  parsePointTable,
  pointTableFeatures,
  validateMapFeatures
} from '../map/features';
import {publishGridPrecision} from './processing/gpu/gr-1-precision';
import type {RasterGrid} from './processing/raster-grid';
import type {MapDataset} from './session';

export const DELIMITERS = {',': 'Comma', '\t': 'Tab', ';': 'Semicolon', '|': 'Pipe'};
export const MAXIMUM_IMPORT_ROWS = 250_000;
const MAXIMUM_IMPORT_COLUMNS = 512;
const MAXIMUM_IMPORT_CELLS = 4_000_000;
type PointTable = ReturnType<typeof parsePointTable>;

export type ImportPreview = {
  features: MapFeature[];
  details?: string;
  confirmation?: string;
  rejected: number;
  issues: string[];
  error?: string;
  delimiter?: string;
  table?: PointTable;
  hasUnnamedFields?: boolean;
  grid?: Pick<RasterGrid, 'width' | 'height' | 'spacing' | 'firstCenter' | 'float32Bands'>;
};

export function detectDelimiter(text: string) {
  // Inspect only the header. A short or malformed data row must not change its schema.
  const counts = new Map(Object.keys(DELIMITERS).map(delimiter => [delimiter, 0]));
  let quoted = false;
  for (const character of text) {
    if (character === '"') quoted = !quoted;
    if (quoted) continue;
    if (character === '\r' || character === '\n') break;
    if (counts.has(character)) counts.set(character, counts.get(character)! + 1);
  }
  return [...counts].sort((left, right) => right[1] - left[1])[0][0];
}

function validateImportColumnCount(count: number) {
  if (count > MAXIMUM_IMPORT_COLUMNS)
    throw new Error('Import exceeds the limit of 512 distinct columns. Select fewer fields.');
}

export function validateImportDimensions(rows: number, columns: number) {
  if (rows > MAXIMUM_IMPORT_ROWS)
    throw new Error('Import exceeds the limit of 250,000 rows. Split the file before importing.');
  validateImportColumnCount(columns);
  // Leave room for the rows and the numeric and date arrays that the workspace can build.
  if (rows * (1 + 2 * columns) > 2 * MAXIMUM_IMPORT_CELLS)
    throw new Error(
      'Import exceeds the 4,000,000 row-by-column cell budget, including row storage. Split the file or select fewer fields.'
    );
}

export function collectImportColumns(records: Iterable<Record<string, unknown>>) {
  const columns = new Set<string>();
  for (const record of records) {
    for (const key of Object.keys(record)) {
      columns.add(key);
      validateImportColumnCount(columns.size);
    }
  }
  return [...columns];
}

function* getFeatureProperties(features: readonly MapFeature[]) {
  for (const feature of features) yield feature.properties;
}

/** Keep a bounded sample of diagnostics, and require a fresh decision after each remapping. */
export function previewImport(
  input: string | PointTable | unknown[],
  delimiter?: string
): ImportPreview {
  const result: ImportPreview = {features: [], rejected: 0, issues: []};
  const reject = (message: string) => {
    result.rejected++;
    if (result.issues.length < 4) result.issues.push(message);
  };
  try {
    let table: PointTable | undefined;
    let features: MapFeature[] | undefined;
    if (Array.isArray(input)) {
      validateImportDimensions(input.length, 0);
      features = validateMapFeatures(input, reject);
    } else if (typeof input !== 'string') {
      table = input;
      result.delimiter = delimiter;
    } else {
      // Preserve leading tabs, which can represent an empty column.
      const text = input.replace(/^[\uFEFF\r\n]+/, '');
      if (!text.trim()) throw new Error('The file is empty.');
      if (text.trimStart().startsWith('{')) {
        features = parseGeoJsonFeatures(text, reject);
      } else {
        result.delimiter = delimiter ?? detectDelimiter(text);
        table = parsePointTable(text, result.delimiter);
      }
    }
    if (table) {
      validateImportDimensions(Math.max(0, table.data.length - 1), table.columns.length);
      result.table = table;
      result.features = pointTableFeatures(table, reject);
    } else if (features) {
      validateImportDimensions(features.length + result.rejected, 0);
      const columns = collectImportColumns(getFeatureProperties(features));
      validateImportDimensions(features.length, columns.length);
      result.features = features;
      if (columns.includes('')) result.hasUnnamedFields = true;
    }
    if (!result.features.length) result.error = 'No valid features found.';
  } catch (error) {
    result.error = error instanceof Error ? error.message : String(error);
  }
  return result;
}

export function prepareImport(
  fileName: string,
  name: string,
  preview: ImportPreview | undefined,
  skipInvalid: boolean,
  confirmed = false
): MapDataset | undefined {
  if (!preview?.features.length || preview.error || !name.trim()) return undefined;
  if (preview.confirmation && !confirmed) return undefined;
  if (preview.rejected > 0 && !skipInvalid) return undefined;
  const {table, rejected, grid} = preview;
  const dataset: MapDataset = {
    name: name.trim(),
    features: preview.features,
    source:
      'Local file · ' +
      fileName +
      (preview.details ? ' · ' + preview.details : '') +
      (table ? ' · ' + table.longitude + ' / ' + table.latitude : '') +
      (rejected ? ' · ' + rejected.toLocaleString() + ' skipped' : '')
  };
  return grid ? publishGridPrecision(dataset, grid, [], []) : dataset;
}
