// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {
  getArrowTemporalVectorInfo,
  makeGPUAnalyticsTableFromArrowTable
} from '@luma.gl/graph/arrow';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {GPUTable} from '@luma.gl/graph/gpu-tables';
import {
  validateRequirement,
  type PreparedArrowAnalyticsTable,
  type PrepareArrowTableForGPUAnalyticsOptions
} from '@luma-contributors/analysis/analysis-core';
import {DataType, IntervalUnit, Precision, type Table} from 'apache-arrow';
import type {GPUResidentColumns} from '../exploration/gpu-resident-explorer';
import type {KeplerDatasetRequest, KeplerMemoryReservation} from '../runtime/dataset-registry';
import type {KeplerArrowDataset} from './compute-session';

/** Caller verifies scalar result values against its bounded GPU readback before adoption. */
export type KeplerAdoptedArrowDatasetOptions = {
  id: string;
  table: Table;
  prepared: PreparedArrowAnalyticsTable;
  columns: GPUResidentColumns;
  validity: Readonly<Record<string, GPUVector<'uint32'> | undefined>>;
  normalization?: PrepareArrowTableForGPUAnalyticsOptions;
  metadata?: Readonly<Record<string, unknown>>;
  request: KeplerDatasetRequest;
  cpuReservation: KeplerMemoryReservation;
  /** Covers the borrowed scalar buffers and uploads of any prepared time span words and validity. */
  gpuReservation: KeplerMemoryReservation;
  /** Owns dedicated output buffers, not borrowed source chunks. Called only after successful adoption. */
  destroy(): void;
};

/** Structural validation cannot prove GPU values: the producer must retain matching readback Arrow. */
export function makeAdoptedArrowAnalytics(
  device: Device,
  options: KeplerAdoptedArrowDatasetOptions
): KeplerArrowDataset['analytics'] {
  if (device.isLost) throw new Error('Cannot adopt outputs from a lost device');
  const {table: source, prepared, columns, validity} = options;
  const fields = prepared.table.schema.fields;
  const names = fields.map(field => field.name);
  const spans = prepared.timeSpanColumns ?? {};
  const scalarSourceFields = source.schema.fields.filter(
    field => !Object.hasOwn(spans, field.name)
  );
  if (
    !options.id ||
    (!names.length && !Object.keys(spans).length) ||
    new Set(names).size !== names.length ||
    prepared.sourceRowCount !== source.numRows ||
    (names.length > 0 && prepared.table.numRows !== source.numRows) ||
    scalarSourceFields.length !== fields.length ||
    source.schema.fields.length !== fields.length + Object.keys(spans).length ||
    Object.keys(columns).length !== names.length ||
    Object.keys(validity).some(name => !names.includes(name)) ||
    Object.keys(prepared.timeColumns).length ||
    prepared.sourceBatches.length !== source.batches.length ||
    prepared.table.batches.length !== source.batches.length
  )
    throw new Error('Adopted Arrow schema and source rows must match');
  let sourceOffset = 0;
  for (const [index, batch] of source.batches.entries()) {
    const identity = prepared.sourceBatches[index];
    if (
      identity.sourceBatchIndex !== index ||
      identity.sourceRowIndexOffset !== sourceOffset ||
      identity.sourceRowCount !== batch.numRows ||
      (names.length > 0 && prepared.table.batches[index].numRows !== batch.numRows)
    )
      throw new Error('Adoption must preserve result batch boundaries');
    sourceOffset += batch.numRows;
  }
  for (const [name, column] of Object.entries(spans)) {
    const type = source.schema.fields.find(field => field.name === name)?.type;
    const matchesSource =
      type &&
      (DataType.isDuration(type)
        ? column.kind === 'duration' && getArrowTemporalVectorInfo({type})?.unit === column.unit
        : DataType.isInterval(type) &&
          ((type.unit === IntervalUnit.YEAR_MONTH && column.kind === 'year-month') ||
            (type.unit === IntervalUnit.DAY_TIME && column.kind === 'day-time')));
    validateRequirement(
      'KeplerComputeSession',
      matchesSource === true,
      `prepared.timeSpanColumns[${JSON.stringify(name)}] must match the retained Arrow duration or interval layout and unit`
    );
  }
  // A zero-field prepared table loses its Arrow row counts. Keep the original batch topology.
  if (!names.length) return makeGPUAnalyticsTableFromArrowTable(device, source, {columns: []});
  const buffers = new Set<Buffer>();
  const validateVector = (vector: GPUVector | undefined, format: string): void => {
    if (
      !vector ||
      vector.format !== format ||
      vector.length !== source.numRows ||
      vector.data.length !== source.batches.length
    )
      throw new Error('Adopted GPU columns must match the retained Arrow format and batches');
    for (const [index, chunk] of vector.data.entries()) {
      if (
        chunk.length !== source.batches[index].numRows ||
        !(chunk.buffer instanceof Buffer) ||
        chunk.buffer.device !== device ||
        chunk.buffer.destroyed ||
        chunk.byteStride !== 4 ||
        !(chunk.buffer.usage & Buffer.STORAGE) ||
        !(chunk.buffer.usage & Buffer.COPY_SRC)
      )
        throw new Error('Adopted GPU chunks require readable scalar storage on this device');
      if (buffers.has(chunk.buffer))
        throw new Error('Adopted output columns require disjoint buffers');
      buffers.add(chunk.buffer);
    }
  };
  const nullCounts: KeplerArrowDataset['analytics']['nullCounts'] = {};
  for (const [index, field] of fields.entries()) {
    if (scalarSourceFields[index].name !== field.name)
      throw new Error('Adopted field order must match retained source');
    const type = field.type;
    const dictionary = prepared.dictionaries[field.name];
    const format = DataType.isDictionary(type)
      ? 'uint32'
      : DataType.isFloat(type) && type.precision === Precision.SINGLE
        ? 'float32'
        : DataType.isInt(type) && type.bitWidth === 32
          ? type.isSigned
            ? 'sint32'
            : 'uint32'
          : undefined;
    if (!format) throw new Error('Adoption supports prepared portable scalar fields only');
    validateVector(columns[field.name], format);
    const counts = prepared.table.batches.map(batch => batch.getChildAt(index)!.nullCount);
    if ((field.nullable || counts.some(count => count > 0)) && !validity[field.name])
      throw new Error('Nullable adopted columns require explicit GPU validity');
    if (validity[field.name]) validateVector(validity[field.name], 'uint32');
    nullCounts[field.name] = counts;
    if (DataType.isDictionary(type)) {
      if (
        !dictionary ||
        !DataType.isUtf8(type.dictionary) ||
        !DataType.isInt(type.indices) ||
        type.indices.bitWidth !== 32 ||
        type.indices.isSigned
      )
        throw new Error('Adopted dictionary codes must be Uint32 UTF-8 indices');
      for (const batch of prepared.table.batches) {
        const data = batch.getChildAt(index)!.data[0];
        const labels = data.dictionary;
        if (
          !labels ||
          labels.length !== dictionary.values.length ||
          dictionary.values.some((label, labelIndex) => labels.get(labelIndex) !== label)
        )
          throw new Error('Retained dictionary labels must match adopted GPU code metadata');
        const codes = data.values;
        for (let row = 0; row < batch.numRows; row++) {
          const value = batch.getChildAt(index)!.get(row);
          if (value !== null && value !== dictionary.values[codes[data.offset + row]])
            throw new Error('Retained dictionary codes do not match their labels');
        }
      }
    } else if (dictionary)
      throw new Error('Dictionary metadata requires an Arrow dictionary field');
  }
  const borrow = <Format extends 'float32' | 'sint32' | 'uint32'>(
    name: string,
    vector: GPUVector<Format>
  ): GPUVector<Format> =>
    new GPUVector({
      name,
      type: 'data',
      format: vector.format,
      ownsData: true,
      data: vector.data.map(
        chunk =>
          new GPUData({
            format: vector.format,
            buffer: chunk.buffer,
            length: chunk.length,
            byteOffset: chunk.byteOffset,
            ownsBuffer: false
          })
      )
    });
  const borrowed: GPUResidentColumns = Object.fromEntries(
    Object.entries(columns).map(([name, vector]) => [name, borrow(name, vector)])
  );
  const borrowedValidity = Object.fromEntries(
    Object.entries(validity).map(([name, vector]) => [
      name,
      vector ? borrow(name, vector) : undefined
    ])
  );
  const table = new GPUTable<Record<string, 'float32' | 'sint32' | 'uint32'>>({vectors: borrowed});
  for (const schema of [table.schema, ...table.batches.map(batch => batch.schema)]) {
    for (const field of schema.fields) {
      const arrowField = fields.find(candidate => candidate.name === field.name)!;
      field.nullable = arrowField.nullable;
      field.metadata = new Map(arrowField.metadata);
    }
  }
  return {
    table,
    validity: borrowedValidity,
    dictionaries: {...prepared.dictionaries},
    nullCounts
  };
}
