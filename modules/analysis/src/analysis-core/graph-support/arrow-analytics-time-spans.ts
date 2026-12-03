// vis.gl analysis
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getArrowTemporalVectorInfo} from '@luma.gl/graph/arrow';
import {DataType, IntervalUnit, type Field, type Vector} from 'apache-arrow';
import {
  getTypedArrayName,
  validateMaximumCount,
  validateRequirement
} from '../kernels/gpu-contributor-utils';
import type {ArrowAnalyticsTimeUnit} from './arrow-analytics-normalization';

type ArrowAnalyticsTimeSpanLayout =
  | {kind: 'duration'; unit: ArrowAnalyticsTimeUnit; units?: never; format: 'uint32x2'}
  | {kind: 'year-month'; unit: 'month'; units?: never; format: 'sint32'}
  | {kind: 'day-time'; unit?: never; units: readonly ['day', 'millisecond']; format: 'sint32x2'};

/** Exact, batch-aligned Arrow durations and calendar intervals, with no epoch. */
export type PreparedArrowAnalyticsTimeSpanColumn = Readonly<
  ArrowAnalyticsTimeSpanLayout & {
    name: string;
    sourceType: string;
    nullable: boolean;
    metadata: ReadonlyMap<string, string>;
    /**
     * Duration is a signed Int64 split into low/high unsigned words. Year-month stores signed
     * total months. Day-time stores signed days then signed milliseconds. Interpret the interval
     * words as signed Int32. Null rows have zero words and validity zero.
     */
    chunks: readonly Uint32Array[];
    validity: readonly Uint32Array[];
  }
>;

const DAY_TIME_UNITS = Object.freeze(['day', 'millisecond'] as const);
// Arrow JS 17 uses signed 32-bit shifts for bitmap positions and for the exclusive end of a null count.
const MAXIMUM_ARROW_TIME_SPAN_BITMAP_END = 0x7fffffff;

export function isArrowAnalyticsTimeUnit(unit: unknown): unit is ArrowAnalyticsTimeUnit {
  return (
    unit === 'second' || unit === 'millisecond' || unit === 'microsecond' || unit === 'nanosecond'
  );
}

export function getArrowAnalyticsTimeSpanLayout(
  operation: string,
  field: Field,
  declaredUnit: ArrowAnalyticsTimeUnit | undefined,
  extendedTemporalTypes: boolean | undefined
): ArrowAnalyticsTimeSpanLayout | undefined {
  const {name, type} = field;
  if (!DataType.isDuration(type) && !DataType.isInterval(type)) return undefined;
  validateRequirement(
    operation,
    declaredUnit === undefined,
    `timeColumns["${name}"] is for absolute time; durations and intervals use their Arrow units`
  );
  validateRequirement(
    operation,
    extendedTemporalTypes === true,
    `Unsupported analytics type ${type} for "${name}"; extendedTemporalTypes must be true to prepare durations and intervals`
  );
  if (DataType.isDuration(type)) {
    const unit = getArrowTemporalVectorInfo({type})?.unit;
    validateRequirement(
      operation,
      isArrowAnalyticsTimeUnit(unit),
      `column "${name}" duration unit received ${type.unit}; expected second, millisecond, microsecond or nanosecond`
    );
    return {kind: 'duration', unit, format: 'uint32x2'};
  }
  if (type.unit === IntervalUnit.YEAR_MONTH) {
    return {kind: 'year-month', unit: 'month', format: 'sint32'};
  }
  // Arrow JS 17 does not decode MONTH_DAY_NANO and uses the wrong stride when slicing it.
  validateRequirement(
    operation,
    type.unit === IntervalUnit.DAY_TIME,
    `column "${name}" interval unit received ${IntervalUnit[type.unit] ?? type.unit}; expected YEAR_MONTH or DAY_TIME`
  );
  return {kind: 'day-time', units: DAY_TIME_UNITS, format: 'sint32x2'};
}

export function prepareArrowAnalyticsTimeSpanColumn(
  operation: string,
  field: Field,
  vectors: readonly Vector[],
  layout: ArrowAnalyticsTimeSpanLayout
): PreparedArrowAnalyticsTimeSpanColumn {
  const wordsPerRow = layout.kind === 'year-month' ? 1 : 2;
  const valuesPerRow = layout.kind === 'day-time' ? 2 : 1;
  const validity: Uint32Array[] = [];
  const chunks = vectors.map((vector, batchIndex) => {
    const data = vector.data[0];
    if (vector.length > 0 && data.nullBitmap?.length) {
      validateMaximumCount(
        operation,
        `column "${field.name}" batch ${batchIndex} validity bitmap exclusive end (offset + row count)`,
        data.offset + vector.length,
        MAXIMUM_ARROW_TIME_SPAN_BITMAP_END
      );
    }
    const values: Int32Array | BigInt64Array | undefined = data.values;
    const arrayName = layout.kind === 'duration' ? 'BigInt64Array' : 'Int32Array';
    validateRequirement(
      operation,
      values === undefined || getTypedArrayName(values) === arrayName,
      `column "${field.name}" batch ${batchIndex} values must use ${arrayName}`
    );
    const availableValues = values?.length ?? 0;
    const words = new Uint32Array(vector.length * wordsPerRow);
    const validityChunk = new Uint32Array(vector.length);
    for (let rowIndex = 0; rowIndex < vector.length; rowIndex++) {
      if (!vector.isValid(rowIndex)) continue;
      // Arrow slices shift the physical values and keep the bitmap at its original bit offset.
      const sourceIndex = rowIndex * valuesPerRow;
      const hasValues = values !== undefined && sourceIndex + valuesPerRow <= availableValues;
      if (!hasValues) {
        validateRequirement(
          operation,
          hasValues,
          `column "${field.name}" batch ${batchIndex} values require ${sourceIndex + valuesPerRow} components for valid row ${rowIndex}; received ${availableValues}`
        );
      }
      const outputIndex = rowIndex * wordsPerRow;
      if (layout.kind === 'duration') {
        const unsigned = BigInt.asUintN(64, (values as BigInt64Array)[sourceIndex]);
        words[outputIndex] = Number(unsigned & 0xffffffffn);
        words[outputIndex + 1] = Number(unsigned >> 32n);
      } else {
        const intervalValues = values as Int32Array;
        words[outputIndex] = intervalValues[sourceIndex];
        if (valuesPerRow === 2) words[outputIndex + 1] = intervalValues[sourceIndex + 1];
      }
      validityChunk[rowIndex] = 1;
    }
    validity.push(validityChunk);
    return words;
  });
  return Object.freeze({
    ...layout,
    name: field.name,
    sourceType: String(field.type),
    nullable: field.nullable,
    metadata: new Map(field.metadata),
    chunks: Object.freeze(chunks),
    validity: Object.freeze(validity)
  });
}
