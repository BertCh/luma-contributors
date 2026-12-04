// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GeoParquetGeometryMetadata} from './geoparquet-metadata';

// The values below are the public Parquet Thrift wire-schema enums returned by ParquetSource.
const REQUIRED = 0;
const OPTIONAL = 1;
const REPEATED = 2;
const INT32 = 1;
const FLOAT = 4;
const SIGNED_INT32_CONVERTED_TYPE = 17;

export type GeoParquetFooterElement = Readonly<{
  name: string;
  type?: number;
  repetition_type?: number;
  num_children?: number;
  converted_type?: number;
  logicalType?: Readonly<{INTEGER?: {bitWidth: number; isSigned: boolean}; DECIMAL?: unknown}>;
}>;

/** @internal Checks the original Parquet declarations before any column data is read. */
export function validateGeoParquetFileSchema(
  contributorId: string,
  schema: readonly GeoParquetFooterElement[] | undefined,
  metadata: GeoParquetGeometryMetadata,
  scalarColumns: readonly string[]
): void {
  validateRequirement(
    contributorId,
    schema !== undefined && schema.length > 0,
    'file footer schema must expose the Parquet declarations'
  );
  const elements = schema;
  const topLevel = new Map<string, {start: number; end: number}>();
  const columnCount = elements[0].num_children ?? 0;
  validateCapacity(
    contributorId,
    'file footer schema root num_children',
    columnCount,
    0,
    elements.length - 1
  );
  let start = 1;
  for (let column = 0; column < columnCount; column++) {
    let end = start;
    for (let remaining = 1; remaining > 0; end++) {
      const element = elements[end];
      validateRequirement(
        contributorId,
        element !== undefined,
        'file footer schema must contain complete top-level fields'
      );
      const childCount = element.num_children ?? 0;
      validateCapacity(
        contributorId,
        'file footer schema num_children',
        childCount,
        0,
        elements.length - end - 1
      );
      remaining += childCount - 1;
    }
    const {name} = elements[start];
    validateRequirement(
      contributorId,
      !topLevel.has(name),
      'file footer schema must have distinct top-level fields'
    );
    topLevel.set(name, {start, end});
    start = end;
  }
  validateRequirement(
    contributorId,
    start === elements.length,
    'file footer schema must contain complete top-level fields'
  );

  const geometry = topLevel.get(metadata.columnName);
  validateRequirement(
    contributorId,
    geometry !== undefined,
    'geometryColumn must name a field in the Parquet footer schema'
  );
  if (metadata.encoding !== 'WKB') {
    const rootRepetition = elements[geometry.start].repetition_type;
    validateRequirement(
      contributorId,
      (rootRepetition === REQUIRED || rootRepetition === OPTIONAL) &&
        elements
          .slice(geometry.start + 1, geometry.end)
          .every(
            element => element.repetition_type === REQUIRED || element.repetition_type === REPEATED
          ),
      'geometryColumn native schema must have a required or optional root and no optional children'
    );
  }
  for (const name of scalarColumns) {
    const field = topLevel.get(name);
    validateRequirement(
      contributorId,
      field !== undefined,
      `scalarColumns.${name} must name a top-level field in the Parquet footer schema`
    );
    const element = elements[field.start];
    const integer = element.logicalType?.INTEGER;
    const logicalTypeCount = Object.values(element.logicalType ?? {}).filter(
      value => value != null
    ).length;
    const plainLogicalType = element.logicalType === undefined;
    const signedInteger =
      element.type === INT32 &&
      (element.converted_type === undefined ||
        element.converted_type === SIGNED_INT32_CONVERTED_TYPE) &&
      (plainLogicalType ||
        (logicalTypeCount === 1 && integer?.bitWidth === 32 && integer.isSigned));
    const plainFloat =
      element.type === FLOAT && element.converted_type === undefined && plainLogicalType;
    validateRequirement(
      contributorId,
      field.end === field.start + 1 &&
        (element.repetition_type === REQUIRED || element.repetition_type === OPTIONAL) &&
        (signedInteger || plainFloat),
      `scalarColumns.${name} must be signed INT32 or unannotated FLOAT in the Parquet footer schema`
    );
  }
}
