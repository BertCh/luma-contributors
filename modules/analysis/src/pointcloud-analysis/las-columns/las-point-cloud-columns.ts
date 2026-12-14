// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getArrowFixedSizeListValues} from '@luma.gl/graph/arrow';
import {getArrowVectorBufferSource} from '@luma.gl/graph/arrow/adapters';
import type {LASMesh} from '@loaders.gl/pointclouds/las';
import {
  DataType,
  Precision,
  type FixedSizeList,
  type Float64,
  type Int32,
  type Vector
} from 'apache-arrow';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Loader and analysis can resolve different Apache Arrow package versions. */
export type LASArrowColumns = {
  readonly numRows: number;
  getChild(name: string): unknown;
};

type LASPositions = Float64Array | Int32Array;

type LASColumns = {
  positions: LASPositions;
  classifications?: Uint8Array;
  intensity?: Uint16Array;
  returnNumber?: Uint8Array;
  numberOfReturns?: Uint8Array;
  gpsTime?: Float64Array;
};

/** Read the native Arrow columns or the packed mesh attributes from LASColumnLoader. */
export function getLASPointCloudColumns(
  id: string,
  result: {data: LASArrowColumns} | LASMesh
): LASColumns {
  if ('data' in result) {
    const {data} = result;
    return {
      positions: getArrowPositions(id, data),
      classifications: getArrowScalar(id, data, 'classification', Uint8Array),
      intensity: getArrowScalar(id, data, 'intensity', Uint16Array),
      returnNumber: getArrowScalar(id, data, 'returnNumber', Uint8Array),
      numberOfReturns: getArrowScalar(id, data, 'numberOfReturns', Uint8Array),
      gpsTime: getArrowScalar(id, data, 'GPS_TIME', Float64Array)
    };
  }

  const {attributes} = result;
  const positionAttribute = attributes['POSITION'];
  const positions = positionAttribute?.value;
  validatePositionStorage(id, positions);
  validateRequirement(
    id,
    isPackedMeshAttribute(positionAttribute, 3, positions.BYTES_PER_ELEMENT) &&
      positions.length % 3 === 0,
    'POSITION must contain complete packed XYZ triples'
  );
  const pointCount = positions.length / 3;
  return {
    positions,
    classifications: getMeshScalar(id, attributes, pointCount, 'classification', Uint8Array),
    intensity: getMeshScalar(id, attributes, pointCount, 'intensity', Uint16Array),
    returnNumber: getMeshScalar(id, attributes, pointCount, 'returnNumber', Uint8Array),
    numberOfReturns: getMeshScalar(id, attributes, pointCount, 'numberOfReturns', Uint8Array),
    gpsTime: getMeshScalar(id, attributes, pointCount, 'GPS_TIME', Float64Array)
  };
}

function getArrowPositions(id: string, data: LASArrowColumns): LASPositions {
  const column = getArrowColumn(id, data, 'POSITION');
  validateRequirement(id, column !== null, 'POSITION must be present');
  const listType = column.type;
  const childType =
    DataType.isFixedSizeList(listType) && listType.listSize === 3 ? listType.valueType : undefined;
  const raw = DataType.isInt(childType) && childType.isSigned && childType.bitWidth === 32;
  const scaled = DataType.isFloat(childType) && childType.precision === Precision.DOUBLE;
  validateRequirement(
    id,
    raw || scaled,
    'POSITION must contain packed Int32 raw or Float64 scaled XYZ triples; load with las.fp64: true'
  );
  // A schema-only LAS table has the fixed-size list type but no child buffers.
  if (!data.numRows) return raw ? new Int32Array(0) : new Float64Array(0);
  validateRequirement(
    id,
    column.data.every(chunk => chunk.nullCount === 0 && chunk.children[0]?.nullCount === 0),
    'POSITION must contain no null rows or coordinates'
  );
  const positions = getArrowFixedSizeListValues(column as Vector<FixedSizeList<Int32 | Float64>>);
  validateRequirement(
    id,
    (raw ? positions instanceof Int32Array : positions instanceof Float64Array) &&
      positions.length === data.numRows * 3,
    'POSITION storage must match its declared type and contain exactly three coordinates per row'
  );
  return positions;
}

type LASScalar = Uint8Array | Uint16Array | Float64Array;
type LASScalarArray<Values extends LASScalar> = {
  new (length: number): Values;
  readonly BYTES_PER_ELEMENT: number;
  readonly name: string;
};

function getArrowScalar<Values extends LASScalar>(
  id: string,
  data: LASArrowColumns,
  name: string,
  ArrayType: LASScalarArray<Values>
): Values | undefined {
  const column = getArrowColumn(id, data, name);
  if (!column) return undefined;
  const {type} = column;
  const byteLength = ArrayType.BYTES_PER_ELEMENT;
  const logicalTypeMatches =
    byteLength === Float64Array.BYTES_PER_ELEMENT
      ? DataType.isFloat(type) && type.precision === Precision.DOUBLE
      : DataType.isInt(type) && !type.isSigned && type.bitWidth === byteLength * 8;
  validateRequirement(
    id,
    logicalTypeMatches && column.nullCount === 0,
    `${name} must contain non-null ${ArrayType.name} scalars`
  );
  const values = data.numRows === 0 ? new ArrayType(0) : getArrowVectorBufferSource(column);
  validateRequirement(
    id,
    values instanceof ArrayType && values.length === data.numRows,
    `${name} must contain exactly one ${ArrayType.name} scalar per point`
  );
  return values;
}

function getMeshScalar<Values extends LASScalar>(
  id: string,
  attributes: LASMesh['attributes'],
  pointCount: number,
  name: string,
  ArrayType: LASScalarArray<Values>
): Values | undefined {
  const attribute = attributes[name];
  if (!attribute) return undefined;
  validateRequirement(
    id,
    attribute.value instanceof ArrayType &&
      attribute.value.length === pointCount &&
      isPackedMeshAttribute(attribute, 1, ArrayType.BYTES_PER_ELEMENT),
    `${name} must contain exactly one packed ${ArrayType.name} scalar per point`
  );
  return attribute.value;
}

function isPackedMeshAttribute(
  attribute: LASMesh['attributes'][string],
  size: number,
  componentByteLength: number
): boolean {
  return (
    attribute.size === size &&
    (attribute.byteOffset ?? 0) === 0 &&
    (attribute.byteStride ?? size * componentByteLength) === size * componentByteLength &&
    attribute.componentType === undefined &&
    !attribute.transform &&
    !attribute.normalized
  );
}

function getArrowColumn(id: string, data: LASArrowColumns, name: string): Vector | null {
  const column = data.getChild(name);
  if (column == null) return null;
  validateRequirement(
    id,
    typeof column === 'object' &&
      'type' in column &&
      typeof column.type === 'object' &&
      column.type !== null &&
      'typeId' in column.type &&
      'data' in column &&
      Array.isArray(column.data) &&
      'nullCount' in column &&
      typeof column.nullCount === 'number',
    `${name} must be a native Arrow vector`
  );
  // The luma.gl buffer extractors read the shared Arrow vector/data layout without class checks.
  return column as Vector;
}

function validatePositionStorage(id: string, values: unknown): asserts values is LASPositions {
  validateRequirement(
    id,
    values instanceof Int32Array || values instanceof Float64Array,
    'POSITION must contain packed Int32 raw or Float64 scaled XYZ triples; load with las.fp64: true'
  );
}
