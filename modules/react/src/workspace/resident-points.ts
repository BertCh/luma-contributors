// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import type {
  PrepareGeoArrowGeometryPortOptions,
  PreparedGeoArrowGeometryPort
} from '@luma-contributors/analysis/geospatial-analysis';
import {DataType, Precision, type Table} from 'apache-arrow';
import {createLeases, destroyResources, rollbackResources} from '../core/resources';

export type ResidentPointOptions = Pick<
  PrepareGeoArrowGeometryPortOptions,
  'geometryColumn' | 'localOrigin' | 'frame' | 'precision' | 'maximumAbsoluteError'
> & {
  /** Float or up to 32-bit integer observations, rounded to float32 at ingestion. */
  valueColumn: string;
  /** Optional boolean or integer selection. Null, false and zero exclude a sample. */
  maskColumn?: string;
};

export type ResidentPoints = Pick<
  PreparedGeoArrowGeometryPort,
  'frame' | 'precision' | 'producerStatus'
> & {
  /** Logical Arrow row count, including excluded samples. */
  sampleCount: number;
  masked: boolean;
  /** Packed float32 XY in the declared frame. */
  positions: Buffer;
  /** One float32 value per source row, in the same order as positions. */
  values: Buffer;
  /** Packed uint32 flags, omitted when every row is eligible. */
  mask?: Buffer;
  /** Pin all columns through the last submission that consumes the dataset. */
  retain(): () => void;
  /** Drop the owner's reference. The caller owns the device and the Arrow table. */
  destroy(): void;
};

/**
 * Upload a GeoArrow point table once for repeated IDW, kriging or A5 runs.
 * Coordinates are stored relative to localOrigin. For geographic interpolation use
 * unshifted longitude/latitude degrees. Precision policy and evidence concern XY.
 * Missing geometry, empty points and null or nonfinite measurements are masked.
 */
export async function createResidentPoints(
  device: Device,
  table: Table,
  options: ResidentPointOptions
): Promise<ResidentPoints> {
  const {valueColumn, maskColumn, ...geometryOptions} = options;
  const sampleCount = table.numRows;
  if (device.type !== 'webgpu' || device.isLost)
    throw new Error('Resident points require a live WebGPU device.');
  if (
    !sampleCount ||
    sampleCount * 8 >
      Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize)
  )
    throw new RangeError('Point count must be positive and fit one XY storage buffer.');
  function uniqueColumn(name: string) {
    if (table.schema.fields.filter(field => field.name === name).length > 1)
      throw new Error('Choose a unique column name for ' + name + '.');
    return table.getChild(name);
  }
  const column = uniqueColumn(valueColumn);
  if (
    !column ||
    !(DataType.isFloat(column.type) || (DataType.isInt(column.type) && column.type.bitWidth <= 32))
  )
    throw new Error('Choose a floating point or up to 32-bit integer value column.');
  const selection = maskColumn === undefined ? undefined : uniqueColumn(maskColumn);
  if (
    selection === null ||
    (selection && !DataType.isBool(selection.type) && !DataType.isInt(selection.type))
  )
    throw new Error('Choose a boolean or integer mask column.');

  const [{prepareGeoArrowGeometryPort}, {Buffer}] = await Promise.all([
    import('@luma-contributors/analysis/geospatial-analysis'),
    import('@luma.gl/core/api')
  ]);
  if (device.isLost) throw new Error('The WebGPU device was lost while preparing points.');
  const {geometry, validity, frame, precision, producerStatus} = prepareGeoArrowGeometryPort(
    table,
    {
      ...geometryOptions,
      encoding: 'geoarrow.point'
    }
  );
  const {positions} = geometry;
  // A dense single-chunk float32 column can go straight to the device without repacking.
  const packed =
    DataType.isFloat(column.type) && column.type.precision === Precision.SINGLE && !column.nullCount
      ? (column.toArray() as Float32Array)
      : undefined;
  const measurements = packed ?? new Float32Array(sampleCount);
  let masked = false;
  for (let row = 0; row < sampleCount; row++) {
    const sample = packed ? packed[row] : column.get(row);
    if (!packed) {
      measurements[row] = sample ?? NaN;
      if (Number.isFinite(sample) && !Number.isFinite(measurements[row]))
        throw new RangeError('Point measurement exceeds float32 range at row ' + (row + 1) + '.');
    }
    if (
      !validity[row] ||
      !Number.isFinite(positions[row * 2]) ||
      !Number.isFinite(positions[row * 2 + 1]) ||
      !Number.isFinite(measurements[row]) ||
      (selection && !selection.get(row))
    ) {
      validity[row] = 0;
      masked = true;
    }
  }

  const owned: Buffer[] = [];
  const usage = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;
  function upload(id: string, data: Float32Array | Uint32Array) {
    const buffer = device.createBuffer({id, usage, data});
    owned.push(buffer);
    return buffer;
  }
  const leases = createLeases('Resident points', () => destroyResources('Resident points', owned));
  let destroyed = false;
  try {
    return {
      sampleCount,
      masked,
      frame,
      precision,
      producerStatus,
      positions: upload('point-positions', positions),
      values: upload('point-values', measurements),
      mask: masked ? upload('point-mask', validity) : undefined,
      retain: leases.retain,
      destroy() {
        if (destroyed) return;
        destroyed = true;
        leases.release();
      }
    };
  } catch (error) {
    rollbackResources('Resident points', owned, error);
  }
}
