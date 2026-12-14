// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {MapFeature} from '../../../map/features';

type BufferLimits = Pick<Device['limits'], 'maxBufferSize' | 'maxStorageBufferBindingSize'>;
const GEOMETRY_BYTE_BUDGET = 64 * 1024 ** 2;
const MAXIMUM_FEATURE_ROWS = 100_000;

export function getGeometryCapacityIssue(
  operation: string,
  largestBuffer: number,
  workingBytes: number,
  limits?: BufferLimits
) {
  if (limits && largestBuffer > Math.min(limits.maxBufferSize, limits.maxStorageBufferBindingSize))
    return operation + ' exceeds the WebGPU device storage binding limit. Choose CPU.';
  if (workingBytes > GEOMETRY_BYTE_BUDGET)
    return (
      operation + ' exceeds the 64 MiB WebGPU byte budget. Filter the selection or choose CPU.'
    );
  return undefined;
}

export function checkGeometryCapacity(
  operation: string,
  limits: BufferLimits,
  largestBuffer: number,
  workingBytes: number
) {
  const issue = getGeometryCapacityIssue(operation, largestBuffer, workingBytes, limits);
  if (issue) throw new RangeError(issue);
}

export function getFeatureRowIssue(rowCount: number) {
  if (rowCount > MAXIMUM_FEATURE_ROWS)
    return `The WebGPU feature row limit is ${MAXIMUM_FEATURE_ROWS.toLocaleString('en-US')}. Filter the selection or choose CPU.`;
  return undefined;
}

export function getGeometryPaths(geometry: MapFeature['geometry']): number[][][] {
  switch (geometry.type) {
    case 'Point':
      return [[geometry.coordinates]];
    case 'LineString':
    case 'MultiPoint':
      return [geometry.coordinates];
    case 'MultiLineString':
    case 'Polygon':
      return geometry.coordinates;
    case 'MultiPolygon':
      return geometry.coordinates.flat();
  }
}

export function samePlanarPosition(first: readonly number[], second: readonly number[]) {
  return first[0] === second[0] && first[1] === second[1];
}
