// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotEnumerableFields} from './snapshot-enumerable-fields';
import type {
  GPUComputationCapture,
  GPUComputationCaptureGeometry
} from './computation-record-types';

const CAPTURE_FIELDS = [
  'id',
  'name',
  'resource',
  'graph',
  'afterNode',
  'iteration',
  'keySpace',
  'elementType',
  'components',
  'values',
  'provenance',
  'meaning',
  'role',
  'highlight',
  'geometry'
] as const satisfies readonly (keyof GPUComputationCapture)[];

type RasterGeometry = Extract<GPUComputationCaptureGeometry, {kind: 'raster'}>;

/** Keeps the caller's field order and the original values view. */
export function snapshotCapture(
  capture: GPUComputationCapture,
  geometry = snapshotCaptureGeometry(capture.geometry)
): GPUComputationCapture {
  return snapshotEnumerableFields(capture, CAPTURE_FIELDS, {captured: {geometry}});
}

/** Captures placement tuples as well as geometry metadata for validation and serialization. */
export function snapshotCaptureGeometry(
  geometry: GPUComputationCaptureGeometry | undefined,
  rasterOnly: true
): RasterGeometry | undefined;
export function snapshotCaptureGeometry(
  geometry: GPUComputationCaptureGeometry | undefined
): GPUComputationCaptureGeometry | undefined;
export function snapshotCaptureGeometry(
  geometry: GPUComputationCaptureGeometry | undefined,
  rasterOnly = false
): GPUComputationCaptureGeometry | undefined {
  if (!geometry || typeof geometry !== 'object') return rasterOnly ? undefined : geometry;
  const kind = geometry.kind;
  if (kind === 'raster') {
    const raster = snapshotEnumerableFields(
      geometry,
      [
        'kind',
        'affine',
        'pixelInterpretation',
        'frameId',
        'crs',
        'shape',
        'validityCapture',
        'valueUnit',
        'coordinateModel',
        'cellSize',
        'unit',
        'origin',
        'rowDirection'
      ],
      {captured: {kind}}
    );
    if (raster.shape !== undefined) raster.shape = snapshotTuple(raster.shape, 2, true);
    if (raster.origin !== undefined) raster.origin = snapshotTuple(raster.origin, 2, true);
    if (raster.affine !== undefined) raster.affine = snapshotTuple(raster.affine, 6, false);
    return rasterOnly && raster.kind !== 'raster' ? undefined : raster;
  }
  if (rasterOnly) return undefined;
  if (kind === 'graph')
    return snapshotEnumerableFields(
      geometry,
      [
        'kind',
        'offsetsCapture',
        'targetsCapture',
        'layoutCapture',
        'valuesCapture',
        'coordinateModel'
      ],
      {captured: {kind}}
    );
  return snapshotEnumerableFields(
    geometry,
    [
      'kind',
      'coordinateModel',
      'offsetsCapture',
      'featureKeySpace',
      'valuesCapture',
      'countCapture',
      'unit'
    ],
    {captured: {kind}}
  );
}

function snapshotTuple<Tuple extends readonly number[]>(
  value: Tuple,
  length: Tuple['length'],
  requireOwnElements: boolean
): Tuple {
  if (!Array.isArray(value)) return value;
  // Preserve length failures without copying potentially large malformed arrays.
  if (value.length !== length) return [] as unknown as Tuple;
  return Array.from({length}, (_, index) =>
    !requireOwnElements || Object.hasOwn(value, index) ? value[index] : undefined
  ) as unknown as Tuple;
}
