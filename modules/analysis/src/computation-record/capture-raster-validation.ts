// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotCaptureGeometry} from './capture-snapshot';
import type {GPUComputationCaptureGeometry} from './computation-record-types';

type RasterGeometry = Extract<GPUComputationCaptureGeometry, {kind: 'raster'}>;

/** Checks raster placement fields on both in-memory and saved capture paths. */
export function getCaptureRasterGeometryIssues(
  geometry: unknown
): {field: string; message: string}[] {
  if (
    geometry === null ||
    typeof geometry !== 'object' ||
    !('kind' in geometry) ||
    geometry.kind !== 'raster'
  )
    return [];
  const raster = geometry as Record<string, unknown>;
  const {
    shape,
    origin,
    cellSize,
    rowDirection,
    affine,
    pixelInterpretation,
    coordinateModel,
    unit
  } = raster;
  const issues: {field: string; message: string}[] = [];
  if (
    !Array.isArray(shape) ||
    shape.length !== 2 ||
    !Object.hasOwn(shape, 0) ||
    !Object.hasOwn(shape, 1) ||
    !Number.isSafeInteger(shape[0]) ||
    shape[0] < 0 ||
    !Number.isSafeInteger(shape[1]) ||
    shape[1] < 0
  )
    issues.push({field: 'shape', message: 'Expected two non-negative safe integers'});
  if (
    origin !== undefined &&
    (!Array.isArray(origin) ||
      origin.length !== 2 ||
      !Object.hasOwn(origin, 0) ||
      !Object.hasOwn(origin, 1) ||
      !Number.isFinite(origin[0]) ||
      !Number.isFinite(origin[1]))
  )
    issues.push({field: 'origin', message: 'Expected two finite numbers'});
  if (
    cellSize !== undefined &&
    (typeof cellSize !== 'number' || !Number.isFinite(cellSize) || cellSize <= 0)
  )
    issues.push({field: 'cellSize', message: 'Expected a finite positive number'});
  if (rowDirection !== undefined && rowDirection !== 'south' && rowDirection !== 'north')
    issues.push({field: 'rowDirection', message: 'Expected south or north'});
  if (
    affine !== undefined &&
    (!Array.isArray(affine) ||
      affine.length !== 6 ||
      Array.from({length: 6}, (_, index) => affine[index]).some(
        value => typeof value !== 'number' || !Number.isFinite(value)
      ))
  )
    issues.push({
      field: 'affine',
      message: 'Expected six finite affine coefficients [a,b,c,d,e,f]'
    });
  if (
    pixelInterpretation !== undefined &&
    pixelInterpretation !== 'area' &&
    pixelInterpretation !== 'point'
  )
    issues.push({field: 'pixelInterpretation', message: 'Expected area or point'});
  if (
    coordinateModel !== undefined &&
    coordinateModel !== 'geographic' &&
    coordinateModel !== 'projected' &&
    coordinateModel !== 'unknown'
  )
    issues.push({field: 'coordinateModel', message: 'Expected geographic, projected or unknown'});
  if (unit !== undefined && typeof unit !== 'string')
    issues.push({field: 'unit', message: 'Expected a string'});
  for (const field of ['frameId', 'crs', 'validityCapture']) {
    const value = raster[field];
    if (value !== undefined && (typeof value !== 'string' || !value))
      issues.push({field, message: 'Expected a nonempty identity string'});
  }
  const valueUnit = raster['valueUnit'];
  if (valueUnit !== undefined && (typeof valueUnit !== 'string' || !valueUnit))
    issues.push({field: 'valueUnit', message: 'Expected a nonempty unit string'});
  return issues;
}

export function validateCaptureRasterGeometry(geometry: unknown): void {
  const issue = getCaptureRasterGeometryIssues(geometry)[0];
  if (issue) throw new Error(`computation-captures geometry.${issue.field}: ${issue.message}`);
}

/** Effective sample placement, preserving the historical top-edge default for southward rows. */
export function getGPUComputationRasterSamplePosition(
  geometry: RasterGeometry,
  column: number,
  row: number
): readonly [number, number] {
  const raster = snapshotCaptureGeometry(geometry, true);
  if (!raster) throw new Error('computation-captures geometry.kind: Expected raster');
  validateCaptureRasterGeometry(raster);
  const cellSize = raster.cellSize ?? 1;
  const north = raster.rowDirection === 'north';
  const origin = raster.origin ?? [0, north ? 0 : raster.shape[1] * cellSize];
  const [a, b, c, d, e, f] = raster.affine ?? [
    cellSize,
    0,
    origin[0],
    0,
    north ? cellSize : -cellSize,
    origin[1]
  ];
  const shift = raster.pixelInterpretation === 'point' ? 0 : 0.5;
  return [
    a * (column + shift) + b * (row + shift) + c,
    d * (column + shift) + e * (row + shift) + f
  ];
}
