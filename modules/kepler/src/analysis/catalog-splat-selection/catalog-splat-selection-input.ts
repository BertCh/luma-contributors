// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {Buffer, type Device} from '@luma.gl/core';
import {getGPUVectorFormatInfo} from '@luma.gl/graph/gpu-data';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPUSplatScene} from '@luma-contributors/analysis/splat-analysis';
import type {CatalogGpuSession} from '../catalog-gpu-session';

export const SPLAT_SELECTION_ID = 'splat-select-sphere';

/** Fixed input column names and component order for the decoded table route. */
export const SPLAT_SCENE_COLUMNS = {
  positions: ['x', 'y', 'z'],
  scales: ['scale_x', 'scale_y', 'scale_z'],
  rotations: ['rotation_w', 'rotation_x', 'rotation_y', 'rotation_z'],
  opacities: ['opacity'],
  sourceIds: ['source_id']
} as const;

/** Bounds both the GPU scratch and the number of rows published to the interactive catalog. */
export const MAXIMUM_CATALOG_SPLAT_ROWS = 4096;

export const MISSING_SPLAT_SOURCE_ID = 0xffffffff;

/** Smallest positive normal float32, keeping the GPU radius out of the subnormal range. */
const MINIMUM_POSITIVE_RADIUS = 2 ** -126;
const MAXIMUM_FLOAT32_COORDINATE = (2 - 2 ** -23) * 2 ** 127;

const SCENE_FORMATS = {
  positions: 'float32x3',
  scales: 'float32x3',
  rotations: 'float32x4',
  opacities: 'float32',
  sourceIds: 'uint32',
  mask: 'uint32'
} as const;

/**
 * Packed device buffers starting at byte zero, with one value per scene row. The caller keeps
 * the buffers and their contents stable until the run settles, including on cancellation.
 */
export type CatalogResidentSplatScene = Readonly<{
  rowCount: number;
  /** One positive metric scale for all three local Cartesian axes. */
  metersPerUnit: number;
  /** Three float32 centre components in local scene units. */
  positions: Buffer;
  /** Three positive float32 linear one-sigma axis lengths in scene units. */
  scales: Buffer;
  /** Four float32 quaternion components in [w, x, y, z] order. */
  rotations: Buffer;
  /** One float32 linear opacity in [0, 1]. */
  opacities: Buffer;
  /** One uint32 caller identity. 0xffffffff denotes a missing identity. */
  sourceIds: Buffer;
  /** Optional uint32 row filter. Nonzero keeps the row. */
  mask?: Buffer;
}>;

export type CatalogSplatSphere = Readonly<{
  /** Sphere centre in the scene's local Cartesian coordinates. */
  center: readonly [number, number, number];
  /** Positive physical radius. In scene units it must round to a normal finite float32. */
  radiusMeters: number;
}>;

export type CatalogSplatSceneViews = GPUSplatScene & {sourceIds: GraphDataView<'uint32'>};

export type CatalogSplatSelectionSettings = {
  center: [number, number, number];
  radiusMeters: number;
  metersPerUnit: number;
  radius: number;
};

export function validateCatalogSplatRowCount(rowCount: number): void {
  validateCapacity(
    SPLAT_SELECTION_ID,
    'scene.rowCount',
    rowCount,
    1,
    MAXIMUM_CATALOG_SPLAT_ROWS,
    'MAXIMUM_CATALOG_SPLAT_ROWS'
  );
}

export function prepareCatalogSplatSelection(
  metersPerUnit: number,
  center: readonly number[] | undefined,
  radiusMeters: number
): CatalogSplatSelectionSettings {
  validateRequirement(
    SPLAT_SELECTION_ID,
    Number.isFinite(metersPerUnit) && metersPerUnit > 0,
    'scene.metersPerUnit must be finite and greater than 0'
  );
  // Publishing metre coordinates is host float64 arithmetic over finite float32 centres.
  validateRequirement(
    SPLAT_SELECTION_ID,
    Number.isFinite(metersPerUnit * MAXIMUM_FLOAT32_COORDINATE),
    'scene.metersPerUnit must keep finite float32 scene coordinates finite in meters'
  );
  validateRequirement(
    SPLAT_SELECTION_ID,
    Array.isArray(center) && center.length === 3,
    'sphere.center must have exactly 3 scene-coordinate components'
  );
  const coordinates: [number, number, number] = [center[0], center[1], center[2]];
  coordinates.forEach((coordinate, axis) =>
    validateFiniteNumber(SPLAT_SELECTION_ID, `sphere.center[${axis}]`, coordinate)
  );
  // Float32 displacement can flush a subnormal difference to zero on the GPU.
  validateRequirement(
    SPLAT_SELECTION_ID,
    Number.isFinite(radiusMeters) && radiusMeters > 0,
    'sphere.radiusMeters must be finite and greater than 0'
  );
  const radius = radiusMeters / metersPerUnit;
  validateFiniteNumber(
    SPLAT_SELECTION_ID,
    'sphere.radiusMeters / scene.metersPerUnit',
    radius,
    MINIMUM_POSITIVE_RADIUS
  );
  return {center: coordinates, radiusMeters, metersPerUnit, radius};
}

export function validateResidentSplatColumns(
  device: Device,
  scene: CatalogResidentSplatScene
): void {
  for (const name of Object.keys(SCENE_FORMATS) as (keyof typeof SCENE_FORMATS)[]) {
    const buffer = scene[name];
    if (name === 'mask' && buffer === undefined) continue;
    const path = `scene.${name}`;
    validateRequirement(
      SPLAT_SELECTION_ID,
      buffer instanceof Buffer,
      `${path} must be given as a luma.gl Buffer`
    );
    validateRequirement(
      SPLAT_SELECTION_ID,
      buffer.device === device && !buffer.destroyed,
      `${path} must be a live buffer on context.device`
    );
    validateRequirement(
      SPLAT_SELECTION_ID,
      (buffer.usage & Buffer.STORAGE) !== 0,
      `${path} must have STORAGE usage`
    );
    const byteLength = scene.rowCount * getGPUVectorFormatInfo(SCENE_FORMATS[name]).byteLength;
    validateRequirement(
      SPLAT_SELECTION_ID,
      buffer.byteLength >= byteLength,
      `${path} must contain at least ${byteLength} packed bytes for scene.rowCount`
    );
    validateGPUStorageBindingByteLength(
      device,
      SPLAT_SELECTION_ID,
      path,
      byteLength,
      'reduce scene.rowCount'
    );
  }
}

export function importResidentSplatColumns(
  session: CatalogGpuSession,
  scene: CatalogResidentSplatScene
): CatalogSplatSceneViews {
  const importColumn = <Name extends keyof typeof SCENE_FORMATS>(name: Name, buffer: Buffer) => {
    const format = SCENE_FORMATS[name];
    const length = scene.rowCount;
    const byteLength = length * getGPUVectorFormatInfo(format).byteLength;
    return session.graph.createDataView(
      session.graph.importBuffer({id: name, byteLength, usage: Buffer.STORAGE}, buffer),
      {format, length}
    );
  };
  return {
    positions: importColumn('positions', scene.positions),
    scales: importColumn('scales', scene.scales),
    rotations: importColumn('rotations', scene.rotations),
    opacities: importColumn('opacities', scene.opacities),
    sourceIds: importColumn('sourceIds', scene.sourceIds),
    ...(scene.mask ? {mask: importColumn('mask', scene.mask)} : {})
  };
}
