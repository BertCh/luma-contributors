// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CatalogTableInput} from '../../src/analysis/catalog-data-input';

type Position = readonly [number, number, number];
type Gaussian = {
  position: Position;
  scales: Position;
  rotation: readonly [number, number, number, number];
  opacity: number;
  sourceId: number;
  mask: number;
};

function gaussian(
  position: Position,
  sourceId: number,
  overrides: Partial<Gaussian> = {}
): Gaussian {
  return {
    position,
    scales: [1, 2, 3],
    rotation: [2, 0, 0, 0],
    opacity: 0.5,
    sourceId,
    mask: 1,
    ...overrides
  };
}

export const SPLAT_FIXTURE = [
  gaussian([4, -2, 2], 49),
  gaussian([1, -2, 4], 0xfffffffe, {mask: 7}),
  gaussian([NaN, -2, 2], 17, {mask: 0}),
  gaussian([2, -1, 2], 0, {opacity: 0}),
  gaussian([2.5, -0.5, 2], 74),
  gaussian([1, -2, 2], 29, {rotation: [0, 0, 0, 0]}),
  gaussian([1, -2, 2], 0xffffffff),
  gaussian([1, -2, 1], 30, {opacity: 1.5}),
  gaussian([1, -2, 4.25], 40),
  gaussian([1, -2, 2], 63, {mask: 0})
];

export const SPHERE_CENTER = [1, -2, 2] as const;
export const SPHERE_RADIUS_METERS = 5;
export const SCENE_METERS_PER_UNIT = 2.5;

/** Independent float64 metric sphere test for fixture values separated from rounding ambiguity. */
export function selectSplatFixtureOnCpu(center: Position, radiusMeters: number, useMask = true) {
  const rows: number[] = [];
  let invalidCount = 0;
  const mask = SPLAT_FIXTURE.map((gaussian, row) => {
    if (useMask && !gaussian.mask) return 0;
    const valid =
      gaussian.position.every(Number.isFinite) &&
      gaussian.scales.every(scale => Number.isFinite(scale) && scale > 0) &&
      gaussian.rotation.every(Number.isFinite) &&
      gaussian.rotation.some(component => component !== 0) &&
      gaussian.opacity >= 0 &&
      gaussian.opacity <= 1;
    if (!valid) {
      invalidCount++;
      return 0;
    }
    const distanceMeters = Math.hypot(
      ...gaussian.position.map(
        (coordinate, axis) => (coordinate - center[axis]) * SCENE_METERS_PER_UNIT
      )
    );
    if (distanceMeters > radiusMeters) return 0;
    rows.push(row);
    return 1;
  });
  return {rows, mask, count: rows.length, invalidCount};
}

export function makeSplatFixtureTable(): CatalogTableInput {
  const columns = {
    x: SPLAT_FIXTURE.map(gaussian => gaussian.position[0]),
    y: SPLAT_FIXTURE.map(gaussian => gaussian.position[1]),
    z: SPLAT_FIXTURE.map(gaussian => gaussian.position[2]),
    scale_x: SPLAT_FIXTURE.map(gaussian => gaussian.scales[0]),
    scale_y: SPLAT_FIXTURE.map(gaussian => gaussian.scales[1]),
    scale_z: SPLAT_FIXTURE.map(gaussian => gaussian.scales[2]),
    rotation_w: SPLAT_FIXTURE.map(gaussian => gaussian.rotation[0]),
    rotation_x: SPLAT_FIXTURE.map(gaussian => gaussian.rotation[1]),
    rotation_y: SPLAT_FIXTURE.map(gaussian => gaussian.rotation[2]),
    rotation_z: SPLAT_FIXTURE.map(gaussian => gaussian.rotation[3]),
    opacity: SPLAT_FIXTURE.map(gaussian => gaussian.opacity),
    source_id: SPLAT_FIXTURE.map(gaussian =>
      gaussian.sourceId === 0xffffffff ? null : gaussian.sourceId
    ),
    mask: SPLAT_FIXTURE.map(gaussian => gaussian.mask)
  };
  return {
    type: 'table',
    table: {
      id: 'synthetic-gaussians',
      label: 'Synthetic Gaussians',
      rowCount: SPLAT_FIXTURE.length,
      columns,
      columnTypes: Object.fromEntries(Object.keys(columns).map(name => [name, 'float64' as const]))
    }
  };
}
