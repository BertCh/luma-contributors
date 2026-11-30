// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatLookAtCamera,
  getSplatNadirCamera,
  getSplatVerticalSectionCamera
} from '../../../src/splat-analysis/operations/splat-camera';
import type {SplatReferenceScene} from './splat-reference';

type Position = [number, number, number];
type Rotation = [number, number, number, number];
type Color = [number, number, number, number];

type SceneRow = {
  position: Position;
  scale?: Position;
  rotation?: Rotation;
  opacity?: number;
  color?: Color;
  semanticId?: number;
  mask?: number;
};

function makeScene(rows: readonly SceneRow[]): SplatReferenceScene {
  return {
    positions: rows.flatMap(row => row.position),
    scales: rows.flatMap(row => row.scale ?? [0.25, 0.25, 0.25]),
    rotations: rows.flatMap(row => row.rotation ?? [1, 0, 0, 0]),
    opacities: rows.map(row => row.opacity ?? 0.8),
    colors: rows.flatMap(row => row.color ?? [1, 1, 1, 1]),
    semanticIds: rows.map(row => row.semanticId ?? 0xffffffff),
    mask: rows.map(row => row.mask ?? 1)
  };
}

/** Pixel dimensions of the standard perspective test frame. Its central pixel is [16.5, 16.5]. */
export const SPLAT_TEST_IMAGE_SIZE = {width: 33, height: 33};

/** Scene-axis camera for the analytic, invalid, empty and random scenes, eye at the origin. */
export const SPLAT_TEST_PERSPECTIVE_CAMERA = getSplatLookAtCamera({
  eye: [0, 0, 0],
  target: [0, 1, 0],
  verticalFieldOfViewDegrees: 90,
  ...SPLAT_TEST_IMAGE_SIZE,
  near: 0.125,
  far: 32
});

/** Sample grid for a north-up view of the analytic, invalid, empty and random scenes. */
export const SPLAT_TEST_GRID = {westEdge: -4, northEdge: 9, cellSize: 0.25, width: 32, height: 40};

/** North-up camera on the standard test grid, looking from elevation 8 down to -4. */
export const SPLAT_TEST_NADIR_CAMERA = getSplatNadirCamera(SPLAT_TEST_GRID, {
  topElevation: 8,
  bottomElevation: -4
});

/** Standard vertical section on x = 0, along north with elevations decreasing down the image. */
export const SPLAT_TEST_VERTICAL_SECTION = getSplatVerticalSectionCamera({
  start: [0, 0],
  end: [0, 9],
  topElevation: 3,
  bottomElevation: -3,
  pixelSize: 0.25
});

/** One isotropic splat of scale 0.25 at depth 2 with opacity 0.8, on the perspective optical axis. */
export const SPLAT_TEST_ISOTROPIC_SCENE = makeScene([{position: [0, 2, 0]}]);

/**
 * Two parallel axis-centred flat splats facing the perspective camera. Back row first:
 * depth 5 opacity 0.9, then depth 2 opacity 0.4. Centre opacity is 0.94 and median depth is 5.
 */
export const SPLAT_TEST_TWO_SHEETS_SCENE = makeScene([
  {position: [0, 5, 0], scale: [0.75, 0.03125, 0.75], opacity: 0.9, color: [0, 0, 1, 1]},
  {position: [0, 2, 0], scale: [0.75, 0.03125, 0.75], opacity: 0.4, color: [1, 0, 0, 1]}
]);

/** Two coincident anisotropic splats at depth 3, the second rotated 90 degrees about the view axis. */
export const SPLAT_TEST_ANISOTROPIC_SCENE = makeScene([
  {position: [0, 3, 0], scale: [0.5, 0.25, 0.125]},
  {
    position: [0, 3, 0],
    scale: [0.5, 0.25, 0.125],
    rotation: [Math.SQRT1_2, 0, Math.SQRT1_2, 0]
  }
]);

/** NaN position, zero scale, negative scale, zero quaternion, opacity above one, then a masked row. */
export const SPLAT_TEST_INVALID_SCENE = makeScene([
  {position: [NaN, 2, 0]},
  {position: [0, 2, 0], scale: [0, 0.25, 0.25]},
  {position: [0, 2, 0], scale: [0.25, -0.25, 0.25]},
  {position: [0, 2, 0], rotation: [0, 0, 0, 0]},
  {position: [0, 2, 0], opacity: 1.5},
  {position: [0, 2, 0], mask: 0}
]);

/** An empty scene with a zero-length column for each format. */
export const SPLAT_TEST_EMPTY_SCENE = makeScene([]);

/**
 * Builds 200 deterministic splats in [-3, 3] east, [2, 8] north and [-2, 2] elevation.
 * The integer seed selects a xorshift32 sequence. A zero seed uses the default nonzero state.
 */
export function makeSplatTestRandomScene(seed = 0x5a172027): SplatReferenceScene {
  let state = seed >>> 0 || 0x5a172027;
  function random(): number {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 0x100000000;
  }
  return makeScene(
    Array.from({length: 200}, (_, row) => ({
      position: [6 * random() - 3, 2 + 6 * random(), 4 * random() - 2],
      scale: [0.06 + 0.4 * random(), 0.06 + 0.4 * random(), 0.06 + 0.4 * random()],
      rotation: [2 * random() - 1, 2 * random() - 1, 2 * random() - 1, 2 * random() - 1],
      opacity: 0.15 + 0.75 * random(),
      color: [random(), random(), random(), 1],
      semanticId: row % 4
    }))
  );
}

/** North-up unit-cell grid covering x and y from 0 to 8, with northern edge at y = 8. */
export const SPLAT_TEST_TERRAIN_GRID = {
  westEdge: 0,
  northEdge: 8,
  cellSize: 1,
  width: 8,
  height: 8
};

/** Elevation of the terrain plane, z = 1 + x / 8 + y / 16. */
export function getSplatTestTerrainElevation(east: number, north: number): number {
  return 1 + east / 8 + north / 16;
}

/** Extents of the elevated box, measured at its outermost splat centres. */
export const SPLAT_TEST_TERRAIN_BOX = {
  minimum: [2.5, 2.5, 3.5],
  maximum: [4.5, 4.5, 4.5]
} as const;

/**
 * Flat horizontal splats centred on each terrain grid cell at the plane elevation, plus
 * two 3 by 3 layers above it at elevations 3.5 and 4.5. The box is red, the terrain green.
 */
export const SPLAT_TEST_TERRAIN_SCENE = makeScene([
  ...Array.from({length: 64}, (_, cell): SceneRow => {
    const east = (cell % 8) + 0.5;
    const north = 7.5 - Math.floor(cell / 8);
    return {
      position: [east, north, getSplatTestTerrainElevation(east, north)],
      scale: [0.4, 0.4, 0.0625],
      opacity: 0.95,
      color: [0.15, 0.7, 0.25, 1],
      semanticId: 0
    };
  }),
  ...Array.from(
    {length: 18},
    (_, cell): SceneRow => ({
      position: [2.5 + (cell % 3), 2.5 + (Math.floor(cell / 3) % 3), 3.5 + Math.floor(cell / 9)],
      scale: [0.4, 0.4, 0.25],
      opacity: 0.98,
      color: [0.85, 0.2, 0.1, 1],
      semanticId: 1
    })
  )
]);

/** Oblique camera for the terrain and raised box, using the standard perspective image size. */
export const SPLAT_TEST_TERRAIN_PERSPECTIVE_CAMERA = getSplatLookAtCamera({
  eye: [4, -6, 6],
  target: [4, 4, 2],
  verticalFieldOfViewDegrees: 60,
  ...SPLAT_TEST_IMAGE_SIZE,
  near: 0.125,
  far: 32
});

/** Terrain camera looking from elevation 8 down to 0, with one pixel per terrain grid cell. */
export const SPLAT_TEST_TERRAIN_NADIR_CAMERA = getSplatNadirCamera(SPLAT_TEST_TERRAIN_GRID, {
  topElevation: 8,
  bottomElevation: 0
});

/** Vertical section at northing 3.5 through both the terrain and the box. */
export const SPLAT_TEST_TERRAIN_VERTICAL_SECTION = getSplatVerticalSectionCamera({
  start: [0, 3.5],
  end: [8, 3.5],
  topElevation: 6,
  bottomElevation: 0,
  pixelSize: 0.25
});

/** Packed scene columns, with RGBA represented by four float32 words. */
export type PackedSplatTestScene = {
  positions: Float32Array;
  scales: Float32Array;
  rotations: Float32Array;
  opacities: Float32Array;
  colors?: Float32Array;
  semanticIds?: Uint32Array;
  mask?: Uint32Array;
};

/** Packs the fixture for GPU upload. Pass the same arrays to the oracle to compare rounded inputs. */
export function packSplatTestScene(scene: SplatReferenceScene): PackedSplatTestScene {
  return {
    positions: Float32Array.from(scene.positions),
    scales: Float32Array.from(scene.scales),
    rotations: Float32Array.from(scene.rotations),
    opacities: Float32Array.from(scene.opacities),
    colors: scene.colors && Float32Array.from(scene.colors),
    semanticIds: scene.semanticIds && Uint32Array.from(scene.semanticIds),
    mask: scene.mask && Uint32Array.from(scene.mask)
  };
}

/** Packs normalized RGBA for tests using the GPU's unorm8x4 column format. */
export function packSplatTestColorsAsUnorm8(colors: ArrayLike<number>): Uint8Array {
  return Uint8Array.from(colors, value => Math.round(255 * Math.min(1, Math.max(0, value))));
}
