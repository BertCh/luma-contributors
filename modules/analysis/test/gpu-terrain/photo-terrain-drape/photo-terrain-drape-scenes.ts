// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../../src/analysis-core/contracts/earth';
import type {GPUTerrainCameraRangeImageSettings} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import {computeTerrainCameraRangeImageOnCPU} from '../camera-range-image/camera-range-image-oracle';
import type {PhotoDrapeOraclePhoto, PhotoDrapeOracleScene} from './photo-terrain-drape-oracle';

function terrainGrid(
  width: number,
  height: number,
  east = 0,
  north = 0,
  scale = 1
): GPURasterMetadata {
  return {
    width,
    height,
    affine: [scale, 0, east, 0, -scale, north],
    pixelInterpretation: 'point'
  };
}

function solidPhoto(width: number, height: number, color: readonly number[]): Float32Array {
  return Float32Array.from({length: 4 * width * height}, (_, index) => color[index % 4]);
}

function overhead(
  eye: GPUTerrainCameraRangeImageSettings['eye'],
  focal: number,
  center: number
): GPUTerrainCameraRangeImageSettings {
  return {
    eye,
    cameraToEnu: [1, 0, 0, 0, -1, 0, 0, 0, -1],
    intrinsics: [focal, 0, center, 0, focal, center, 0, 0, 1],
    earthCurvature: false
  };
}

function rangeFromTerrain(
  grid: GPURasterMetadata,
  elevation: Float32Array,
  imageWidth: number,
  imageHeight: number,
  camera: GPUTerrainCameraRangeImageSettings
): Float32Array {
  return Float32Array.from(
    computeTerrainCameraRangeImageOnCPU({
      grid,
      values: elevation,
      imageWidth,
      imageHeight,
      settings: camera
    }).range
  );
}

export function createRidgeScene(): PhotoDrapeOracleScene {
  const grid = terrainGrid(7, 5, 0, 2);
  const elevation = Float32Array.from({length: 35}, (_, index) => (index % 7 === 2 ? 2 : 0));
  const imageWidth = 13;
  const imageHeight = 13;
  const cameraA: GPUTerrainCameraRangeImageSettings = {
    eye: [0, 0, 2],
    cameraToEnu: [
      0,
      -1 / Math.sqrt(5),
      2 / Math.sqrt(5),
      -1,
      0,
      0,
      0,
      -2 / Math.sqrt(5),
      -1 / Math.sqrt(5)
    ],
    intrinsics: [7, 0, 6.5, 0, 7, 6.5, 0, 0, 1],
    earthCurvature: false
  };
  const cameraB = overhead([4, 0, 8], 8, 6.5);
  const photos = ([cameraA, cameraB] as const).map((camera, index) => ({
    imageWidth,
    imageHeight,
    camera,
    pixels: solidPhoto(
      imageWidth,
      imageHeight,
      index === 0 ? [0.7, 0.2, 0.2, 1] : [0.2, 0.3, 0.7, 1]
    ),
    range: rangeFromTerrain(grid, elevation, imageWidth, imageHeight, camera),
    rangeComplete: 1
  }));
  return {grid, elevation, photos, overlapPairs: [], settings: {depthBias: 0.4}};
}

export const RIDGE_VALLEY_CELL = 2 * 7 + 4;
export const RIDGE_FRONT_CELL = 2 * 7 + 1;

export function createGainScene(): PhotoDrapeOracleScene {
  const width = 17;
  const grid: GPURasterMetadata = {
    ...terrainGrid(width, width, -8.5, 8.5),
    pixelInterpretation: 'area'
  };
  const camera = overhead([0, 0, 10], 10, 8.5);
  const range = Float32Array.from({length: width ** 2}, (_, index) =>
    Math.hypot((index % width) - 8, 8 - Math.floor(index / width), 10)
  );
  const colors = [
    [0.3, 0.32, 0.1792, 1],
    [0.3, 0.5, 0.4375, 1],
    [0.3, 0.4, 0.28, 1],
    [0.12, 0.7, 0.42, 1]
  ];
  const photos: PhotoDrapeOraclePhoto[] = colors.map(color => ({
    imageWidth: width,
    imageHeight: width,
    range,
    camera,
    pixels: solidPhoto(width, width, color),
    rangeComplete: 1
  }));
  // The first workgroup straddles the real median. Its lower half alone has a different
  // median when the final 33 baseline cells are omitted. The center retains the baseline color.
  for (let index = 2; index < 256; index++) {
    if (index === 144) continue;
    const scale = index < 129 ? 0.8 : 1.4;
    for (let channel = 0; channel < 3; channel++) photos[0].pixels[4 * index + channel] *= scale;
  }
  const elevation = new Float32Array(width ** 2);
  elevation[1] = -9999;
  const validity = new Uint32Array(width ** 2).fill(1);
  validity[0] = 0;
  return {
    grid,
    elevation,
    validity,
    noDataValue: -9999,
    settings: {gainRegularization: 0},
    photos,
    overlapPairs: [
      [0, 1],
      [1, 2]
    ]
  };
}

export function createPercentageCloserScene(): PhotoDrapeOracleScene {
  const grid = terrainGrid(3, 3, 0, 2);
  const camera: GPUTerrainCameraRangeImageSettings = {
    ...overhead([1, 1, 10], 10, 2.5),
    intrinsics: [10, 0, 2, 0, 10, 3, 0, 0, 1]
  };
  const pixels = solidPhoto(5, 5, [0.1, 0.4, 0.6, 1]);
  // Only the top-left corner passes. Pixel (2, 3) has range-lattice fractions (1/4, 3/4).
  const range = new Float32Array([10, 1, 1, 1]);
  const photo = {
    imageWidth: 5,
    imageHeight: 5,
    rangeStride: 2,
    camera,
    pixels,
    range,
    rangeComplete: 1
  };
  return {
    grid,
    elevation: new Float32Array(9),
    photos: [photo],
    overlapPairs: [],
    visibility: 'percentage-closer',
    settings: {minimumVisibility: 0.18}
  };
}

export function createCurvedScene(): PhotoDrapeOracleScene {
  const grid = terrainGrid(3, 3, 15_000, 5_000, 5_000);
  const elevation = new Float32Array(9);
  const east = 20_000;
  const eyeHeight = 3_000;
  const downward = eyeHeight + (0.87 * east ** 2) / (2 * GPU_EARTH_MEAN_RADIUS_METERS);
  const magnitude = Math.hypot(east, downward);
  const camera: GPUTerrainCameraRangeImageSettings = {
    eye: [0, 0, eyeHeight],
    cameraToEnu: [
      0,
      -downward / magnitude,
      east / magnitude,
      -1,
      0,
      0,
      0,
      -east / magnitude,
      -downward / magnitude
    ],
    intrinsics: [2010, 9, 1.5, 0, 2000, 1.5, 0, 0, 1],
    earthCurvature: true
  };
  return {
    grid,
    elevation,
    overlapPairs: [],
    photos: [
      {
        imageWidth: 3,
        imageHeight: 3,
        camera,
        pixels: solidPhoto(3, 3, [0.3, 0.2, 0.7, 1]),
        range: rangeFromTerrain(grid, elevation, 3, 3, camera),
        rangeComplete: 1
      }
    ]
  };
}

export function createSlopedColorScene(): PhotoDrapeOracleScene {
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    affine: [1, 0.25, 0, 0.125, -1, 0],
    pixelInterpretation: 'point'
  };
  const elevation = Float32Array.from(
    {length: 9},
    (_, index) => 0.5 * ((index % 3) + 0.25 * Math.floor(index / 3))
  );
  const camera = overhead([1.25, -0.875, 10.625], 10, 2);
  const pixels = solidPhoto(4, 4, [1, 1, 1, 0]);
  // The center projects exactly halfway between four pixel centers. White has zero alpha.
  pixels.set([0.3, 0, 0, 1], 4 * (4 + 1));
  pixels.set([0, 0.6, 0, 1], 4 * (4 + 2));
  pixels.set([0, 0, 0.9, 1], 4 * (8 + 1));
  return {
    grid,
    elevation,
    overlapPairs: [],
    photos: [
      {
        imageWidth: 4,
        imageHeight: 4,
        camera,
        pixels,
        range: new Float32Array(16).fill(100)
      }
    ]
  };
}

export function createCloseGroundScene(fractionalEye: boolean): PhotoDrapeOracleScene {
  const grid = terrainGrid(5, 5, 0, 4);
  const elevation = new Float32Array(25);
  const camera = {
    ...overhead(fractionalEye ? [1.375, 1.375, 10] : [1, 1, 10], 20, 3.5),
    maximumDistance: 1
  };
  const pixels = solidPhoto(7, 7, [0, 0, 0.2, 1]);
  for (let index = 0; index < 49; index++) {
    pixels[4 * index] = (index % 7) / 10;
    pixels[4 * index + 1] = Math.floor(index / 7) / 10;
  }
  return {
    grid,
    elevation,
    overlapPairs: [],
    photos: [
      {
        imageWidth: 7,
        imageHeight: 7,
        camera,
        pixels,
        rangeComplete: 1,
        range: rangeFromTerrain(grid, elevation, 7, 7, camera)
      }
    ]
  };
}

export const CLOSE_GROUND_CELL = 3 * 5 + 1;

export function createNearHorizonScene(): PhotoDrapeOracleScene {
  const grid = terrainGrid(3, 3, 10_000, 5_000, 5_000);
  const elevation = new Float32Array(9);
  const groundDistance = 15_000;
  const eyeHeight = 20;
  const downward = eyeHeight + groundDistance ** 2 / (2 * GPU_EARTH_MEAN_RADIUS_METERS);
  const magnitude = Math.hypot(groundDistance, downward);
  const camera: GPUTerrainCameraRangeImageSettings = {
    eye: [0, 0, eyeHeight],
    cameraToEnu: [
      0,
      -downward / magnitude,
      groundDistance / magnitude,
      -1,
      0,
      0,
      0,
      -groundDistance / magnitude,
      -downward / magnitude
    ],
    intrinsics: [50_000, 0, 1.5, 0, 50_000, 1.5, 0, 0, 1],
    earthCurvature: true,
    refractionCoefficient: 0
  };
  return {
    grid,
    elevation,
    overlapPairs: [],
    photos: [
      {
        imageWidth: 3,
        imageHeight: 3,
        camera,
        pixels: solidPhoto(3, 3, [0.3, 0.2, 0.7, 1]),
        range: rangeFromTerrain(grid, elevation, 3, 3, camera),
        rangeComplete: 1
      }
    ]
  };
}

export function createAnisotropicAffineScene(): PhotoDrapeOracleScene {
  const grid: GPURasterMetadata = {
    width: 2,
    height: 2,
    affine: [1e30, 0, 0, 0, 1e-30, 0],
    pixelInterpretation: 'point'
  };
  const camera = overhead([0, 0, 10], 10, 0.5);
  return {
    grid,
    elevation: new Float32Array(4),
    overlapPairs: [],
    photos: [
      {
        imageWidth: 1,
        imageHeight: 1,
        camera,
        pixels: new Float32Array([0.2, 0.3, 0.4, 1]),
        range: new Float32Array([10])
      }
    ]
  };
}

export function createConflictingGainScene(singleOverlap: boolean): PhotoDrapeOracleScene {
  const width = 17;
  const grid = terrainGrid(width, width, -8, 8);
  const camera = overhead([0, 0, 10], 10, 8.5);
  const range = Float32Array.from({length: width ** 2}, (_, row) =>
    Math.hypot((row % width) - 8, 8 - Math.floor(row / width), 10)
  );
  const photos = Array.from({length: singleOverlap ? 2 : 3}, () => ({
    imageWidth: width,
    imageHeight: width,
    range,
    camera,
    pixels: new Float32Array(4 * width ** 2),
    rangeComplete: 1
  }));
  const setColor = (photo: number, cell: number, value: number) =>
    photos[photo].pixels.set([value, value, value, 1], 4 * cell);
  if (singleOverlap) {
    setColor(0, 144, 0.2);
    setColor(1, 144, 0.4);
    setColor(0, 145, 0.25);
    setColor(1, 146, 0.5);
  } else {
    for (let cell = 0; cell < 120; cell++) {
      setColor(0, cell, 0.2);
      setColor(1, cell, 0.4);
    }
    for (let cell = 120; cell < 240; cell++) {
      setColor(1, cell, 0.2);
      setColor(2, cell, 0.4);
    }
    for (let cell = 240; cell < 264; cell++) {
      setColor(0, cell, 0.4);
      setColor(2, cell, 0.2);
    }
  }
  return {grid, elevation: new Float32Array(width ** 2), photos, overlapPairs: 'all'};
}
