// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUTerrainCameraRangeImageSettings} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import type {CameraRangeImageScene} from './camera-range-image-oracle';

const DIAGONAL_COMPONENT = Math.SQRT1_2;
export const LOOK_DOWN = [1, 0, 0, 0, -1, 0, 0, 0, -1] as const;
export const LOOK_EAST = [0, 0, 1, -1, 0, 0, 0, -1, 0] as const;
const LOOK_WEST = [0, 0, -1, 1, 0, 0, 0, -1, 0] as const;
const LOOK_UP = [1, 0, 0, 0, 1, 0, 0, 0, 1] as const;
const LOOK_EAST_DOWN = [
  0,
  DIAGONAL_COMPONENT,
  DIAGONAL_COMPONENT,
  1,
  0,
  0,
  0,
  DIAGONAL_COMPONENT,
  -DIAGONAL_COMPONENT
] as const;
const LOOK_NORTHEAST = [
  DIAGONAL_COMPONENT,
  0,
  DIAGONAL_COMPONENT,
  -DIAGONAL_COMPONENT,
  0,
  DIAGONAL_COMPONENT,
  0,
  -1,
  0
] as const;

const UNIT_POINT_AFFINE = [1, 0, 0, 0, 1, 0] as const;

function makeScene(
  width: number,
  height: number,
  sample: (column: number, row: number) => number,
  settings: Partial<GPUTerrainCameraRangeImageSettings> = {},
  affine: GPURasterMetadata['affine'] = UNIT_POINT_AFFINE
): CameraRangeImageScene {
  return {
    grid: {width, height, affine, pixelInterpretation: 'point'},
    values: Float32Array.from({length: width * height}, (_, index) =>
      sample(index % width, Math.floor(index / width))
    ),
    imageWidth: 1,
    imageHeight: 1,
    settings: {
      intrinsics: [1, 0, 0.5, 0, 1, 0.5, 0, 0, 1],
      cameraToEnu: LOOK_DOWN,
      eye: [0.5, 0.5, 10],
      earthCurvature: false,
      maximumDistance: 100,
      ...settings
    }
  };
}

const flat = makeScene(9, 9, () => 0);
export const verticalPlane = makeScene(2, 2, () => 0, {maximumDistance: 1});
export const obliqueGroundCap = makeScene(14, 2, () => 0, {
  eye: [0, 0.5, 10],
  cameraToEnu: LOOK_EAST_DOWN,
  maximumDistance: 12
});
export const obliqueBeyondGroundCap = {
  ...obliqueGroundCap,
  settings: {...obliqueGroundCap.settings, maximumDistance: 9.99}
};
export const stridedFlat: CameraRangeImageScene = {
  ...flat,
  grid: {...flat.grid, affine: [2, 1, 1_000_000, 0, -2, 2_000_000], pixelInterpretation: 'area'},
  imageWidth: 7,
  imageHeight: 5,
  stride: 2,
  settings: {
    ...flat.settings,
    eye: [1_000_013.5, 1_999_991, 10],
    intrinsics: [10, 2, 3.5, 0, 10, 2.5, 0, 0, 1]
  }
};

export const tiltedPlane = makeScene(6, 4, (column, row) => 2 * column + row, {
  eye: [0, 1, 5],
  cameraToEnu: LOOK_EAST_DOWN
});

export const singleBlock = makeScene(11, 3, column => (column === 4 || column === 5 ? 10 : 0), {
  eye: [-2, 1, 5],
  cameraToEnu: LOOK_EAST
});
export const westboundBlock = {
  ...singleBlock,
  settings: {...singleBlock.settings, eye: [12, 1, 5] as const, cameraToEnu: LOOK_WEST}
};
export const cappedBlock = {
  ...singleBlock,
  settings: {...singleBlock.settings, maximumDistance: 5.5}
};
export const blockBeyondCap = {
  ...singleBlock,
  settings: {...singleBlock.settings, maximumDistance: 5.49}
};

export const cone = makeScene(
  11,
  5,
  (column, row) => Math.max(0, 8 - 2 * Math.hypot(column - 5, row - 2)),
  {
    eye: [0, 2, 3],
    cameraToEnu: LOOK_EAST
  }
);

export const saddle = makeScene(2, 2, (column, row) => (column === row ? 0 : 4), {
  eye: [0, 0, 1.5],
  cameraToEnu: LOOK_NORTHEAST
});
export const tangentSaddle = {...saddle, settings: {...saddle.settings, eye: [0, 0, 2] as const}};

export const nearTangentMiss = {
  ...saddle,
  settings: {...saddle.settings, eye: [0, 0, 2.0001] as const}
};

export const nonDyadicTangent = makeScene(
  2,
  2,
  (column, row) => (column !== row ? 140 : column === 0 ? 0 : -120),
  {eye: [0, 0, 49], cameraToEnu: LOOK_NORTHEAST}
);
export const TANGENT_HEIGHT_INCREMENT = 2 ** -18;
export const aboveNonDyadicTangent = {
  ...nonDyadicTangent,
  settings: {...nonDyadicTangent.settings, eye: [0, 0, 49 + TANGENT_HEIGHT_INCREMENT] as const}
};
export const belowNonDyadicTangent = {
  ...nonDyadicTangent,
  settings: {...nonDyadicTangent.settings, eye: [0, 0, 49 - TANGENT_HEIGHT_INCREMENT] as const}
};

export const blockWithHoles: CameraRangeImageScene = {
  ...singleBlock,
  // All row-2 samples are invalid. The ray lies on the shared boundary with the valid row-0/1 cells.
  validity: Uint32Array.from({length: 33}, (_, index) => Number(index < 22)),
  scale: 2,
  offset: 1
};
export const maskedBlock = {
  ...blockWithHoles,
  settings: {...blockWithHoles.settings, eye: [-2, 1.5, 5] as const}
};

const WIDE_BOUNDARY_COLUMN = 32_768;
const WIDE_BOUNDARY_OFFSET = 1 / 1024;
const widePlane = makeScene(WIDE_BOUNDARY_COLUMN + 2, 2, () => 0, {
  eye: [WIDE_BOUNDARY_COLUMN + WIDE_BOUNDARY_OFFSET, 0.5, 10]
});
export const widePlaneMaskedCell = {
  ...widePlane,
  validity: Uint32Array.from(widePlane.values, (_, index) =>
    Number(index % widePlane.grid.width !== widePlane.grid.width - 1)
  )
};
export const widePlaneValidCell = {
  ...widePlaneMaskedCell,
  settings: {
    ...widePlane.settings,
    eye: [WIDE_BOUNDARY_COLUMN - WIDE_BOUNDARY_OFFSET, 0.5, 10] as const
  }
};

export const noDataBlock = {...singleBlock, noDataValue: 10};
export const decimalNoDataPlane = {...makeScene(2, 2, () => 0.1), noDataValue: 0.1};

export const invalidBlock = {...singleBlock, validity: new Uint32Array(33)};
export const upward = {...flat, settings: {...flat.settings, cameraToEnu: LOOK_UP}};
export const insideTerrain = {...flat, settings: {...flat.settings, eye: [1, 1, -1] as const}};

export const CURVED_RAY_SLOPE = 0.008;
const shallowCosine = 1 / Math.hypot(1, CURVED_RAY_SLOPE);
const shallowSine = CURVED_RAY_SLOPE * shallowCosine;
export const curvedPlane = makeScene(
  129,
  3,
  () => 0,
  {
    earthCurvature: true,
    eye: [0, 500, 100],
    cameraToEnu: [0, -shallowSine, shallowCosine, -1, 0, 0, 0, -shallowCosine, -shallowSine],
    maximumDistance: 130_000
  },
  [1000, 0, 0, 0, 1000, 0]
);
export const fullyRefractedPlane = {
  ...curvedPlane,
  settings: {...curvedPlane.settings, refractionCoefficient: 1}
};
