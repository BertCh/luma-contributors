// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatPerspectiveCameraFromCalibration,
  getSplatNadirCamera
} from '../../../src/splat-analysis/operations/splat-camera';
import type {
  SemanticVoxelTestCamera,
  SemanticVoxelTestFrame,
  SemanticVoxelTestGrid
} from './semantic-voxel-fusion-oracle';

export const PLANE_GRID: SemanticVoxelTestGrid = {
  dimensions: [3, 2, 4],
  origin: [-1.5, -1, 0],
  voxelSize: 1,
  featureCount: 2
};

function createPlaneCamera(translation: number): SemanticVoxelTestCamera {
  return getGPUSplatPerspectiveCameraFromCalibration(
    [2, 0, 1.5, 0, 2, 0.5, 0, 0, 1],
    [1, 0, 0, translation, 0, 1, 0, 0, 0, 0, 1, 0],
    {near: 0.5, far: 4}
  );
}

export function createPlaneFrames(): SemanticVoxelTestFrame[] {
  const common = {
    width: 4,
    height: 2,
    camera: createPlaneCamera(0),
    inputComplete: 1
  };
  return [
    {
      ...common,
      reset: true,
      depth: new Float32Array(8).fill(3),
      mask: new Uint32Array([0, 1, 0, 0, 0, 0, 0, 0]),
      values: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
      pixelWeights: new Float32Array(8).fill(5)
    },
    {
      ...common,
      depth: new Float32Array(8).fill(2),
      values: new Float32Array([1, 0, 0.75, 0.25, 0, 1, 0.5, 0.5, 1, 0, 0.75, 0.25, 0, 1, 0.5, 0.5])
    },
    {
      ...common,
      camera: createPlaneCamera(-1),
      depth: new Float32Array(8).fill(2),
      values: new Float32Array([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0]),
      mask: new Uint32Array([1, 1, 1, 1, 0, 1, 1, 1]),
      pixelWeights: new Float32Array([3, 2, 20, 20, 9, 2, 20, 20])
    }
  ];
}

export const COLLISION_GRID: SemanticVoxelTestGrid = {
  dimensions: [2, 1, 1],
  origin: [0, 0, 0],
  voxelSize: 1,
  featureCount: 3
};

export function createCollisionFrame(): SemanticVoxelTestFrame {
  return {
    width: 4,
    height: 2,
    camera: {
      kind: 'orthographic',
      // Camera x = 1 - world y, camera y = world x - 0.25.
      viewMatrix: [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 1, -0.25, 0, 1],
      principalPoint: [0, 0.5],
      pixelSize: [0.25, 1],
      near: -1,
      far: 1
    },
    depth: new Float32Array([0.5, 0.5, 0.5, 0.5, 0.5, NaN, 2, 0.5]),
    depthValidity: new Uint32Array([1, 1, 1, 1, 1, 0, 1, 1]),
    mask: new Uint32Array([1, 1, 1, 1, 1, 1, 1, 0]),
    pixelWeights: new Float32Array([1, 3, 1, 0, 0.3, 1, 1, 1]),
    values: new Float32Array([
      2,
      -4,
      1,
      -2,
      4,
      -1,
      2,
      NaN,
      7,
      NaN,
      NaN,
      NaN,
      -0,
      2 ** -149,
      -3.123,
      50,
      50,
      50,
      70,
      70,
      70,
      90,
      90,
      90
    ]),
    occupancy: new Uint32Array([0xa5a5a5a7]),
    occupancyComplete: 1,
    inputComplete: 1,
    reset: true
  };
}

export const CLIP_GRID: SemanticVoxelTestGrid = {
  dimensions: [1, 1, 4],
  origin: [-0.25, -0.25, 0],
  voxelSize: 1,
  featureCount: 1
};

export function createCentralFrame(
  depth: number,
  feature: number,
  weight = 1
): SemanticVoxelTestFrame {
  return {
    width: 1,
    height: 1,
    camera: {
      kind: 'perspective',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      principalPoint: [0.5, 0.5],
      focalLength: [4, 4],
      near: 1,
      far: 2
    },
    depth: Float32Array.of(depth),
    values: Float32Array.of(feature),
    pixelWeights: Float32Array.of(weight)
  };
}

export const ENCODED_FACE_GRID: SemanticVoxelTestGrid = {
  ...CLIP_GRID,
  dimensions: [1, 1, 2],
  origin: [0, 0, 0],
  voxelSize: 0.7
};

export function createEncodedFaceFrame(): SemanticVoxelTestFrame {
  const frame = createCentralFrame(0.7, 6);
  return {...frame, camera: {...frame.camera, near: 0.25}, reset: true};
}

export function createCancellationFrame(): SemanticVoxelTestFrame {
  const frame = createCentralFrame(1, 0);
  return {
    ...frame,
    width: 2,
    camera: {...frame.camera, principalPoint: [1, 0.5]},
    depth: Float32Array.of(1, 1),
    values: Float32Array.of(4097, -4096),
    pixelWeights: Float32Array.of(4097, 4098),
    reset: true
  };
}

export const NADIR_GRID: SemanticVoxelTestGrid = {
  ...CLIP_GRID,
  dimensions: [1, 1, 3],
  origin: [0, 0, 2 ** -23]
};

export function createNadirEndpointFrames(): SemanticVoxelTestFrame[] {
  return [4, 3].map(topElevation => {
    const camera = getSplatNadirCamera(
      {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1},
      {topElevation, bottomElevation: 1 + 2 ** -23}
    );
    return {...createCentralFrame(camera.far, topElevation), camera, reset: true};
  });
}
