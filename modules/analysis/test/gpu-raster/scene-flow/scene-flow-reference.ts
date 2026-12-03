// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatPerspectiveCamera} from '../../../src/splat-analysis/operations/splat-camera';

type Vector3 = readonly [number, number, number];
type ReferenceCamera = {
  origin: Vector3;
  axes: readonly [Vector3, Vector3, Vector3];
  focalLength: readonly [number, number];
  principalPoint: readonly [number, number];
  near: number;
  far: number;
};

export type SceneFlowFixture = {
  grid: {width: number; height: number};
  firstCamera: ReferenceCamera;
  secondCamera: ReferenceCamera;
  /** Optional supplied pose before orthonormalization of the ideal camera axes. */
  secondViewMatrix?: GPUSplatPerspectiveCamera['viewMatrix'];
  firstDepth: Float32Array;
  secondDepth: Float32Array;
  firstValidity?: Uint32Array;
  secondValidity?: Uint32Array;
  horizontal: Float32Array;
  vertical: Float32Array;
  mask?: Uint32Array;
  maximumDepthDifference?: number;
};

const IDENTITY_AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]] as const;
const CAMERA: ReferenceCamera = {
  origin: [0, 0, 0],
  axes: IDENTITY_AXES,
  focalLength: [2, 4],
  principalPoint: [1.5, 0.5],
  near: 0.5,
  far: 16
};

/** Encodes the test's known scene-space camera axes and origin as a scene-to-camera pose. */
export function encodeSceneFlowCamera(camera: ReferenceCamera): GPUSplatPerspectiveCamera {
  const dotOrigin = (axis: Vector3) =>
    -(axis[0] * camera.origin[0] + axis[1] * camera.origin[1] + axis[2] * camera.origin[2]);
  const [right, down, forward] = camera.axes;
  return {
    kind: 'perspective',
    viewMatrix: [
      right[0], down[0], forward[0], 0,
      right[1], down[1], forward[1], 0,
      right[2], down[2], forward[2], 0,
      dotOrigin(right), dotOrigin(down), dotOrigin(forward), 1
    ],
    focalLength: camera.focalLength,
    principalPoint: camera.principalPoint,
    near: camera.near,
    far: camera.far
  };
}

/** Rigid plane motion of (+0.75, +0.5, 0) with a large common origin and moving camera. */
export function createTranslatingPlane(): SceneFlowFixture {
  const firstCamera: ReferenceCamera = {
    ...CAMERA,
    origin: [2 ** 30, -(2 ** 29), 2 ** 28],
    focalLength: [4, 2]
  };
  const secondCamera: ReferenceCamera = {
    ...firstCamera,
    origin: [firstCamera.origin[0] + 0.25, firstCamera.origin[1] - 0.5, firstCamera.origin[2]]
  };
  return {
    grid: {width: 4, height: 3},
    firstCamera,
    secondCamera,
    firstDepth: new Float32Array(12).fill(4),
    secondDepth: new Float32Array(12).fill(4),
    horizontal: new Float32Array(12).fill(0.5),
    vertical: new Float32Array(12).fill(0.5)
  };
}

/** The single foreground point moves from column 1 to 3 and occludes the static background. */
export function createMovingForeground(): SceneFlowFixture {
  const horizontal = Float32Array.of(0, 2, 0, 0, 0, 0, 0, 0, 0, 0);
  // Distinct NaN payload and negative zero exercise preservation of caller input words.
  const horizontalWords = new Uint32Array(horizontal.buffer);
  horizontalWords[4] = 0x80000000;
  horizontalWords[9] = 0x7fc000a5;
  const firstDepth = Float32Array.of(8, 2, 8, 8, 8, 8, 8, 8, 8, NaN);
  new Uint32Array(firstDepth.buffer)[9] = 0x7fc01234;
  return {
    grid: {width: 5, height: 2},
    firstCamera: CAMERA,
    secondCamera: CAMERA,
    firstDepth,
    secondDepth: Float32Array.of(8, 8, 8, 4, 8, 8, 8, 8, 8, 8),
    firstValidity: new Uint32Array(10).fill(1),
    secondValidity: new Uint32Array(10).fill(1),
    horizontal,
    vertical: new Float32Array(10),
    mask: Uint32Array.of(1, 5, 1, 0, 1, 1, 1, 1, 1, 1)
  };
}

/** Mixed axial depths, missing samples, a depth edge and final-centre sampling. */
export function createDepthEdges(): SceneFlowFixture {
  const secondDepth = Float32Array.of(2, 4, 8, 4, 2, 4, NaN, 4, 2, 4, 8, 4);
  new Uint32Array(secondDepth.buffer)[6] = 0x7fc03210;
  return {
    grid: {width: 4, height: 3},
    firstCamera: CAMERA,
    secondCamera: CAMERA,
    firstDepth: Float32Array.of(2, 4, 4, 4, 4, 0, 4, 4, Infinity, 17, 8, 4),
    secondDepth,
    firstValidity: Uint32Array.of(1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 2),
    secondValidity: Uint32Array.of(1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 3),
    horizontal: Float32Array.of(0.5, 0, 0.5, 0, 0, 0, 0, Infinity, 0, 0, 0, 0),
    vertical: Float32Array.of(0, 0.5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0),
    maximumDepthDifference: 2
  };
}

/** Four distinct tap positions have different depths at the subpixel destination. */
export function createFourTapDepth(): SceneFlowFixture {
  return {
    grid: {width: 2, height: 2},
    firstCamera: CAMERA,
    secondCamera: CAMERA,
    firstDepth: Float32Array.of(2, 4, 8, 16),
    secondDepth: Float32Array.of(2, 4, 8, 16),
    horizontal: Float32Array.of(0.25, 0, 0, 0),
    vertical: Float32Array.of(0.75, 0, 0, 0)
  };
}

/** Small signed flows at large indices still have nonzero subpixel weights. */
export function createSmallSubpixelFlows(): SceneFlowFixture {
  const width = 4096;
  const camera: ReferenceCamera = {...CAMERA, principalPoint: [4092.5, 0.5]};
  const horizontal = new Float32Array(width);
  const step = 2 ** -14;
  horizontal[0] = -step;
  horizontal[4090] = -step;
  horizontal[4091] = -step;
  horizontal[4092] = step;
  horizontal[4093] = step;
  horizontal[4095] = step;
  const secondValidity = new Uint32Array(width).fill(1);
  secondValidity[4089] = 0;
  secondValidity[4094] = 0;
  return {
    grid: {width, height: 1},
    firstCamera: camera,
    secondCamera: camera,
    firstDepth: new Float32Array(width).fill(4),
    secondDepth: new Float32Array(width).fill(4),
    secondValidity,
    horizontal,
    vertical: new Float32Array(width)
  };
}

/** Off-centre endpoint coordinates round away these flows if evaluated directly in float32. */
export function createOffCentreSubpixelFlows(): SceneFlowFixture {
  const width = 1026;
  const depth = 512;
  const camera: ReferenceCamera = {
    ...CAMERA,
    focalLength: [512, 512],
    principalPoint: [0.5, 0.5],
    far: depth
  };
  const horizontal = new Float32Array(width);
  horizontal[1024] = 2 ** -15;
  horizontal[1025] = -(2 ** -15);
  return {
    grid: {width, height: 1},
    firstCamera: camera,
    secondCamera: camera,
    firstDepth: new Float32Array(width).fill(depth),
    secondDepth: new Float32Array(width).fill(depth),
    horizontal,
    vertical: new Float32Array(width)
  };
}

/** Nonfinite flow is the only loss of correspondence evidence at the first three pixels. */
export function createNonfiniteFlows(): SceneFlowFixture {
  return {
    grid: {width: 4, height: 1},
    firstCamera: CAMERA,
    secondCamera: CAMERA,
    firstDepth: new Float32Array(4).fill(4),
    secondDepth: new Float32Array(4).fill(4),
    firstValidity: new Uint32Array(4).fill(1),
    secondValidity: new Uint32Array(4).fill(1),
    mask: new Uint32Array(4).fill(1),
    horizontal: Float32Array.of(NaN, 0, Infinity, 0),
    vertical: Float32Array.of(0, NaN, 0, 0)
  };
}

/** An almost rigid input pose and its orthonormalized basis describe the same camera centre. */
export function createCorrectedCommonCentre(): SceneFlowFixture & {
  secondViewMatrix: GPUSplatPerspectiveCamera['viewMatrix'];
} {
  const camera: ReferenceCamera = {...CAMERA, origin: [100000, 0, 0]};
  return {
    grid: {width: 3, height: 1},
    firstCamera: camera,
    secondCamera: camera,
    secondViewMatrix: [
      1.00001, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      -100001, 0, 0, 1
    ],
    firstDepth: new Float32Array(3).fill(4),
    secondDepth: new Float32Array(3).fill(4),
    horizontal: new Float32Array(3),
    vertical: new Float32Array(3)
  };
}

/** The second pixel's lateral endpoint is 2^200 even though the vector difference is zero. */
export function createExtremeSceneRay(): SceneFlowFixture {
  const depth = 2 ** 100;
  const camera: ReferenceCamera = {
    ...CAMERA,
    focalLength: [2 ** -100, 4],
    principalPoint: [0.5, 0.5],
    far: depth
  };
  return {
    grid: {width: 2, height: 1},
    firstCamera: camera,
    secondCamera: camera,
    firstDepth: Float32Array.of(depth, depth),
    secondDepth: Float32Array.of(depth, depth),
    horizontal: new Float32Array(2),
    vertical: new Float32Array(2)
  };
}

/** The second camera rotates about its optical axis and changes focal length and principal point. */
export function createRotatingCamera(): SceneFlowFixture {
  const firstCamera: ReferenceCamera = {
    ...CAMERA,
    origin: [8, -4, 1],
    focalLength: [2, 2],
    principalPoint: [2.5, 1.5]
  };
  const secondCamera: ReferenceCamera = {
    ...firstCamera,
    axes: [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    focalLength: [4, 2],
    principalPoint: [2.5, 0.5]
  };
  // A stationary point projects to (2 * row, 2 - column). The centre point also moves
  // half a destination column to the right, corresponding to +0.5 metres in scene Y.
  const horizontal = Float32Array.from({length: 15}, (_, pixel) =>
    2 * Math.floor(pixel / 5) - (pixel % 5) + (pixel === 7 ? 0.5 : 0)
  );
  const vertical = Float32Array.from({length: 15}, (_, pixel) =>
    2 - (pixel % 5) - Math.floor(pixel / 5)
  );
  return {
    grid: {width: 5, height: 3},
    firstCamera,
    secondCamera,
    firstDepth: new Float32Array(15).fill(4),
    secondDepth: new Float32Array(15).fill(4),
    horizontal,
    vertical
  };
}

function isDepthUsable(depth: number, camera: ReferenceCamera): boolean {
  return Number.isFinite(depth) && depth >= camera.near && depth <= camera.far;
}

function getWorldPoint(camera: ReferenceCamera, column: number, row: number, depth: number) {
  const cameraPoint = [
    depth * ((column + 0.5 - camera.principalPoint[0]) / camera.focalLength[0]),
    depth * ((row + 0.5 - camera.principalPoint[1]) / camera.focalLength[1]),
    depth
  ];
  return camera.origin.map((origin, component) =>
    camera.axes.reduce((position, axis, index) => position + axis[component] * cameraPoint[index], origin)
  );
}

function interpolateInverseDepth(scene: SceneFlowFixture, column: number, row: number): number {
  const {width, height} = scene.grid;
  if (!Number.isFinite(column) || !Number.isFinite(row) ||
      column < 0 || row < 0 || column > width - 1 || row > height - 1) {
    return NaN;
  }
  // Evaluate separable tent weights with the unique surrounding centres, in float64.
  const columns = new Set([Math.floor(column), Math.ceil(column)]);
  const rows = new Set([Math.floor(row), Math.ceil(row)]);
  const depths: number[] = [];
  let inverseDepth = 0;
  for (const tapRow of rows) {
    for (const tapColumn of columns) {
      const pixel = width * tapRow + tapColumn;
      const value = scene.secondDepth[pixel];
      if (scene.secondValidity?.[pixel] === 0 || !isDepthUsable(value, scene.secondCamera)) return NaN;
      depths.push(value);
      inverseDepth += (1 - Math.abs(column - tapColumn)) * (1 - Math.abs(row - tapRow)) / value;
    }
  }
  if (Math.max(...depths) - Math.min(...depths) > (scene.maximumDepthDifference ?? Infinity)) return NaN;
  return inverseDepth ** -1;
}

/** Double-precision oracle using world points and tent-weighted inverse depth. */
export function computeSceneFlowReference(scene: SceneFlowFixture, inputComplete = 1) {
  const {width, height} = scene.grid;
  const displacement = new Array<number>(width * height * 3).fill(NaN);
  const validity = new Array<number>(width * height).fill(0);
  const complete = Number(inputComplete === 1);
  if (complete) {
    for (let pixel = 0; pixel < validity.length; pixel++) {
      const sourceDepth = scene.firstDepth[pixel];
      if (scene.mask?.[pixel] === 0 || scene.firstValidity?.[pixel] === 0 ||
          !isDepthUsable(sourceDepth, scene.firstCamera)) continue;
      const column = pixel % width;
      const row = Math.floor(pixel / width);
      const nextColumn = column + scene.horizontal[pixel];
      const nextRow = row + scene.vertical[pixel];
      const nextDepth = interpolateInverseDepth(scene, nextColumn, nextRow);
      if (!Number.isFinite(nextDepth)) continue;
      const firstPoint = getWorldPoint(scene.firstCamera, column, row, sourceDepth);
      const secondPoint = getWorldPoint(scene.secondCamera, nextColumn, nextRow, nextDepth);
      for (let component = 0; component < 3; component++) {
        displacement[3 * pixel + component] = secondPoint[component] - firstPoint[component];
      }
      validity[pixel] = 1;
    }
  }
  return {displacement, validity, complete, approximation: complete};
}
