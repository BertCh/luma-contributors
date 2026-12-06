// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_POSE_RECORD_LAYOUT,
  type GPUPinholeIntrinsics
} from '../../../src/analysis-core/contracts/camera-geometry';

import {createSeededRandom} from '../../utils/wgsl-module-harness';

export const REFERENCE_STATUS = {
  unavailable: 0,
  visible: 1,
  hidden: 2,
  outsideImage: 3,
  predicted: 4,
  invalidInput: 5
} as const;

export const IDENTITY_TRANSFORM = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);

type Image = {
  grid: {width: number; height: number};
  intrinsics: GPUPinholeIntrinsics;
  depth: Float32Array;
  validity?: Uint32Array;
};

type Pixel = [number, number];
type Vector = [number, number, number];

export type CrossViewFixture = {
  first: Image;
  second: Image;
  useSecondDepth: boolean;
  secondDepthPropagatedFraction?: Float32Array;
  queryPixels: Float32Array;
  viewAToViewB: Float32Array;
  relativeDepthTolerance: number;
};

function nearestDepth(
  image: Image,
  [column, row]: Pixel,
  propagatedFraction?: Float32Array
): number | undefined {
  // Float64 addition here preserves the side of float32 half-pixel neighbours.
  const pixelColumn = Math.floor(column + 0.5);
  const pixelRow = Math.floor(row + 0.5);
  if (
    pixelColumn < 0 ||
    pixelColumn >= image.grid.width ||
    pixelRow < 0 ||
    pixelRow >= image.grid.height
  )
    return undefined;
  const index = pixelRow * image.grid.width + pixelColumn;
  if (image.validity?.[index] === 0 || (propagatedFraction && propagatedFraction[index] !== 0)) {
    return undefined;
  }
  const value = image.depth[index];
  return Number.isFinite(value) && value > 0 && value <= 2 ** 60 ? value : undefined;
}

function inside(image: Image, [column, row]: Pixel): boolean {
  return (
    column >= -0.5 &&
    row >= -0.5 &&
    column < image.grid.width - 0.5 &&
    row < image.grid.height - 0.5
  );
}

/** Float64 geometry oracle for accepted camera frames, with the documented output limits. */
export function referenceCrossViewPoint(fixture: CrossViewFixture, pixel: Pixel) {
  const {first, second, useSecondDepth, viewAToViewB, relativeDepthTolerance} = fixture;
  const result = {
    pixel: [NaN, NaN] as Pixel,
    line: [NaN, NaN, NaN] as Vector,
    status: REFERENCE_STATUS.invalidInput as number
  };
  if (!pixel.every(Number.isFinite)) return result;
  if (!inside(first, pixel)) return {...result, status: REFERENCE_STATUS.outsideImage};

  const firstCamera = first.intrinsics;
  const secondCamera = second.intrinsics;
  const rayX = (pixel[0] - firstCamera.cx) / firstCamera.fx;
  const rayY = (pixel[1] - firstCamera.cy) / firstCamera.fy;
  const [
    firstRowX,
    firstRowY,
    firstRowZ,
    translationX,
    secondRowX,
    secondRowY,
    secondRowZ,
    translationY,
    thirdRowX,
    thirdRowY,
    thirdRowZ,
    translationZ
  ] = viewAToViewB;
  const projectHomogeneous = ([cameraX, cameraY, cameraZ]: Vector): Vector => [
    secondCamera.fx * cameraX + secondCamera.cx * cameraZ,
    secondCamera.fy * cameraY + secondCamera.cy * cameraZ,
    cameraZ
  ];
  if (!useSecondDepth) {
    // Join the projected A camera centre to the projected point at infinity along the ray.
    const baseline: Vector = [translationX, translationY, translationZ];
    const direction: Vector = [
      firstRowX * rayX + firstRowY * rayY + firstRowZ,
      secondRowX * rayX + secondRowY * rayY + secondRowZ,
      thirdRowX * rayX + thirdRowY * rayY + thirdRowZ
    ];
    const epipole = projectHomogeneous(baseline);
    const vanishingPoint = projectHomogeneous(direction);
    const horizontal = epipole[1] * vanishingPoint[2] - epipole[2] * vanishingPoint[1];
    const vertical = epipole[2] * vanishingPoint[0] - epipole[0] * vanishingPoint[2];
    const constant = epipole[0] * vanishingPoint[1] - epipole[1] * vanishingPoint[0];
    const norm = Math.hypot(horizontal, vertical);
    // Recover the camera-plane normal from the homogeneous B line. The cross
    // product of the two projected points includes a determinant factor fxB * fyB.
    const {fx, fy, cx, cy} = secondCamera;
    const normalMagnitude = Math.max(
      Math.abs(horizontal / fy),
      Math.abs(vertical / fx),
      Math.abs((constant + cx * horizontal + cy * vertical) / (fx * fy))
    );
    const baselineScale = Math.max(...baseline.map(Math.abs));
    const directionScale = Math.max(...direction.map(Math.abs));
    if (
      baselineScale >= 2 ** -126 &&
      norm > 0 &&
      normalMagnitude / (baselineScale * directionScale) >= 1e-6
    ) {
      result.line = [horizontal / norm, vertical / norm, constant / norm];
    }
  }
  const depth = nearestDepth(first, pixel);
  if (depth === undefined) return {...result, status: REFERENCE_STATUS.unavailable};
  const coordinateX = rayX * depth;
  const coordinateY = rayY * depth;
  const pointB: Vector = [
    firstRowX * coordinateX + firstRowY * coordinateY + firstRowZ * depth + translationX,
    secondRowX * coordinateX + secondRowY * coordinateY + secondRowZ * depth + translationY,
    thirdRowX * coordinateX + thirdRowY * coordinateY + thirdRowZ * depth + translationZ
  ];
  if (pointB[2] <= 0) return {...result, status: REFERENCE_STATUS.outsideImage};
  const identicalCameras =
    viewAToViewB.every((word, index) => word === IDENTITY_TRANSFORM[index]) &&
    firstCamera.fx === secondCamera.fx &&
    firstCamera.fy === secondCamera.fy &&
    firstCamera.cx === secondCamera.cx &&
    firstCamera.cy === secondCamera.cy;
  if (identicalCameras) {
    result.pixel = pixel;
  } else {
    const offsetX = (secondCamera.fx * pointB[0]) / pointB[2];
    const offsetY = (secondCamera.fy * pointB[1]) / pointB[2];
    if (pointB[2] < 2 ** -126 || Math.max(Math.abs(offsetX), Math.abs(offsetY)) > 2 ** 127) {
      return result;
    }
    result.pixel = [Math.fround(offsetX + secondCamera.cx), Math.fround(offsetY + secondCamera.cy)];
    if (!result.pixel.every(Number.isFinite)) {
      result.pixel = [NaN, NaN];
      return result;
    }
  }
  if (!inside(second, result.pixel)) return {...result, status: REFERENCE_STATUS.outsideImage};
  if (!useSecondDepth) return {...result, status: REFERENCE_STATUS.predicted};
  const observedDepth = nearestDepth(second, result.pixel, fixture.secondDepthPropagatedFraction);
  if (observedDepth === undefined) return {...result, status: REFERENCE_STATUS.unavailable};
  const allowedDepth = observedDepth * (1 + relativeDepthTolerance);
  return {
    ...result,
    status: pointB[2] > allowedDepth ? REFERENCE_STATUS.hidden : REFERENCE_STATUS.visible
  };
}

/**
 * Frontoparallel z=2 foreground strip X ∈ [-0.75, 0.25) over a z=4 background.
 * View B camera centre is at world X=-1, with the same vertical optics as A.
 */
export function makeTwoPlaneFixture(): CrossViewFixture {
  const image = (width: number, height: number, cx: number, cameraX: number): Image => ({
    grid: {width, height},
    intrinsics: {fx: 4, fy: 4, cx, cy: 1},
    depth: Float32Array.from({length: width * height}, (_, index) => {
      const foregroundX = cameraX + ((index % width) - cx) / 2;
      return foregroundX >= -0.75 && foregroundX < 0.25 ? 2 : 4;
    }),
    validity: new Uint32Array(width * height).fill(1)
  });
  const first = image(6, 3, 1, 0);
  const second = image(7, 4, 2, -1);
  if (first.validity && second.validity) {
    first.validity[2 * first.grid.width + 3] = 0;
    first.validity[2 * first.grid.width] = 0;
    second.validity[2 * second.grid.width + 6] = 0;
  }
  first.depth[1 * first.grid.width + 3] = Infinity;
  second.depth[1 * second.grid.width + 4] = NaN;
  const queries = Float32Array.of(
    2,
    0, // Background hidden by the nearer strip in B.
    3,
    0, // Same background visible beyond the strip.
    0.25,
    0, // Foreground: preserve fractional x.
    1.5,
    0, // A rounds up to use background; projected between two foreground texels.
    5,
    0, // Projection outside B.
    3,
    2, // Masked A depth.
    4,
    2, // Masked B depth; projected pixel remains known.
    3,
    1, // Infinite A depth.
    2,
    1, // NaN B depth; projected pixel remains known.
    -0.5,
    0, // Leftmost footprint boundary is inside.
    4.5,
    1, // Rightmost footprint boundary in B is outside.
    4.25,
    1, // Inside the last B texel beyond its centre.
    5.5,
    0, // Rightmost footprint boundary in A is outside.
    NaN,
    0, // Invalid query.
    0.5 - 2 ** -25,
    2, // Last float32 below the nearest-texel tie; A depth masked.
    0.5,
    2 // At the tie the next A texel is valid.
  );
  const queryPixels = new Float32Array(2 * 67);
  for (let repeat = 0; repeat < 4; repeat++) {
    queryPixels.set(queries, repeat * queries.length);
  }
  queryPixels.set(
    [
      2.5,
      0, // B at 4.5 rounds to background column 5. Flooring gives hidden at column 4.
      4.25,
      1, // Projects inside the right edge of B at (6.25, 1).
      4,
      2 // Projects to masked B texel (6, 2).
    ],
    2 * 64
  );
  return {
    first,
    second,
    useSecondDepth: true,
    queryPixels,
    viewAToViewB: Float32Array.of(1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0),
    relativeDepthTolerance: 0.75
  };
}

export function makeEpipolarFixture(): CrossViewFixture {
  return {
    first: {
      grid: {width: 5, height: 4},
      intrinsics: {fx: 4, fy: 2, cx: 1, cy: 1},
      depth: new Float32Array(5 * 4).fill(4),
      validity: Uint32Array.from({length: 5 * 4}, (_, index) => Number(index !== 12 && index !== 5))
    },
    second: {
      grid: {width: 6, height: 5},
      intrinsics: {fx: 8, fy: 4, cx: 2, cy: 1},
      depth: new Float32Array(6 * 5)
    },
    useSecondDepth: false,
    queryPixels: Float32Array.of(3, 2, 2, 2, 3, 3, -0.51, 1, -0.25, 1),
    viewAToViewB: Float32Array.of(0, -1, 0, 0.5, 1, 0, 0, 0.25, 0, 0, 1, 1),
    relativeDepthTolerance: 0.02
  };
}

export function makePrincipalPointFixture(): CrossViewFixture {
  const image = (): Image => ({
    grid: {width: 2, height: 1},
    intrinsics: {fx: 1, fy: 1, cx: 0, cy: 0},
    depth: Float32Array.of(2, 2)
  });
  return {
    first: image(),
    second: image(),
    useSecondDepth: true,
    queryPixels: Float32Array.of(0, 0),
    viewAToViewB: IDENTITY_TRANSFORM.slice(),
    relativeDepthTolerance: 0
  };
}

export function makeIdentityDepthEdgeFixture(): CrossViewFixture {
  const fixture = makePrincipalPointFixture();
  fixture.first.intrinsics = {...fixture.first.intrinsics, cx: 1};
  fixture.second.intrinsics = {...fixture.second.intrinsics, cx: 1};
  fixture.first.depth[0] = 4;
  fixture.second.depth[0] = 4;
  fixture.queryPixels = Float32Array.of(0.5 - 2 ** -25, 0, 0.5, 0);
  return fixture;
}

export function makeVerticalTranslationDepthEdgeFixture(): CrossViewFixture {
  const fixture = makeIdentityDepthEdgeFixture();
  fixture.first.depth.fill(1);
  fixture.second.grid.height = 2;
  fixture.second.depth = Float32Array.of(2, 2, 2, 0.5);
  fixture.viewAToViewB[GPU_POSE_RECORD_LAYOUT.translationY] = 1;
  return fixture;
}

export function makeIntegerPixelCentreFixture(): CrossViewFixture {
  const fixture = makePrincipalPointFixture();
  fixture.second.grid.width = 3;
  fixture.second.depth = Float32Array.of(2, 3, 1);
  fixture.second.intrinsics = {fx: 2, fy: 2, cx: 0, cy: 0};
  fixture.viewAToViewB[GPU_POSE_RECORD_LAYOUT.translationX] = 1;
  return fixture;
}

export function makeObservedDepthFixture(): CrossViewFixture {
  const fixture = makePrincipalPointFixture();
  fixture.first.grid.width = 4;
  fixture.second.grid.width = 4;
  fixture.first.depth = Float32Array.of(3, 3, 3, 3);
  fixture.first.validity = Uint32Array.of(1, 1, 1, 1);
  fixture.second.depth = Float32Array.of(2, 2, 2, 2);
  // Fresh observation, filled hole, invalid texel, and a direct splat. Only the first is observed.
  fixture.second.validity = Uint32Array.of(1, 1, 0, 1);
  fixture.secondDepthPropagatedFraction = Float32Array.of(0, 1, 0, 1);
  fixture.queryPixels = Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0);
  return fixture;
}

export function makeEpipoleCutoffFixture(): CrossViewFixture {
  const fixture = makePrincipalPointFixture();
  fixture.useSecondDepth = false;
  fixture.viewAToViewB[GPU_POSE_RECORD_LAYOUT.translationZ] = 1;
  fixture.queryPixels = Float32Array.of(2 ** -22, 0, 2 ** -19, 0);
  return fixture;
}

/** Keep discrete depth lookups away from rounding ties in the randomized geometry. */
export function makeSeededCrossViewFixture(useSecondDepth: boolean): CrossViewFixture {
  const random = createSeededRandom(0x58e921);
  const fixture: CrossViewFixture = {
    first: {
      grid: {width: 8, height: 5},
      intrinsics: {fx: 3.25, fy: 7.5, cx: 2.125, cy: 1.75},
      depth: Float32Array.from({length: 40}, () => 0.5 + 4 * random()),
      validity: new Uint32Array(40).fill(1)
    },
    second: {
      grid: {width: 9, height: 7},
      intrinsics: {fx: 4.75, fy: 2.5, cx: 4.5, cy: 3},
      depth: Float32Array.from({length: 63}, () => 1 + 4 * random())
    },
    useSecondDepth,
    queryPixels: new Float32Array(0),
    viewAToViewB: Float32Array.of(0, -1, 0, 0.125, 1, 0, 0, -0.25, 0, 0, 1, 0.375),
    relativeDepthTolerance: 0
  };
  const pixels: number[] = [];
  while (pixels.length < 48) {
    const pixel: Pixel = [Math.fround(7 * random()), Math.fround(4 * random())];
    const result = referenceCrossViewPoint(fixture, pixel);
    if (
      result.pixel.some(
        value => !Number.isFinite(value) || Math.abs(value - 0.5 - Math.round(value - 0.5)) < 1e-4
      )
    )
      continue;
    pixels.push(...pixel);
  }
  fixture.queryPixels = Float32Array.of(
    ...pixels,
    NaN,
    1,
    Infinity,
    1,
    -0.5,
    0,
    7.5,
    0,
    1,
    0,
    2,
    0,
    3,
    0,
    4,
    0
  );
  fixture.first.depth.set([0, -1, Infinity, NaN]);
  fixture.first.validity![4] = 0;
  return fixture;
}
