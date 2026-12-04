// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Matrix3} from '@math.gl/core/matrix';

type Vector = readonly [number, number, number];
type Matrix = readonly [Vector, Vector, Vector];

export type PlaneSweepCamera = {
  calibration: Matrix;
  rotation: Matrix;
  translation: Vector;
};

export type PlaneSweepScene = {
  width: number;
  height: number;
  cameras: readonly PlaneSweepCamera[];
  image: Float32Array;
  mask?: Uint32Array;
  prior?: Float32Array;
  priorMask?: Uint32Array;
  depths: readonly number[];
  minimumSupport: number;
  maximumError: number;
};

const NO_DEPTH = {depth: NaN, selectedPlane: 0xffffffff, support: 0, ambiguity: NaN, validity: 0};
const IDENTITY: Matrix = [
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1]
];
const NEAR_RIGID_HORIZONTAL_SCALE = 1 + 2 ** -12;

function dot(first: Vector, second: Vector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function rotate(rotation: Matrix, point: Vector): Vector {
  return [dot(rotation[0], point), dot(rotation[1], point), dot(rotation[2], point)];
}

function transpose(rotation: Matrix): Matrix {
  const [first, second, third] = rotation;
  return [
    [first[0], second[0], third[0]],
    [first[1], second[1], third[1]],
    [first[2], second[2], third[2]]
  ];
}

function invertRotation(rotation: Matrix): Matrix {
  const inverse = new Matrix3()
    .setRowMajor(...rotation[0], ...rotation[1], ...rotation[2])
    .invert();
  return [
    [inverse[0], inverse[3], inverse[6]],
    [inverse[1], inverse[4], inverse[7]],
    [inverse[2], inverse[5], inverse[8]]
  ];
}

function subtract(first: Vector, second: Vector): Vector {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function addScaled(first: Vector, second: Vector, scale: number): Vector {
  return [first[0] + second[0] * scale, first[1] + second[1] * scale, first[2] + second[2] * scale];
}

function cameraCenter(camera: PlaneSweepCamera, toWorld: Matrix): Vector {
  return rotate(toWorld, addScaled([0, 0, 0], camera.translation, -1));
}

function cameraRay(camera: PlaneSweepCamera, column: number, row: number): Vector {
  const [[focalX, skew, centerX], [, focalY, centerY]] = camera.calibration;
  const vertical = (row - centerY) / focalY;
  return [(column - centerX - skew * vertical) / focalX, vertical, 1];
}

function projectWorld(
  camera: PlaneSweepCamera,
  point: Vector
): readonly [number, number] | undefined {
  const cameraPoint = addScaled(rotate(camera.rotation, point), camera.translation, 1);
  if (cameraPoint[2] <= 0) return undefined;
  const projected = rotate(camera.calibration, cameraPoint);
  return [projected[0] / projected[2], projected[1] / projected[2]];
}

function readPixel(scene: PlaneSweepScene, viewIndex: number, column: number, row: number): number {
  const index = (viewIndex * scene.height + row) * scene.width + column;
  const value = scene.image[index];
  return scene.mask?.[index] === 0 || !Number.isFinite(value) || value < 0 || value > 1
    ? NaN
    : value;
}

function interpolate(
  scene: PlaneSweepScene,
  viewIndex: number,
  column: number,
  row: number
): number {
  // Apply the documented pixel-center tolerance to independently projected float64 coordinates.
  const snap = (coordinate: number) => {
    const integer = Math.round(coordinate);
    return Math.abs(coordinate - integer) <= Math.max(1, Math.abs(integer)) / 2 ** 21
      ? integer
      : coordinate;
  };
  const snappedColumn = snap(column);
  const snappedRow = snap(row);
  if (
    snappedColumn < 0 ||
    snappedRow < 0 ||
    snappedColumn > scene.width - 1 ||
    snappedRow > scene.height - 1
  )
    return NaN;
  const left = Math.floor(snappedColumn);
  const top = Math.floor(snappedRow);
  let intensity = 0;
  // Accumulate only the positive weights of the tensor-product bilinear basis.
  for (const sampleRow of new Set([top, Math.ceil(snappedRow)])) {
    for (const sampleColumn of new Set([left, Math.ceil(snappedColumn)])) {
      const weight =
        (1 - Math.abs(snappedColumn - sampleColumn)) * (1 - Math.abs(snappedRow - sampleRow));
      intensity += weight * readPixel(scene, viewIndex, sampleColumn, sampleRow);
    }
  }
  return intensity;
}

/** Float64 reference. Each tap goes through world coordinates, and full per-view costs are sorted. */
export function scorePlaneSweepPixel(scene: PlaneSweepScene, column: number, row: number) {
  if (!Number.isFinite(readPixel(scene, 0, column, row))) return NO_DEPTH;
  const [reference, ...sources] = scene.cameras;
  const toWorld = invertRotation(reference.rotation);
  const origin = cameraCenter(reference, toWorld);
  const sourceCenters = sources.map(source =>
    cameraCenter(source, invertRotation(source.rotation))
  );
  const footprint: {direction: Vector; value: number}[] = [];
  for (
    let patchRow = Math.max(0, row - 1);
    patchRow <= Math.min(scene.height - 1, row + 1);
    patchRow++
  ) {
    for (
      let patchColumn = Math.max(0, column - 1);
      patchColumn <= Math.min(scene.width - 1, column + 1);
      patchColumn++
    ) {
      const value = readPixel(scene, 0, patchColumn, patchRow);
      if (Number.isFinite(value)) {
        footprint.push({
          direction: rotate(toWorld, cameraRay(reference, patchColumn, patchRow)),
          value
        });
      }
    }
  }

  const candidates = scene.depths.flatMap((depth, selectedPlane) => {
    const worldPoints = footprint.map(({direction}) => addScaled(origin, direction, depth));
    const costs = sources
      .flatMap((source, sourceIndex) => {
        if (sourceCenters[sourceIndex].every((coordinate, axis) => coordinate === origin[axis]))
          return [];
        const differences = worldPoints.map((point, tap) => {
          const projection = projectWorld(source, point);
          return projection
            ? Math.abs(interpolate(scene, sourceIndex + 1, ...projection) - footprint[tap].value)
            : NaN;
        });
        const cost =
          differences.reduce((sum, difference) => sum + difference, 0) / footprint.length;
        return cost <= scene.maximumError ? [cost] : [];
      })
      .sort((first, second) => first - second);
    if (costs.length < scene.minimumSupport) return [];
    const cost =
      costs.slice(0, scene.minimumSupport).reduce((sum, value) => sum + value, 0) /
      scene.minimumSupport;
    return [{depth, selectedPlane, support: costs.length, cost}];
  });

  const pixelIndex = row * scene.width + column;
  const prior = scene.prior?.[pixelIndex];
  const usablePrior =
    prior !== undefined &&
    Number.isFinite(prior) &&
    scene.priorMask?.[pixelIndex] !== 0 &&
    prior >= scene.depths[0] &&
    prior <= scene.depths[scene.depths.length - 1];
  const priorDistance = (depth: number) => (usablePrior ? Math.abs(depth - prior) : 0);
  candidates.sort(
    (first, second) =>
      first.cost - second.cost ||
      second.support - first.support ||
      priorDistance(first.depth) - priorDistance(second.depth) ||
      first.selectedPlane - second.selectedPlane
  );
  const [best] = candidates;
  if (!best) return NO_DEPTH;
  const runnerUp = candidates.find(
    candidate => Math.abs(candidate.selectedPlane - best.selectedPlane) > 1
  );
  return {
    depth: best.depth,
    selectedPlane: best.selectedPlane,
    support: best.support,
    ambiguity: runnerUp ? 1 - (runnerUp.cost - best.cost) : 0,
    validity: 1
  };
}

export function packPlaneSweepCameras(cameras: readonly PlaneSweepCamera[]) {
  return {
    intrinsics: new Float32Array(cameras.flatMap(camera => camera.calibration.flat())),
    extrinsics: new Float32Array(
      cameras.flatMap(camera =>
        camera.rotation.flatMap((row, index) => [...row, camera.translation[index]])
      )
    )
  };
}

/** Integer shift at depth 2. Other depths produce fractional shifts of independently known size. */
export function makePlaneSweepStrip(): PlaneSweepScene {
  const width = 5;
  const values = [0.125, 0.25, 0.375, 0.5, 0.625];
  const translations: readonly Vector[] = [
    [0, 0, 0],
    [-2, 0, 0],
    [2, 0, 0],
    [-1, 0, 0]
  ];
  return {
    width,
    height: 1,
    cameras: translations.map(translation => ({
      calibration: IDENTITY,
      rotation: IDENTITY,
      translation
    })),
    image: new Float32Array([
      ...values,
      ...values.map(value => value + 0.125),
      ...values.map(value => value - 0.125),
      ...values.map(() => 1)
    ]),
    mask: new Uint32Array(width * 4).fill(1),
    prior: new Float32Array(width).fill(4),
    priorMask: new Uint32Array(width).fill(1),
    depths: [2, 3, 4],
    minimumSupport: 2,
    maximumError: 0.15
  };
}

/** Put a passing but worse source first in camera, image and mask order. */
export function makePlaneSweepStripWithEarlyOccluder(): PlaneSweepScene {
  const scene = makePlaneSweepStrip();
  const order = [0, 3, 1, 2];
  const pixelCount = scene.width * scene.height;
  scene.image.fill(0.5, 3 * pixelCount);
  return {
    ...scene,
    cameras: order.map(viewIndex => scene.cameras[viewIndex]),
    image: new Float32Array(
      order.flatMap(viewIndex =>
        Array.from(scene.image.subarray(viewIndex * pixelCount, (viewIndex + 1) * pixelCount))
      )
    ),
    mask: new Uint32Array(
      order.flatMap(viewIndex =>
        Array.from(scene.mask!.subarray(viewIndex * pixelCount, (viewIndex + 1) * pixelCount))
      )
    )
  };
}

function makeMaskedPair(
  referenceCalibration: Matrix,
  sourceCalibration: Matrix,
  translation: Vector,
  depths: readonly number[],
  referencePixel: readonly [number, number],
  sourcePixels: readonly (readonly [number, number])[]
): PlaneSweepScene {
  const width = 5;
  const height = 5;
  const pixelCount = width * height;
  const mask = new Uint32Array(2 * pixelCount);
  mask[referencePixel[1] * width + referencePixel[0]] = 1;
  for (const [column, row] of sourcePixels) mask[pixelCount + row * width + column] = 1;
  return {
    width,
    height,
    cameras: [
      {calibration: referenceCalibration, rotation: IDENTITY, translation: [0, 0, 0]},
      {calibration: sourceCalibration, rotation: IDENTITY, translation}
    ],
    image: new Float32Array(mask.length).fill(0.5),
    mask,
    depths,
    minimumSupport: 1,
    maximumError: 0
  };
}

export function makePlaneSweepPixelBoundary(
  horizontalTranslation: number,
  sourcePrincipalRow: number,
  column = 1
): PlaneSweepScene {
  return makeMaskedPair(
    [
      [41, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ],
    [
      [41, 0, 0],
      [0, 1, sourcePrincipalRow],
      [0, 0, 1]
    ],
    [horizontalTranslation, 2, 0],
    [1, 2],
    [column, 0],
    [
      [column, 1 + sourcePrincipalRow],
      [column, 2 + sourcePrincipalRow]
    ]
  );
}

/** At depth two, the reference pixel (4, 2) projects to the only enabled source pixel (2, 2). */
export function makePerspectivePlaneSweepPair(): PlaneSweepScene {
  return makeMaskedPair(
    [
      [4, 2, 0],
      [0, 2, 0],
      [0, 0, 1]
    ],
    [
      [8, 0, 0],
      [0, 4, 0],
      [0, 0, 1]
    ],
    [0, 0, 2],
    [1, 2, 3],
    [4, 2],
    [[2, 2]]
  );
}

export function makeExtremePlaneSweepPair(): PlaneSweepScene {
  return makeMaskedPair(IDENTITY, IDENTITY, [0, 0, 8], [2 ** -126, 2 ** -125], [0, 0], [[0, 0]]);
}

export function makeCoincidentPlaneSweepPair(translationDifference: number): PlaneSweepScene {
  const scene = makePlaneSweepPixelBoundary(0, 0);
  const diagonal = Math.fround(Math.SQRT1_2);
  const rotation: Matrix = [
    [diagonal, -diagonal, 0],
    [diagonal, diagonal, 0],
    [0, 0, 1]
  ];
  return {
    ...scene,
    cameras: [
      {...scene.cameras[0], rotation, translation: [1, 0, 0]},
      {...scene.cameras[1], rotation, translation: [1 + translationDifference, 0, 0]}
    ],
    mask: undefined,
    prior: new Float32Array(scene.width * scene.height).fill(2)
  };
}

/** The source and reference both have world center (64, 0, 0). */
export function makeNearRigidCoincidentPlaneSweepPair(): PlaneSweepScene {
  const scene = makeMaskedPair(IDENTITY, IDENTITY, [-64 - 1 / 64, 0, 0], [1, 2], [2, 2], []);
  return {
    ...scene,
    cameras: [
      {...scene.cameras[0], translation: [-64, 0, 0]},
      {
        ...scene.cameras[1],
        rotation: [
          [NEAR_RIGID_HORIZONTAL_SCALE, 0, 0],
          [0, 1, 0],
          [0, 0, 1]
        ]
      }
    ],
    mask: undefined,
    prior: new Float32Array(scene.width * scene.height).fill(2)
  };
}

/** The source's focal scale cancels the inverse reference pose's horizontal scale. */
export function makeNearRigidPlaneSweepRayPair(): PlaneSweepScene {
  const horizontalScale: Matrix = [
    [NEAR_RIGID_HORIZONTAL_SCALE, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ];
  const scene = makeMaskedPair(
    IDENTITY,
    horizontalScale,
    [0, 2, 0],
    [1, 2],
    [1, 0],
    [
      [1, 1],
      [1, 2]
    ]
  );
  return {...scene, cameras: [{...scene.cameras[0], rotation: horizontalScale}, scene.cameras[1]]};
}

/** Render a plane from independent world-space ray/plane intersections, with one foreground occluder. */
export function renderPlaneSweepScene(tilt: number): PlaneSweepScene {
  const width = 17;
  const height = 17;
  const calibration: Matrix = [
    [8, 0, 8],
    [0, 8, 8],
    [0, 0, 1]
  ];
  const referenceRotation: Matrix = [
    [0, 1, 0],
    [-1, 0, 0],
    [0, 0, 1]
  ];
  const cameras: readonly PlaneSweepCamera[] = [
    {calibration, rotation: referenceRotation, translation: [1, 2, 0]},
    {calibration, rotation: referenceRotation, translation: [0, 2, 0]},
    {
      calibration: [
        [8, 0.5, 8],
        [0, 8, 8],
        [0, 0, 1]
      ],
      rotation: IDENTITY,
      translation: [-2, 2, 0]
    },
    {calibration, rotation: referenceRotation, translation: [1, 1, 0]}
  ];
  const pixelCount = width * height;
  const image = new Float32Array(cameras.length * pixelCount);
  const mask = new Uint32Array(image.length).fill(3);
  const reference = cameras[0];
  // The plane equation is defined in reference coordinates, so its normal pulls back by Rᵀ.
  const planeNormal = rotate(transpose(reference.rotation), [tilt, 0, 1]);
  const planePoint = addScaled(
    cameraCenter(reference, invertRotation(reference.rotation)),
    [0, 0, 1],
    4
  );
  cameras.forEach((camera, viewIndex) => {
    const toWorld = invertRotation(camera.rotation);
    const origin = cameraCenter(camera, toWorld);
    for (let row = 0; row < height; row++) {
      for (let column = 0; column < width; column++) {
        const direction = rotate(toWorld, cameraRay(camera, column, row));
        const distance =
          dot(planeNormal, subtract(planePoint, origin)) / dot(planeNormal, direction);
        const point = addScaled(origin, direction, distance);
        const [referenceColumn, referenceRow] = projectWorld(reference, point)!;
        const intensity = 0.125 + referenceColumn / 64 + referenceRow / 128;
        // The fourth view's foreground fills the image and is not masked out.
        image[viewIndex * pixelCount + row * width + column] = viewIndex === 3 ? 1 : intensity;
      }
    }
  });
  mask[4 * width + 8] = 0;
  return {
    width,
    height,
    cameras,
    image,
    mask,
    prior: new Float32Array(pixelCount).fill(6),
    priorMask: new Uint32Array(pixelCount).fill(1),
    depths: [2, 3, 4, 5, 6],
    minimumSupport: 2,
    maximumError: 0.1
  };
}
