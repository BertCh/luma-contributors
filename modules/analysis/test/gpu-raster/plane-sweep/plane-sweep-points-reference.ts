// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PlaneSweepCamera, PlaneSweepScene} from './plane-sweep-depth-reference';

type Point = readonly [number, number, number];

export const REFERENCE_WINDOW = {
  sourceWidth: 19,
  sourceHeight: 23,
  sourcePixelOrigin: [7, 11]
} as const;
export const KNOWN_PLANE_X = 2;
export const REFERENCE_SHEAR = 2 ** -12;
export const MASKED_PIXEL = [2, 2] as const;
export const CHECK_PIXEL = [3, 2] as const;
const FOCAL_COLUMN = 8;
const FOCAL_ROW = 6;
const SKEW = 1.5;
const SOURCE_PRINCIPAL_COLUMN = 9;
const SOURCE_PRINCIPAL_ROW = 12;

export function makeCroppedPointScene(): PlaneSweepScene {
  const width = 8;
  const height = 5;
  const pixelCount = width * height;
  const camera: PlaneSweepCamera = {
    calibration: [
      [FOCAL_COLUMN, SKEW, SOURCE_PRINCIPAL_COLUMN - REFERENCE_WINDOW.sourcePixelOrigin[0]],
      [0, FOCAL_ROW, SOURCE_PRINCIPAL_ROW - REFERENCE_WINDOW.sourcePixelOrigin[1]],
      [0, 0, 1]
    ],
    rotation: [
      [0, -1, REFERENCE_SHEAR],
      [0, 0, -1],
      [1, 0, 0]
    ],
    translation: [1.25, -0.5, 2]
  };
  // On the world plane X=2, camera Z is 4. At that depth a change of ±0.5 in camera X
  // translates the image by ±1 column. The ramp distinguishes those shifts from 2 and 2/3.
  const columnShifts = [0, 1, -1];
  const image = Float32Array.from({length: pixelCount * columnShifts.length}, (_, index) => {
    const localIndex = index % pixelCount;
    const shift = columnShifts[Math.floor(index / pixelCount)];
    return ((localIndex % width) - shift + 2 * Math.floor(localIndex / width) + 1) / 32;
  });
  const mask = new Uint32Array(image.length).fill(1);
  mask[MASKED_PIXEL[1] * width + MASKED_PIXEL[0]] = 0;
  const priorMask = new Uint32Array(pixelCount).fill(1);
  priorMask[CHECK_PIXEL[1] * width + CHECK_PIXEL[0] + 1] = 0;
  return {
    width,
    height,
    cameras: columnShifts.map(shift => ({
      ...camera,
      translation: [1.25 + shift / 2, -0.5, 2] as const
    })),
    image,
    mask,
    prior: new Float32Array(pixelCount).fill(6),
    priorMask,
    depths: [2, 4, 6],
    minimumSupport: 2,
    maximumError: 1 / 256
  };
}

/** Intersect the two forward projection equations with the supplied scene plane X=planeX. */
export function intersectScenePlane(
  sourceColumn: number,
  sourceRow: number,
  planeX: number
): Point {
  // The vertical equation solves for world Z; substitute it into the horizontal equation
  // to solve for world Y. This uses the original calibration and no matrix inverse.
  const depth = planeX + 2;
  const worldZ = (-(sourceRow - SOURCE_PRINCIPAL_ROW) * depth) / FOCAL_ROW - 0.5;
  const worldY =
    1.25 +
    REFERENCE_SHEAR * worldZ -
    ((sourceColumn -
      SOURCE_PRINCIPAL_COLUMN -
      (SKEW / FOCAL_ROW) * (sourceRow - SOURCE_PRINCIPAL_ROW)) *
      depth) /
      FOCAL_COLUMN;
  return [planeX, worldY, worldZ];
}

/** Project a published scene point using the forward pose and the uncropped calibration. */
export function projectToSource([worldX, worldY, worldZ]: Point): Point {
  const cameraX = -worldY + REFERENCE_SHEAR * worldZ + 1.25;
  const cameraY = -worldZ - 0.5;
  const cameraZ = worldX + 2;
  return [
    (FOCAL_COLUMN * cameraX + SKEW * cameraY) / cameraZ + SOURCE_PRINCIPAL_COLUMN,
    (FOCAL_ROW * cameraY) / cameraZ + SOURCE_PRINCIPAL_ROW,
    cameraZ
  ];
}
