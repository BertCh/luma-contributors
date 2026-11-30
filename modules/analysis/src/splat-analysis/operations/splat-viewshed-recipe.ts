// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatLookAtCamera,
  validateSplatCamera,
  type GPUSplatPerspectiveCamera
} from './splat-camera';

type Vector3 = readonly [number, number, number];

// Leaves several float32 steps at the positive image edge, even after camera packing.
const SEAM_FOCAL_LENGTH_FACTOR = 1 - 2 ** -20;

const FACES: readonly {direction: Vector3; up: Vector3}[] = [
  {direction: [1, 0, 0], up: [0, 0, 1]},
  {direction: [-1, 0, 0], up: [0, 0, 1]},
  {direction: [0, 1, 0], up: [0, 0, 1]},
  {direction: [0, -1, 0], up: [0, 0, 1]},
  {direction: [0, 0, 1], up: [0, 1, 0]},
  {direction: [0, 0, -1], up: [0, -1, 0]}
];

/** Common square dimensions and depth range for the six viewshed cube faces. */
export type SplatCubeFaceCameraOptions = {
  /** Width and height in pixels for each face. */
  width: number;
  /** Near clip depth in scene units, strictly positive. */
  near: number;
  /** Far clip depth in scene units, greater than near. */
  far: number;
  /** Widen the faces slightly so exact edge and corner directions lie inside the image. */
  overlapSeams?: boolean;
};

/**
 * Returns six square perspective cameras with a nominal 90-degree field of view on each axis.
 * Face order is +X, -X, +Y, -Y, +Z, -Z. Up is +Z for the first four, +Y for +Z,
 * and -Y for -Z. For a first-in-frame merge, pass `overlapSeams: true` so a direction
 * on a cube edge or corner falls inside at least one half-open image. Render one frame
 * and query one viewshed per face. For each target merge the first applicable face in
 * that order, retaining any candidate loss. The default preserves exact 90-degree faces.
 */
export function getSplatCubeFaceCameras(
  eye: Vector3,
  options: SplatCubeFaceCameraOptions
): readonly GPUSplatPerspectiveCamera[] {
  return FACES.map(({direction, up}) => {
    const camera = getSplatLookAtCamera({
      ...options,
      height: options.width,
      eye: [0, 0, 0],
      target: direction,
      up,
      verticalFieldOfViewDegrees: 90
    });
    // Derive each orientation at the origin so a unit direction survives large eye translations.
    const viewMatrix = [...camera.viewMatrix];
    for (let axis = 0; axis < 3; axis++) {
      viewMatrix[12 + axis] = -(
        viewMatrix[axis] * eye[0] +
        viewMatrix[4 + axis] * eye[1] +
        viewMatrix[8 + axis] * eye[2]
      );
    }
    const faceFocalLength = camera.focalLength[0] * SEAM_FOCAL_LENGTH_FACTOR;
    const face = {
      ...camera,
      viewMatrix,
      focalLength: options.overlapSeams
        ? ([faceFocalLength, faceFocalLength] as const)
        : camera.focalLength
    };
    validateSplatCamera('get-splat-cube-face-cameras', face);
    return face;
  });
}
