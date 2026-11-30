// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUSplatTransformSettings} from './gpu-splat-transform';
import {getSplatTransformUnitQuaternion} from './gpu-splat-transform-validity';
import {getSplatRotationMatrixValues} from './splat-covariance-wgsl';

const IDENTIFIER = 'splat-registration';
const SIMILARITY_TOLERANCE = 1e-5;
// ICP accepts Gram-matrix errors below 1e-4. Leave room for float32 rotation updates.
const ICP_RIGID_GRAM_TOLERANCE = 1.25e-4;

type Quaternion = GPUSplatTransformSettings['rotation'];
type Vector = GPUSplatTransformSettings['translation'];

function dot(first: Vector, second: Vector): number {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function rotateVector(rotation: Quaternion, vector: Vector): Vector {
  const [
    firstFirst,
    firstSecond,
    firstThird,
    secondFirst,
    secondSecond,
    secondThird,
    thirdFirst,
    thirdSecond,
    thirdThird
  ] = getSplatRotationMatrixValues(rotation);
  return [
    dot([firstFirst, firstSecond, firstThird], vector),
    dot([secondFirst, secondSecond, secondThird], vector),
    dot([thirdFirst, thirdSecond, thirdThird], vector)
  ];
}

function scaleVector(vector: Vector, scale: number): Vector {
  return [scale * vector[0], scale * vector[1], scale * vector[2]];
}

function rotateAndScaleVector(rotation: Quaternion, vector: Vector, scale: number): Vector {
  // Apply a shrinking scale before rotation to keep near-limit inputs in range.
  return scale < 1
    ? rotateVector(rotation, scaleVector(vector, scale))
    : scaleVector(rotateVector(rotation, vector), scale);
}

function addVectors(first: Vector, second: Vector): Vector {
  return [first[0] + second[0], first[1] + second[1], first[2] + second[2]];
}

function getComposedTranslation(
  first: Vector,
  second: Vector,
  rotation: Quaternion,
  scale: number
): Vector {
  const translation = addVectors(rotateAndScaleVector(rotation, first, scale), second);
  if (translation.every(Number.isFinite)) {
    return translation;
  }
  // If cancellation can give a finite result, the rotated, scaled offset is at most
  // twice the float64 limit. Use quarter units to allow both the rotation and the add.
  // Quarter the scale instead of a small vector to preserve its low bits.
  const quarterOffset =
    Math.max(...first.map(Math.abs)) > Number.MAX_VALUE / 4
      ? rotateAndScaleVector(rotation, scaleVector(first, 0.25), scale)
      : rotateAndScaleVector(rotation, first, scale * 0.25);
  const quarterTranslation = addVectors(quarterOffset, scaleVector(second, 0.25));
  return [
    Number.isFinite(translation[0]) ? translation[0] : 4 * quarterTranslation[0],
    Number.isFinite(translation[1]) ? translation[1] : 4 * quarterTranslation[1],
    Number.isFinite(translation[2]) ? translation[2] : 4 * quarterTranslation[2]
  ];
}

function getUnitRotation(rotation: Quaternion, name: string): Quaternion {
  const [scalar, first, second, third] = getSplatTransformUnitQuaternion(
    IDENTIFIER,
    name,
    rotation
  );
  return [scalar, first, second, third];
}

function validateSimilarity(similarity: GPUSplatTransformSettings, name: string): Quaternion {
  validateRequirement(IDENTIFIER, similarity != null, `${name} must be given`);
  validateRequirement(
    IDENTIFIER,
    Number.isFinite(similarity.scale) && similarity.scale > 0,
    `${name}.scale must be finite and positive`
  );
  const translation = similarity.translation;
  validateRequirement(
    IDENTIFIER,
    translation?.length === 3 && Array.from(translation).every(Number.isFinite),
    `${name}.translation must have three finite components`
  );
  return getUnitRotation(similarity.rotation, `${name}.rotation`);
}

function getRotationFromColumns(first: Vector, second: Vector, third: Vector): Quaternion {
  const trace = first[0] + second[1] + third[2];
  // Choose a well-conditioned divisor near identity and at half turns.
  if (trace > 0) {
    const divisor = 2 * Math.sqrt(1 + trace);
    return [
      divisor / 4,
      (second[2] - third[1]) / divisor,
      (third[0] - first[2]) / divisor,
      (first[1] - second[0]) / divisor
    ];
  }
  if (first[0] >= second[1] && first[0] >= third[2]) {
    const divisor = 2 * Math.sqrt(1 + first[0] - second[1] - third[2]);
    return [
      (second[2] - third[1]) / divisor,
      divisor / 4,
      (second[0] + first[1]) / divisor,
      (third[0] + first[2]) / divisor
    ];
  }
  if (second[1] >= third[2]) {
    const divisor = 2 * Math.sqrt(1 + second[1] - first[0] - third[2]);
    return [
      (third[0] - first[2]) / divisor,
      (second[0] + first[1]) / divisor,
      divisor / 4,
      (third[1] + second[2]) / divisor
    ];
  }
  const divisor = 2 * Math.sqrt(1 + third[2] - first[0] - second[1]);
  return [
    (first[1] - second[0]) / divisor,
    (third[0] + first[2]) / divisor,
    (third[1] + second[2]) / divisor,
    divisor / 4
  ];
}

function readAffineMatrix(matrix: ArrayLike<number>): number[] {
  const finiteMessage = 'matrix must have 16 finite column-major components';
  validateRequirement(IDENTIFIER, matrix?.length === 16, finiteMessage);
  const values = Array.from({length: 16}, (_, index) => matrix[index]);
  validateRequirement(IDENTIFIER, values.every(Number.isFinite), finiteMessage);
  validateRequirement(
    IDENTIFIER,
    values[3] === 0 && values[7] === 0 && values[11] === 0 && values[15] === 1,
    'matrix must have affine last row [0, 0, 0, 1]'
  );
  return values;
}

function validateRotationHandedness(first: Vector, second: Vector, third: Vector): void {
  const determinant = dot(first, [
    second[1] * third[2] - second[2] * third[1],
    second[2] * third[0] - second[0] * third[2],
    second[0] * third[1] - second[1] * third[0]
  ]);
  validateRequirement(IDENTIFIER, determinant > 0, 'matrix has a reflection');
}

/**
 * Decomposes a column-major 4×4 affine matrix into `p′ = scale * R * p + translation`.
 * The last row must be [0, 0, 0, 1].
 * Relative column-length differences and absolute dot products of unit columns must be at most
 * 1e-5, to admit float32 rotation drift. Shear, non-uniform or zero scale, and reflections are
 * rejected. The result uses the mean column length and a unit quaternion in [w, x, y, z] order.
 * This reads host values and computes in float64. Use {@link getSplatSimilarityFromICPMatrix}
 * for a rigid solver result, and `getGPUSplatTransformParameterValues` to encode for the GPU.
 */
export function getSplatSimilarityFromMatrix(matrix: ArrayLike<number>): GPUSplatTransformSettings {
  const values = readAffineMatrix(matrix);
  const matrixColumns = [0, 1, 2, 4, 5, 6, 8, 9, 10];
  const largest = Math.max(...matrixColumns.map(index => Math.abs(values[index])));
  validateRequirement(IDENTIFIER, largest > 0, 'matrix scale must be positive');
  const first: Vector = [values[0] / largest, values[1] / largest, values[2] / largest];
  const second: Vector = [values[4] / largest, values[5] / largest, values[6] / largest];
  const third: Vector = [values[8] / largest, values[9] / largest, values[10] / largest];
  const firstLength = Math.hypot(...first);
  const secondLength = Math.hypot(...second);
  const thirdLength = Math.hypot(...third);
  const minimumLength = Math.min(firstLength, secondLength, thirdLength);
  validateRequirement(IDENTIFIER, minimumLength > 0, 'matrix scale must be positive on every axis');
  const firstUnit: Vector = [
    first[0] / firstLength,
    first[1] / firstLength,
    first[2] / firstLength
  ];
  const secondUnit: Vector = [
    second[0] / secondLength,
    second[1] / secondLength,
    second[2] / secondLength
  ];
  const thirdUnit: Vector = [
    third[0] / thirdLength,
    third[1] / thirdLength,
    third[2] / thirdLength
  ];
  validateRequirement(
    IDENTIFIER,
    Math.max(
      Math.abs(dot(firstUnit, secondUnit)),
      Math.abs(dot(firstUnit, thirdUnit)),
      Math.abs(dot(secondUnit, thirdUnit))
    ) <= SIMILARITY_TOLERANCE,
    `matrix has shear (unit-column dot product tolerance ${SIMILARITY_TOLERANCE})`
  );
  validateRotationHandedness(firstUnit, secondUnit, thirdUnit);
  const maximumLength = Math.max(firstLength, secondLength, thirdLength);
  validateRequirement(
    IDENTIFIER,
    maximumLength - minimumLength <= SIMILARITY_TOLERANCE * maximumLength,
    `matrix has non-uniform scale (relative tolerance ${SIMILARITY_TOLERANCE})`
  );
  const scale = largest * ((firstLength + secondLength + thirdLength) / 3);
  validateRequirement(IDENTIFIER, Number.isFinite(scale), 'matrix scale must be finite');
  return {
    rotation: getUnitRotation(
      getRotationFromColumns(firstUnit, secondUnit, thirdUnit),
      'matrix rotation'
    ),
    scale,
    translation: [values[12], values[13], values[14]]
  };
}

/**
 * Converts a checked `GPUPointCloudICP` source-to-target matrix to a float64 rigid similarity.
 * Allows a maximum absolute entry error of 1.25e-4 in the rotation block's Gram matrix to
 * cover rounded initial poses and float32 iteration drift. A reflection is rejected.
 * The rotation is reconstructed as a unit quaternion, the scale is exactly one, and the
 * translation stays in the matrix's coordinate frame. Check the ICP status before conversion.
 */
export function getSplatSimilarityFromICPMatrix(
  matrix: ArrayLike<number>
): GPUSplatTransformSettings {
  const values = readAffineMatrix(matrix);
  const first: Vector = [values[0], values[1], values[2]];
  const second: Vector = [values[4], values[5], values[6]];
  const third: Vector = [values[8], values[9], values[10]];
  const gramError = Math.max(
    Math.abs(dot(first, first) - 1),
    Math.abs(dot(second, second) - 1),
    Math.abs(dot(third, third) - 1),
    Math.abs(dot(first, second)),
    Math.abs(dot(first, third)),
    Math.abs(dot(second, third))
  );
  validateRequirement(
    IDENTIFIER,
    gramError <= ICP_RIGID_GRAM_TOLERANCE,
    `matrix must be near-rigid for ICP (Gram matrix tolerance ${ICP_RIGID_GRAM_TOLERANCE})`
  );
  validateRotationHandedness(first, second, third);
  return {
    rotation: getUnitRotation(
      getRotationFromColumns(
        scaleVector(first, 1 / Math.hypot(...first)),
        scaleVector(second, 1 / Math.hypot(...second)),
        scaleVector(third, 1 / Math.hypot(...third))
      ),
      'matrix rotation'
    ),
    scale: 1,
    translation: [values[12], values[13], values[14]]
  };
}

/**
 * Reconstructs a proper rotation in a near-rigid column-major initial pose before passing it
 * to `GPUPointCloudICP`. Uses the same validation as {@link getSplatSimilarityFromICPMatrix}
 * and preserves the source-to-target translation.
 */
export function getSplatICPInitialTransform(matrix: ArrayLike<number>): number[] {
  const {rotation, translation} = getSplatSimilarityFromICPMatrix(matrix);
  const [
    firstFirst,
    firstSecond,
    firstThird,
    secondFirst,
    secondSecond,
    secondThird,
    thirdFirst,
    thirdSecond,
    thirdThird
  ] = getSplatRotationMatrixValues(rotation);
  return [
    firstFirst,
    secondFirst,
    thirdFirst,
    0,
    firstSecond,
    secondSecond,
    thirdSecond,
    0,
    firstThird,
    secondThird,
    thirdThird,
    0,
    ...translation,
    1
  ];
}

/**
 * Returns the float64 similarity that applies `first` and then `second`. The resulting
 * translation is `second.scale * R_second * first.translation + second.translation`.
 * Both input quaternions are normalized. Scales must be positive and all inputs and results finite.
 */
export function composeSplatSimilarities(
  first: GPUSplatTransformSettings,
  second: GPUSplatTransformSettings
): GPUSplatTransformSettings {
  const [firstScalar, firstX, firstY, firstZ] = validateSimilarity(first, 'first');
  const secondRotation = validateSimilarity(second, 'second');
  const [secondScalar, secondX, secondY, secondZ] = secondRotation;
  const result: GPUSplatTransformSettings = {
    rotation: [
      secondScalar * firstScalar - secondX * firstX - secondY * firstY - secondZ * firstZ,
      secondScalar * firstX + secondX * firstScalar + secondY * firstZ - secondZ * firstY,
      secondScalar * firstY - secondX * firstZ + secondY * firstScalar + secondZ * firstX,
      secondScalar * firstZ + secondX * firstY - secondY * firstX + secondZ * firstScalar
    ],
    scale: second.scale * first.scale,
    translation: getComposedTranslation(
      first.translation,
      second.translation,
      secondRotation,
      second.scale
    )
  };
  return {...result, rotation: validateSimilarity(result, 'result')};
}

/**
 * Inverts a float64 similarity. A positive scale becomes its reciprocal, the normalized
 * quaternion is conjugated, and translation becomes `-R^T * translation / scale`.
 * The inverse must have finite translation and a finite positive scale.
 */
export function invertSplatSimilarity(
  similarity: GPUSplatTransformSettings
): GPUSplatTransformSettings {
  const [scalar, vectorX, vectorY, vectorZ] = validateSimilarity(similarity, 'similarity');
  const rotation: Quaternion = [scalar, -vectorX, -vectorY, -vectorZ];
  const scale = 1 / similarity.scale;
  const offset = rotateAndScaleVector(rotation, similarity.translation, scale);
  const result: GPUSplatTransformSettings = {
    rotation,
    scale,
    translation: [-offset[0], -offset[1], -offset[2]]
  };
  validateSimilarity(result, 'result');
  return result;
}
