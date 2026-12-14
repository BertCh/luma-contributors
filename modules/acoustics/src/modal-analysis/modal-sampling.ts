// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeDampingRatios, type DampingModel} from './damping';
import type {MaterialProperties} from './materials';
import type {ModalModel, Vector3Tuple} from './modal-model';

/** Checks a requested number of modes, including an empty spectrum. */
export function validateModeCount(modeCount: number): number {
  if (!Number.isSafeInteger(modeCount) || modeCount < 0) {
    throw new RangeError('modeCount must be a non-negative integer');
  }
  return modeCount;
}

/** Checks a finite, positive physical parameter in the units of its options field. */
export function validatePositiveParameter(value: number, name: string): void {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${name} must be finite and positive`);
  }
}

/** Assembles vertex-major kg⁻¹ᐟ² samples at xyz positions in metres, with frequencies in Hz. */
export function createSampledModalModel(input: {
  frequencies: Float64Array;
  vertexPositions: Float32Array;
  evaluateMode: (modeIndex: number, x: number, y: number) => number;
  direction?: Vector3Tuple;
  radiationWeights: Float64Array;
  radiationWeightUnits?: ModalModel['radiationWeightUnits'];
  damping: DampingModel;
  material?: MaterialProperties;
  label?: string;
}): ModalModel {
  const {
    frequencies,
    vertexPositions,
    evaluateMode,
    radiationWeights,
    radiationWeightUnits,
    material,
    label
  } = input;
  const direction = input.direction ?? [0, 0, 1];
  const magnitude = Math.hypot(...direction);
  validatePositiveParameter(magnitude, 'displacementDirection magnitude');
  if (vertexPositions.length % 3 !== 0) {
    throw new RangeError('vertexPositions must contain complete xyz triples');
  }
  const vertexCount = vertexPositions.length / 3;
  const modeCount = frequencies.length;
  const modeShapes = new Float32Array(vertexCount * modeCount);
  const displacementDirections = new Float32Array(vertexPositions.length);
  const directionX = direction[0] / magnitude;
  const directionY = direction[1] / magnitude;
  const directionZ = direction[2] / magnitude;
  for (let vertexIndex = 0; vertexIndex < vertexCount; vertexIndex++) {
    const positionIndex = 3 * vertexIndex;
    displacementDirections[positionIndex] = directionX;
    displacementDirections[positionIndex + 1] = directionY;
    displacementDirections[positionIndex + 2] = directionZ;
    const x = vertexPositions[positionIndex];
    const y = vertexPositions[positionIndex + 1];
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      modeShapes[vertexIndex * modeCount + modeIndex] = evaluateMode(modeIndex, x, y);
    }
  }
  return {
    frequencies,
    dampingRatios: computeDampingRatios(frequencies, input.damping),
    modeCount,
    vertexCount,
    vertexPositions,
    modeShapes,
    displacementDirections,
    radiationWeights,
    ...(radiationWeightUnits === undefined ? {} : {radiationWeightUnits}),
    material,
    label
  };
}

/** Samples the x axis uniformly in metres, including both ends. */
export function createAxisVertices(length: number): Float32Array {
  const vertexCount = 64;
  const positions = new Float32Array(3 * vertexCount);
  for (let vertexIndex = 0; vertexIndex < vertexCount; vertexIndex++) {
    positions[3 * vertexIndex] = (length * vertexIndex) / (vertexCount - 1);
  }
  return positions;
}

/** Samples a disk of the given radius in metres, with one centre vertex and equally spaced rings. */
export function createPolarVertices(radius: number): Float32Array {
  const ringCount = 16;
  const angularCount = 64;
  const positions = new Float32Array(3 * (1 + ringCount * angularCount));
  for (let ringIndex = 1; ringIndex <= ringCount; ringIndex++) {
    const ringRadius = (radius * ringIndex) / ringCount;
    for (let angleIndex = 0; angleIndex < angularCount; angleIndex++) {
      const angle = (2 * Math.PI * angleIndex) / angularCount;
      const positionIndex = 3 * (1 + (ringIndex - 1) * angularCount + angleIndex);
      positions[positionIndex] = ringRadius * Math.cos(angle);
      positions[positionIndex + 1] = ringRadius * Math.sin(angle);
    }
  }
  return positions;
}

/** Computes Gauss-Legendre nodes and integration weights on the dimensionless interval [0, 1]. */
export function createUnitQuadrature(count: number): {nodes: Float64Array; weights: Float64Array} {
  const nodes = new Float64Array(count);
  const weights = new Float64Array(count);
  for (let nodeIndex = 0; nodeIndex < Math.ceil(count / 2); nodeIndex++) {
    let root = Math.cos((Math.PI * (nodeIndex + 0.75)) / (count + 0.5));
    let derivative = 0;
    for (let iteration = 0; iteration < 12; iteration++) {
      let polynomial = 1;
      let previousPolynomial = 0;
      for (let degree = 1; degree <= count; degree++) {
        const nextPolynomial =
          ((2 * degree - 1) * root * polynomial - (degree - 1) * previousPolynomial) / degree;
        previousPolynomial = polynomial;
        polynomial = nextPolynomial;
      }
      derivative = (count * (previousPolynomial - root * polynomial)) / (1 - root * root);
      const correction = polynomial / derivative;
      if (Math.abs(correction) <= Number.EPSILON) {
        break;
      }
      root -= correction;
    }
    const reflectedIndex = count - 1 - nodeIndex;
    nodes[nodeIndex] = (1 - root) / 2;
    nodes[reflectedIndex] = (1 + root) / 2;
    const weight = 1 / ((1 - root * root) * derivative ** 2);
    weights[nodeIndex] = weight;
    weights[reflectedIndex] = weight;
  }
  return {nodes, weights};
}
