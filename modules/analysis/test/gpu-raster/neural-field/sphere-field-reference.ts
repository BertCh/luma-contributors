// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterNeuralFieldModel} from '../../../src/raster-analysis/neural-field/index';

type Position = readonly [number, number, number];

export const SPHERE_MODEL = {
  bandCount: 1,
  hiddenWidths: [1],
  encoding: {kind: 'siren'},
  coordinateFrame: 'unit-sphere'
} as const satisfies GPURasterNeuralFieldModel;

export const SPHERE_FIT_GRID: GPURasterMetadata = {
  width: 4,
  height: 3,
  affine: [120, 0, -180, 0, -90, 90],
  pixelInterpretation: 'point',
  coordinateReferenceSystem: {authority: 'EPSG:4326'}
};

export const SPHERE_DECODE_GRID: GPURasterMetadata = {
  width: 5,
  height: 3,
  affine: [90, 0, -225, 0, -90, 135],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'OGC:CRS84'}
};

export const SPHERE_SEAM_GRID: GPURasterMetadata = {
  width: 3,
  height: 2,
  affine: [1, 0, 539, 0, -60, 30],
  pixelInterpretation: 'point'
};

export const SPHERE_SHEARED_GRID: GPURasterMetadata = {
  ...SPHERE_DECODE_GRID,
  width: 2,
  height: 2,
  affine: [20, 8, 525, 4, -20, 60]
};

export const SPHERE_NEAR_POLE_GRID: GPURasterMetadata = {
  width: 2,
  height: 1,
  affine: [180, 0, 0, 0, 1, 90 - 2 ** -15],
  pixelInterpretation: 'point'
};

export const SPHERE_LARGE_ORIGIN_GRID: GPURasterMetadata = {
  ...SPHERE_NEAR_POLE_GRID,
  affine: [1, 0, 2 ** 60, 0, 1, 0]
};

// One sine neuron and a linear readout. The first three words follow dense input order,
// then hidden bias, readout weight and readout bias. The sine frequency is one.
export const SPHERE_HARMONIC_WEIGHTS = Float32Array.of(1 / 32, 1 / 64, 3 / 64, 0, 16, 0);
export const SPHERE_INITIAL_WEIGHTS = Float32Array.of(1 / 64, 1 / 128, 3 / 128, 0, 16, 0);
export const SPHERE_LEARNING_RATE = 1 / 64;

/** Evaluate the original float64 affine independently of the GPU parameter packer. */
export function sampleSphereReference(grid: GPURasterMetadata): Position[] {
  const center = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const [
    columnLongitude,
    rowLongitude,
    originLongitude,
    columnLatitude,
    rowLatitude,
    originLatitude
  ] = grid.affine;
  return Array.from({length: grid.width * grid.height}, (_, cell): Position => {
    const column = (cell % grid.width) + center;
    const row = Math.floor(cell / grid.width) + center;
    // Reduce the origin first, so even a very large represented origin cannot swallow a cell step.
    const longitudeDegrees =
      (originLongitude % 360) + column * columnLongitude + row * rowLongitude;
    const latitudeDegrees = column * columnLatitude + row * rowLatitude + originLatitude;
    if (Math.abs(latitudeDegrees) === 90) return [0, 0, Math.sign(latitudeDegrees)];
    const longitude = (longitudeDegrees * Math.PI) / 180;
    const latitude = (latitudeDegrees * Math.PI) / 180;
    return [
      Math.cos(latitude) * Math.cos(longitude),
      Math.cos(latitude) * Math.sin(longitude),
      Math.sin(latitude)
    ];
  });
}

/** The restriction of a harmonic linear polynomial to the sphere is a degree-one harmonic. */
export function evaluateSphereHarmonic([eastZero, eastNinety, north]: Position): number {
  return (2 * eastZero + eastNinety + 3 * north) / 4;
}

function getHiddenPhase([eastZero, eastNinety, north]: Position, weights: Float32Array): number {
  return eastZero * weights[0] + eastNinety * weights[1] + north * weights[2] + weights[3];
}

export function evaluateSphereSiren(position: Position, weights: Float32Array): number {
  return weights[4] * Math.sin(getHiddenPhase(position, weights)) + weights[5];
}

/** One full-batch update with zero Adam decays and epsilon one. Derivatives use float64. */
export function fitSphereHarmonicStep(grid: GPURasterMetadata, initialWeights: Float32Array) {
  const positions = sampleSphereReference(grid);
  const samples = Float32Array.from(positions, evaluateSphereHarmonic);
  const gradients = new Float64Array(initialWeights.length);
  let initialLoss = 0;
  for (const [index, position] of positions.entries()) {
    const phase = getHiddenPhase(position, initialWeights);
    const hidden = Math.sin(phase);
    const residual = initialWeights[4] * hidden + initialWeights[5] - samples[index];
    initialLoss += residual ** 2;
    const lossAdjoint = (2 * residual) / positions.length;
    const phaseAdjoint = lossAdjoint * initialWeights[4] * Math.cos(phase);
    for (const [axis, coordinate] of position.entries()) {
      gradients[axis] += phaseAdjoint * coordinate;
    }
    gradients[3] += phaseAdjoint;
    gradients[4] += lossAdjoint * hidden;
    gradients[5] += lossAdjoint;
  }
  const weights = initialWeights.map(
    (weight, index) =>
      weight - (SPHERE_LEARNING_RATE * gradients[index]) / (Math.abs(gradients[index]) + 1)
  );
  const finalLoss =
    positions.reduce(
      (sum, position, index) =>
        sum + (evaluateSphereSiren(position, weights) - samples[index]) ** 2,
      0
    ) / positions.length;
  return {weights, history: [initialLoss / positions.length, finalLoss], samples};
}
