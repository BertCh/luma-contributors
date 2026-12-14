// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ModalModel} from '@luma-contributors/acoustics/modal-analysis';
import {expect} from 'vitest';

/** Checks a model's ascending frequencies in Hz, vertex-major shapes, damping and radiation. */
export function expectModalModel(model: ModalModel, maximumFrequency: number): void {
  const {
    frequencies,
    modeCount,
    modeShapes,
    dampingRatios,
    vertexCount,
    vertexPositions,
    radiationWeights,
    displacementDirections
  } = model;
  expect(modeCount).toBeGreaterThan(0);
  expect(frequencies).toHaveLength(modeCount);
  expect(modeShapes).toHaveLength(vertexCount * modeCount);
  expect(vertexPositions).toHaveLength(3 * vertexCount);
  expect(displacementDirections).toHaveLength(3 * vertexCount);
  expect(dampingRatios).toHaveLength(modeCount);
  expect(radiationWeights).toHaveLength(modeCount);
  expect(modeShapes.every(Number.isFinite)).toBe(true);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const frequency = frequencies[modeIndex];
    expect(frequency).toBeGreaterThan(0);
    expect(frequency).toBeLessThanOrEqual(maximumFrequency);
    if (modeIndex > 0) {
      expect(frequency).toBeGreaterThanOrEqual(frequencies[modeIndex - 1]);
    }
    expect(dampingRatios[modeIndex]).toBeGreaterThan(0);
    expect(dampingRatios[modeIndex]).toBeLessThan(1);
    expect(radiationWeights[modeIndex]).toBeGreaterThanOrEqual(0);
    expect(Number.isFinite(radiationWeights[modeIndex])).toBe(true);
  }
  for (let vertexIndex = 0; displacementDirections && vertexIndex < vertexCount; vertexIndex++) {
    const directionIndex = 3 * vertexIndex;
    expect(
      Math.hypot(
        displacementDirections[directionIndex],
        displacementDirections[directionIndex + 1],
        displacementDirections[directionIndex + 2]
      )
    ).toBeCloseTo(1, 7);
  }
}

/** Creates packed xyz vertices in metres along +x, with both endpoints. */
export function createLineSamples(length: number, count: number): Float32Array {
  const positions = new Float32Array(3 * count);
  for (let sampleIndex = 0; sampleIndex < count; sampleIndex++) {
    positions[3 * sampleIndex] = (length * sampleIndex) / (count - 1);
  }
  return positions;
}

/** Integrates the dimensionless mass inner product of two sampled line modes by trapezoids. */
export function integrateLineModeProduct(
  model: ModalModel,
  firstMode: number,
  secondMode: number,
  length: number,
  linearDensity: number
): number {
  let integral = 0;
  for (let vertexIndex = 0; vertexIndex < model.vertexCount; vertexIndex++) {
    const weight = vertexIndex === 0 || vertexIndex === model.vertexCount - 1 ? 0.5 : 1;
    const base = vertexIndex * model.modeCount;
    integral += weight * model.modeShapes[base + firstMode] * model.modeShapes[base + secondMode];
  }
  return (integral * linearDensity * length) / (model.vertexCount - 1);
}

/** Creates a polar midpoint grid with xyz coordinates in metres and midpoint areas in m². */
export function createDiskSamples(radius: number): {positions: Float32Array; areas: Float64Array} {
  const radialCount = 96;
  const angularCount = 32;
  const radialStep = radius / radialCount;
  const angularStep = (2 * Math.PI) / angularCount;
  const areas = new Float64Array(radialCount * angularCount);
  const positions = new Float32Array(3 * areas.length);
  for (let radialIndex = 0; radialIndex < radialCount; radialIndex++) {
    const sampleRadius = (radialIndex + 0.5) * radialStep;
    for (let angularIndex = 0; angularIndex < angularCount; angularIndex++) {
      const sampleIndex = radialIndex * angularCount + angularIndex;
      const angle = angularIndex * angularStep;
      areas[sampleIndex] = sampleRadius * radialStep * angularStep;
      positions[3 * sampleIndex] = sampleRadius * Math.cos(angle);
      positions[3 * sampleIndex + 1] = sampleRadius * Math.sin(angle);
    }
  }
  return {positions, areas};
}

/** Integrates the dimensionless mass inner product of two modes sampled over a surface. */
export function integrateSurfaceModeProduct(
  model: ModalModel,
  areas: Float64Array,
  firstMode: number,
  secondMode: number,
  arealDensity: number
): number {
  let integral = 0;
  for (let vertexIndex = 0; vertexIndex < model.vertexCount; vertexIndex++) {
    const base = vertexIndex * model.modeCount;
    integral +=
      areas[vertexIndex] * model.modeShapes[base + firstMode] * model.modeShapes[base + secondMode];
  }
  return integral * arealDensity;
}

/** Checks a dimensionless relative error for a nonzero reference in the same units as actual. */
export function expectRelative(actual: number, reference: number, tolerance: number): void {
  expect(Math.abs(actual / reference - 1)).toBeLessThan(tolerance);
}
