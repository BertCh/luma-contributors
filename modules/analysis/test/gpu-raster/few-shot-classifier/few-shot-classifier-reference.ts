// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {type FewShotEdit, MISSING_CLASS} from './few-shot-classifier-fixture';

type Label = {classIndex: number; pixel: number};

type ReferenceInputs = {
  grid: GPURasterMetadata;
  dimensions: number;
  classCount: number;
  labelCapacity: number;
  editCapacity: number;
  suggestionCapacity: number;
  vectors: readonly number[];
  mask?: readonly number[];
  /** Omit to classify by prototype. */
  neighborCount?: number;
};

type ReferenceBatch = {
  edits: readonly FewShotEdit[];
  editCount?: number;
  temperature: number;
  reset?: boolean;
};

function getPixel(grid: GPURasterMetadata, position: readonly [number, number]): number {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const [offsetX, offsetY] = [position[0] - originX, position[1] - originY];
  const determinant = columnX * rowY - rowX * columnY;
  const shift = grid.pixelInterpretation === 'point' ? 0.5 : 0;
  const column = Math.floor((offsetX * rowY - rowX * offsetY) / determinant + shift);
  const row = Math.floor((columnX * offsetY - offsetX * columnY) / determinant + shift);
  if (column >= 0 && column < grid.width && row >= 0 && row < grid.height) {
    return row * grid.width + column;
  }
  return -1;
}

/** Neumaier's float64 sum, used by the oracle to rebuild each prototype from the current labels. */
function sumValues(values: readonly number[]): number {
  let sum = 0;
  let correction = 0;
  for (const value of values) {
    const next = sum + value;
    correction += Math.abs(sum) >= Math.abs(value) ? sum - next + value : value - next + sum;
    sum = next;
  }
  return sum + correction;
}

function getCosineSimilarity(query: readonly number[], candidate: readonly number[]): number {
  const normQuery = Math.hypot(...query);
  const normCandidate = Math.hypot(...candidate);
  if (normQuery === 0 || normCandidate === 0) {
    return normQuery === normCandidate ? 1 : 0;
  }
  const similarity = sumValues(
    query.map((value, component) => (value / normQuery) * (candidate[component] / normCandidate))
  );
  return Math.max(-1, Math.min(1, similarity));
}

/** Slow float64 oracle. Rebuilds all prototypes and sorts all candidates from scratch per frame. */
export function runFewShotReference(
  inputs: ReferenceInputs,
  batch: ReferenceBatch,
  previous = new Map<number, Label>()
) {
  const {grid, dimensions, classCount, labelCapacity, editCapacity, suggestionCapacity} = inputs;
  const {temperature} = batch;
  const pixelCount = grid.width * grid.height;
  const pixels = Array.from({length: pixelCount}, (_, pixel) =>
    inputs.vectors.slice(pixel * dimensions, (pixel + 1) * dimensions)
  );
  const pixelValidity = pixels.map(
    (vector, pixel) =>
      (inputs.mask === undefined || inputs.mask[pixel] !== 0) && vector.every(Number.isFinite)
  );
  const occupiedSlots = batch.reset ? new Map<number, Label>() : new Map(previous);
  const editCount = batch.editCount ?? batch.edits.length;
  let invalidCount = 0;
  for (const {slot, classIndex, position} of batch.edits.slice(
    0,
    Math.min(editCount, editCapacity)
  )) {
    if (slot < 0 || slot >= labelCapacity) {
      invalidCount++;
    } else if (classIndex === MISSING_CLASS) {
      occupiedSlots.delete(slot);
    } else {
      const pixel = getPixel(grid, position);
      if (classIndex < 0 || classIndex >= classCount || !pixelValidity[pixel]) {
        invalidCount++;
      } else {
        occupiedSlots.set(slot, {classIndex, pixel});
      }
    }
  }

  const classGroups = Array.from({length: classCount}, () => [] as number[][]);
  const memories = [...occupiedSlots.entries()].map(([slot, {classIndex, pixel}]) => {
    classGroups[classIndex].push(pixels[pixel]);
    return {row: slot, classIndex, vector: pixels[pixel]};
  });
  const means = classGroups.map(rows =>
    Array.from({length: dimensions}, (_, component) =>
      rows.length ? sumValues(rows.map(vector => vector[component])) / rows.length : NaN
    )
  );
  const candidateVectors =
    inputs.neighborCount === undefined
      ? means.flatMap((vector, classIndex) =>
          classGroups[classIndex].length ? [{row: classIndex, classIndex, vector}] : []
        )
      : memories;
  const occupiedPixels = new Set([...occupiedSlots.values()].map(({pixel}) => pixel));
  const labels: number[] = [];
  const probabilities: number[] = [];
  const margins: number[] = [];
  const validity: number[] = [];
  const temperatureValid =
    Number.isFinite(temperature) && temperature >= 2 ** -126 && temperature <= 2 ** 126;
  const candidates: {pixel: number; margin: number}[] = [];
  for (let pixel = 0; pixel < pixelCount; pixel++) {
    if (!pixelValidity[pixel] || !temperatureValid || !candidateVectors.length) {
      labels.push(MISSING_CLASS);
      probabilities.push(...new Array<number>(classCount).fill(NaN));
      margins.push(NaN);
      validity.push(0);
      continue;
    }
    const nearest = candidateVectors
      .map(candidate => ({
        ...candidate,
        similarity: getCosineSimilarity(pixels[pixel], candidate.vector)
      }))
      .sort((first, second) => second.similarity - first.similarity || first.row - second.row)
      .slice(0, inputs.neighborCount ?? candidateVectors.length);
    const masses = nearest.map(({similarity}) =>
      Math.exp((similarity - nearest[0].similarity) / temperature)
    );
    const total = sumValues(masses);
    const distribution = new Array<number>(classCount).fill(0);
    nearest.forEach(({classIndex}, rank) => {
      distribution[classIndex] += masses[rank] / total;
    });
    const sorted = distribution
      .map((mass, classIndex) => ({mass, classIndex}))
      .sort((first, second) => second.mass - first.mass || first.classIndex - second.classIndex);
    const margin = sorted[0].mass - (sorted[1]?.mass ?? 0);
    labels.push(inputs.neighborCount === undefined ? nearest[0].classIndex : sorted[0].classIndex);
    probabilities.push(...distribution);
    margins.push(margin);
    validity.push(1);
    if (!occupiedPixels.has(pixel)) candidates.push({pixel, margin});
  }

  candidates.sort((first, second) => first.margin - second.margin || first.pixel - second.pixel);
  const ids = Array.from(
    {length: suggestionCapacity},
    (_, index) => candidates[index]?.pixel ?? MISSING_CLASS
  );
  return {
    occupiedSlots,
    labels,
    probabilities,
    margin: margins,
    validity,
    prototypes: means.flat(),
    classCounts: classGroups.map(group => group.length),
    suggestions: {
      ids,
      count: Math.min(candidates.length, suggestionCapacity),
      requiredCount: candidates.length,
      overflow: Number(candidates.length > suggestionCapacity)
    },
    status: {
      invalidCount,
      candidateOverflow: Number(editCount > editCapacity),
      complete: Number(
        invalidCount === 0 &&
          editCount <= editCapacity &&
          temperatureValid &&
          candidates.length <= suggestionCapacity
      )
    }
  };
}
