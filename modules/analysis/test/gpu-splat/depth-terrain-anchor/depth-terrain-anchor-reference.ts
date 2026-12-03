// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUDepthTerrainAnchorSettings} from '../../../src/splat-analysis/depth-terrain-anchor/depth-terrain-anchor-parameters';

type Vector = readonly [number, number, number];

export type AnchorReferenceInput = {
  width: number;
  height: number;
  binCount: number;
  correctionRadius: number;
  stride: number;
  settings: Required<Omit<GPUDepthTerrainAnchorSettings, 'maximumCorrectionLogResidual'>> &
    Pick<GPUDepthTerrainAnchorSettings, 'maximumCorrectionLogResidual'>;
  predictedDepth: Float32Array;
  modelValidity: Uint32Array;
  terrainRange: Float32Array;
  terrainValidity?: Uint32Array;
  skyMask?: Uint32Array;
  objectMask?: Uint32Array;
  normals?: Float32Array;
  colors?: Uint32Array;
  modelComplete?: boolean;
  terrainComplete?: boolean;
};

function getMedian(values: number[]) {
  values.sort((left, right) => left - right);
  return (values[Math.floor((values.length - 1) / 2)] + values[Math.floor(values.length / 2)]) / 2;
}

function validRange(value: number) {
  return Number.isFinite(value) && value > 0;
}

function getCameraRay(
  pixel: number,
  width: number,
  intrinsics: GPUDepthTerrainAnchorSettings['intrinsics']
): Vector {
  const [focalX, skew, principalX, , focalY, principalY] = intrinsics;
  const down = (Math.floor(pixel / width) + 0.5 - principalY) / focalY;
  return [((pixel % width) + 0.5 - principalX - skew * down) / focalX, down, 1];
}

function norm(vector: Vector) {
  return Math.hypot(...vector);
}

function unit(vector: Vector): Vector {
  const magnitude = norm(vector);
  return [vector[0] / magnitude, vector[1] / magnitude, vector[2] / magnitude];
}

function dot(first: Vector, second: Vector) {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function cross(first: Vector, second: Vector): Vector {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function rotate(vector: Vector, matrix: GPUDepthTerrainAnchorSettings['cameraToEnu']): Vector {
  const [first, second, third] = vector;
  return [
    matrix[0] * first + matrix[1] * second + matrix[2] * third,
    matrix[3] * first + matrix[4] * second + matrix[5] * third,
    matrix[6] * first + matrix[7] * second + matrix[8] * third
  ];
}

function evaluateCurve(curve: readonly (readonly [number, number])[], predicted: number) {
  if (!Number.isFinite(predicted) || !curve.length) return NaN;
  const nextIndex = curve.findIndex(knot => knot[0] > predicted);
  if (nextIndex === 0) {
    const [firstPredicted, firstTerrain] = curve[0];
    const logRatio = firstTerrain - firstPredicted;
    const metricNear = Math.log(15);
    if (firstPredicted <= metricNear || logRatio <= 0) return predicted + logRatio;
    return (
      predicted + logRatio * Math.max(0, (predicted - metricNear) / (firstPredicted - metricNear))
    );
  }
  if (nextIndex === -1) {
    const [lastX, lastY] = curve[curve.length - 1];
    return predicted + lastY - lastX;
  }
  const [firstX, firstY] = curve[nextIndex - 1];
  const [secondX, secondY] = curve[nextIndex];
  return firstY + (secondY - firstY) * ((predicted - firstX) / (secondX - firstX));
}

// Port of Rigi's split and lift with scene-make's monotone binned medians and normalized residuals.
// This oracle sorts exact sample logs instead of quantizing histograms and evaluates the full 2D
// Gaussian footprint in float64. It reports the lift's ENU axes directly, without encoding wxyz.
export function computeDepthTerrainAnchorReference(input: AnchorReferenceInput) {
  const {
    width,
    height,
    stride,
    binCount,
    settings,
    correctionRadius,
    skyMask,
    objectMask,
    modelValidity,
    predictedDepth,
    terrainRange,
    terrainValidity
  } = input;
  const count = width * height;
  const active = input.modelComplete !== false && input.terrainComplete !== false;
  const rays = Array.from({length: count}, (_, pixel) =>
    getCameraRay(pixel, width, settings.intrinsics)
  );
  const predicted = Array.from(predictedDepth, (depth, pixel) =>
    modelValidity[pixel] && validRange(depth) ? Math.log(depth * norm(rays[pixel])) : NaN
  );
  const terrainHits = Array.from(
    terrainRange,
    (range, pixel) => (terrainValidity?.[pixel] ?? 1) !== 0 && Number.isFinite(range) && range >= 0
  );
  const terrain = Array.from(terrainRange, (range, pixel) =>
    terrainHits[pixel] && validRange(range) ? Math.log(range) : NaN
  );
  // Treat small reprojection round-off as ties before taking empirical quantiles.
  const fitCoordinates = predicted.map(value => Math.floor(value * 65536 + 0.5) / 65536 + 0);
  const minimum = Math.log(settings.minimumPredictedRange);
  const maximum = Math.log(settings.maximumPredictedRange);
  const bins = Array.from({length: binCount}, () => ({
    predicted: [] as number[],
    terrain: [] as number[]
  }));
  const samples = predicted.map((value, pixel) => {
    const range = terrainRange[pixel];
    return (
      active &&
      !skyMask?.[pixel] &&
      !objectMask?.[pixel] &&
      terrainHits[pixel] &&
      Number.isFinite(value) &&
      value >= minimum &&
      value <= maximum &&
      range >= Math.fround(settings.minimumTerrainRange) &&
      range <= Math.fround(settings.maximumTerrainRange)
    );
  });
  const population = fitCoordinates
    .filter((_, pixel) => samples[pixel])
    .sort((first, second) => first - second);
  const edges = Array.from({length: binCount - 1}, (_, index) => {
    const rank = ((index + 1) / binCount) * (population.length - 1);
    const lower = population[Math.floor(rank)];
    const upper = population[Math.ceil(rank)];
    return lower + (upper - lower) * (rank % 1);
  });
  samples.forEach((sample, pixel) => {
    if (!sample) return;
    const key = fitCoordinates[pixel];
    const edge = edges.findIndex(value => value > key);
    const bin = edge === -1 ? binCount - 1 : edge;
    bins[bin].predicted.push(key);
    bins[bin].terrain.push(terrain[pixel]);
  });
  let largest = -Infinity;
  const curve: [number, number][] = [];
  const knotsByBin = bins.map(bin => {
    if (bin.predicted.length < settings.minimumBinSamples) return [NaN, NaN];
    largest = Math.max(largest, getMedian(bin.terrain));
    const knot: [number, number] = [getMedian(bin.predicted), largest];
    curve.push(knot);
    return knot;
  });
  const fitted = predicted.map(value => evaluateCurve(curve, value));
  const supportedResiduals = fitted.map((value, pixel) => {
    const residual = terrain[pixel] - value;
    return samples[pixel] &&
      (settings.maximumCorrectionLogResidual === undefined ||
        Math.abs(residual) <= settings.maximumCorrectionLogResidual)
      ? residual
      : NaN;
  });
  let normalizer = 0;
  for (let distance = -correctionRadius; distance <= correctionRadius; distance++) {
    normalizer += Math.exp(-(distance ** 2) / (2 * settings.correctionSigma ** 2));
  }

  const usesLocalSeed = new Array<boolean>(count).fill(false);
  const logCorrection = predicted.map((_, pixel) => {
    if (!curve.length) return 0;
    let mass = 0;
    let numerator = 0;
    let seedCount = 0;
    const row = Math.floor(pixel / width);
    const column = pixel % width;
    for (
      let sampleRow = Math.max(0, row - correctionRadius);
      sampleRow <= Math.min(height - 1, row + correctionRadius);
      sampleRow++
    ) {
      for (
        let sampleColumn = Math.max(0, column - correctionRadius);
        sampleColumn <= Math.min(width - 1, column + correctionRadius);
        sampleColumn++
      ) {
        const residual = supportedResiduals[sampleRow * width + sampleColumn];
        if (!Number.isFinite(residual)) continue;
        seedCount++;
        const squaredDistance = (row - sampleRow) ** 2 + (column - sampleColumn) ** 2;
        const weight =
          Math.exp(-squaredDistance / (2 * settings.correctionSigma ** 2)) / normalizer ** 2;
        mass += weight;
        numerator += weight * residual;
      }
    }
    const hasSupport =
      settings.minimumCorrectionWeight === 1
        ? seedCount === (2 * correctionRadius + 1) ** 2
        : mass >= settings.minimumCorrectionWeight;
    if (mass <= 0 || !hasSupport) return 0;
    usesLocalSeed[pixel] = correctionRadius === 0;
    return numerator / mass;
  });
  const correction = logCorrection.map(value => {
    const factor = Math.fround(Math.exp(value));
    return Number.isFinite(factor) && factor >= 2 ** -126 ? factor : NaN;
  });
  const range = new Array<number>(count).fill(NaN);
  const pixelClasses = predicted.map((modelLog, pixel) => {
    const ground = terrainRange[pixel];
    const hit = terrainHits[pixel];
    if (!active) return 4;
    if (skyMask?.[pixel]) return 0;
    if (!Number.isFinite(modelLog)) {
      if (!hit) return skyMask ? 4 : 0;
      range[pixel] = ground;
      return 3;
    }
    if (!curve.length) {
      if (!hit) return 4;
      range[pixel] = ground;
      return ground <= settings.nearRadius ? 1 : 3;
    }
    const correctedRange = usesLocalSeed[pixel]
      ? ground
      : Math.exp(fitted[pixel] + logCorrection[pixel]);
    if (!validRange(correctedRange)) return 4;
    range[pixel] = correctedRange;
    if (objectMask?.[pixel]) return 2;
    if (correctedRange > settings.nearRadius) return 3;
    if (
      !hit ||
      (correctedRange < ground * (1 - settings.objectMargin) &&
        ground - correctedRange >= settings.minimumObjectGap)
    )
      return 2;
    return 1;
  });

  const liftWidth = Math.floor(width / stride);
  const liftHeight = Math.floor(height / stride);
  const centers = Array.from({length: liftWidth * liftHeight}, (_, cell) => {
    const column = (cell % liftWidth) * stride + Math.floor(stride / 2);
    const row = Math.floor(cell / liftWidth) * stride + Math.floor(stride / 2);
    return row * width + column;
  });
  const depths = centers.map(pixel =>
    curve.length && !skyMask?.[pixel] && Number.isFinite(predicted[pixel])
      ? range[pixel] / norm(rays[pixel])
      : NaN
  );
  const splats = centers.map((pixel, cell) => {
    const depth = depths[cell];
    if (pixelClasses[pixel] !== 2 || !validRange(depth)) return null;
    if (settings.edgeRatio > 0) {
      const neighbors: number[] = [];
      const row = Math.floor(cell / liftWidth);
      const column = cell % liftWidth;
      for (
        let sampleRow = Math.max(0, row - 1);
        sampleRow <= Math.min(liftHeight - 1, row + 1);
        sampleRow++
      ) {
        for (
          let sampleColumn = Math.max(0, column - 1);
          sampleColumn <= Math.min(liftWidth - 1, column + 1);
          sampleColumn++
        ) {
          const value = depths[sampleRow * liftWidth + sampleColumn];
          if (validRange(value)) neighbors.push(value);
        }
      }
      if (Math.max(...neighbors) / Math.min(...neighbors) > settings.edgeRatio) return null;
    }
    const ray = rays[pixel];
    const delta = rotate([depth * ray[0], depth * ray[1], depth], settings.cameraToEnu);
    const position = delta.map((value, axis) => value + settings.eye[axis]);
    const sigma =
      (settings.sigmaFraction * stride * depth) /
      ((settings.intrinsics[0] + settings.intrinsics[4]) / 2);
    const scales = [sigma, sigma, sigma];
    const axes: Vector[] = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ];
    const normal: Vector = input.normals
      ? [input.normals[3 * pixel], input.normals[3 * pixel + 1], input.normals[3 * pixel + 2]]
      : [0, 0, 0];
    if (validRange(norm(normal)) && norm(normal) > 0.5) {
      const direction = unit(ray);
      let facing = unit(normal);
      if (dot(facing, direction) > 0) facing = [-facing[0], -facing[1], -facing[2]];
      const cosine = dot(facing, direction);
      let tangent = cross(facing, cross(direction, facing));
      if (norm(tangent) <= 1e-4) {
        tangent = cross(facing, [1, 0, 0]);
        if (norm(tangent) < 1e-3) tangent = cross(facing, [0, 1, 0]);
      }
      const first = unit(tangent);
      axes[0] = rotate(first, settings.cameraToEnu);
      axes[1] = rotate(cross(facing, first), settings.cameraToEnu);
      axes[2] = rotate(facing, settings.cameraToEnu);
      scales[0] *= Math.min(settings.maximumStretch, 1 / Math.max(Math.abs(cosine), 1e-3));
      scales[2] *= settings.flatFraction;
    }
    const color = [1, 1, 1, 1];
    if (input.colors) {
      const origin = pixel - Math.floor(stride / 2) * (width + 1);
      for (let channel = 0; channel < 3; channel++) {
        let sum = 0;
        for (let row = 0; row < stride; row++) {
          for (let column = 0; column < stride; column++) {
            sum += (input.colors[origin + row * width + column] >>> (8 * channel)) & 255;
          }
        }
        color[channel] = Math.round(sum / (stride * stride)) / 255;
      }
    }
    return {position, scales, axes, color, opacity: settings.opacity};
  });

  return {
    curve: knotsByBin.flat(),
    range,
    correction,
    pixelClasses,
    validity: range.map(value => Number(Number.isFinite(value) && value >= 0)),
    splats,
    complete: Number(curve.length > 0),
    approximation: Number(curve.length > 0)
  };
}

export function makeDepthTerrainAnchorFixture(): AnchorReferenceInput {
  const width = 9;
  const height = 5;
  const count = width * height;
  const settings: AnchorReferenceInput['settings'] = {
    intrinsics: [12, 1.2, 4.4, 0, 10, 2.3, 0, 0, 1],
    cameraToEnu: [1, 0, 0, 0, 0, 1, 0, -1, 0],
    eye: [100, -10, 20],
    minimumPredictedRange: 1.25,
    maximumPredictedRange: 40,
    minimumTerrainRange: 3,
    maximumTerrainRange: 180,
    nearRadius: 100,
    objectMargin: 0.5,
    minimumObjectGap: 3,
    correctionSigma: 0.9,
    maximumCorrectionLogResidual: 0.18,
    minimumBinSamples: 3,
    minimumCorrectionWeight: 0.01,
    edgeRatio: 0,
    sigmaFraction: 0.6,
    flatFraction: 0.15,
    maximumStretch: 4,
    opacity: 0.7
  };
  const predictedDepth = new Float32Array(count);
  const modelValidity = new Uint32Array(count).fill(7);
  const terrainRange = new Float32Array(count);
  const skyMask = new Uint32Array(count);
  const objectMask = new Uint32Array(count);
  const normals = new Float32Array(count * 3);
  const colors = new Uint32Array(count);
  const curve = (predictedRay: number) => 2 * predictedRay ** 1.5;
  for (let pixel = 0; pixel < count; pixel++) {
    const column = pixel % width;
    const row = Math.floor(pixel / width);
    const predictedRay = [2, 4, 16, 4, 16, 4, 2, 4, 16][column];
    predictedDepth[pixel] = predictedRay / norm(getCameraRay(pixel, width, settings.intrinsics));
    terrainRange[pixel] = curve(predictedRay) * [1.075, 1.075, 1, 0.95, 0.95][row];
    normals.set([0, 0, 1], 3 * pixel);
    colors[pixel] =
      ((255 << 24) | ((40 + row) << 16) | ((20 + column) << 8) | (row + column)) >>> 0;
  }
  const forcedObject = width + 1;
  predictedDepth[forcedObject] = 8 / norm(getCameraRay(forcedObject, width, settings.intrinsics));
  objectMask[forcedObject] = 9;
  terrainRange[forcedObject] = 15; // Forced by the mask even behind this hit.
  terrainRange[width + 3] = 128; // Unmasked one-sided foreground outlier.
  normals.fill(0, 3 * (width + 3), 3 * (width + 4));
  terrainRange[width + 5] = Infinity; // Silhouette.
  predictedDepth[width + 7] = 16 / norm(getCameraRay(width + 7, width, settings.intrinsics));
  terrainRange[width + 7] = curve(16);
  skyMask[3 * width + 3] = 1;
  objectMask[3 * width + 3] = 1;
  modelValidity[3 * width + 5] = 0;
  terrainRange[3 * width + 5] = NaN;
  predictedDepth[3 * width + 7] = Infinity;
  return {
    width,
    height,
    binCount: 5,
    correctionRadius: 2,
    stride: 2,
    settings,
    predictedDepth,
    modelValidity,
    terrainRange,
    skyMask,
    objectMask,
    normals,
    colors
  };
}

/** Constructs model z from literal ray lengths for the hand-checkable review scenes. */
export function makeAnchorReviewInput(
  width: number,
  height: number,
  predictedRays: readonly number[],
  terrain: readonly number[],
  options: Partial<Pick<AnchorReferenceInput, 'binCount' | 'correctionRadius' | 'stride'>> = {},
  overrides: Partial<AnchorReferenceInput['settings']> = {}
): AnchorReferenceInput {
  const {settings: fixtureSettings} = makeDepthTerrainAnchorFixture();
  const settings: AnchorReferenceInput['settings'] = {
    ...fixtureSettings,
    intrinsics: [128, 0, 1.5, 0, 128, 1.5, 0, 0, 1],
    minimumPredictedRange: 0.25,
    maximumPredictedRange: 3000,
    minimumTerrainRange: 15,
    maximumTerrainRange: 3000,
    nearRadius: 150,
    minimumBinSamples: 4,
    maximumCorrectionLogResidual: undefined,
    ...overrides
  };
  return {
    width,
    height,
    binCount: 5,
    correctionRadius: 0,
    stride: 1,
    ...options,
    settings,
    predictedDepth: Float32Array.from(
      predictedRays,
      (range, pixel) => range / norm(getCameraRay(pixel, width, settings.intrinsics))
    ),
    modelValidity: Uint32Array.from(predictedRays, value => Number(Number.isFinite(value))),
    terrainRange: Float32Array.from(terrain)
  };
}

export function makeCloseKnotFixture(): AnchorReferenceInput {
  const secondRay = Math.exp(1 / 65536);
  const input = makeAnchorReviewInput(
    9,
    1,
    [1, 1, 1, 1, secondRay, secondRay, secondRay, secondRay, Math.exp(0.4 / 65536)],
    [16, 16, 16, 16, 256, 256, 256, 256, Infinity],
    {binCount: 2},
    {intrinsics: [2 ** 20, 0, 0.5, 0, 2 ** 20, 0.5, 0, 0, 1]}
  );
  input.objectMask = Uint32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 1);
  return input;
}
