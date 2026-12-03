// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_EARTH_MEAN_RADIUS_METERS} from '../../../src/analysis-core/contracts/earth';
import type {GPUTerrainCameraRangeImageSettings} from '../../../src/gpu-terrain/camera-range-image/camera-range-image-parameters';
import type {GPUPhotoTerrainDrapeSettings} from '../../../src/gpu-terrain/photo-terrain-drape/photo-terrain-drape-parameters';

type RGB = [number, number, number];

export type PhotoDrapeOraclePhoto = {
  imageWidth: number;
  imageHeight: number;
  rangeStride?: number;
  pixels: Float32Array;
  range: Float32Array;
  camera: GPUTerrainCameraRangeImageSettings;
  rangeComplete?: number;
};

export type PhotoDrapeOracleScene = {
  grid: GPURasterMetadata;
  elevation: Float32Array;
  validity?: Uint32Array;
  scale?: number;
  offset?: number;
  noDataValue?: number;
  photos: readonly PhotoDrapeOraclePhoto[];
  overlapPairs: readonly (readonly [number, number])[] | 'all';
  visibility?: 'nearest' | 'percentage-closer';
  settings?: GPUPhotoTerrainDrapeSettings;
};

type Sample = {color: RGB; angle: number; groundSamplingDistance: number; quality: number};

const clamp = (value: number, minimum: number, maximum: number) =>
  Math.max(minimum, Math.min(maximum, value));

/**
 * Float64 port of Rigi's drapeVisibilityCpu. The strided image lattice places its first sample
 * at floor(stride / 2) + 0.5 in full-resolution pinhole pixel coordinates.
 */
export function getPhotoDrapeVisibility(
  photo: PhotoDrapeOraclePhoto,
  pixel: readonly [number, number],
  expectedRange: number,
  absoluteAndSlopeBias: number,
  relativeBias: number,
  percentageCloser: boolean
): number {
  const stride = photo.rangeStride ?? 1;
  const width = Math.floor(photo.imageWidth / stride);
  const height = Math.floor(photo.imageHeight / stride);
  const coordinate = (value: number) => (value - Math.floor(stride / 2) - 0.5) / stride;
  const column = coordinate(pixel[0]);
  const row = coordinate(pixel[1]);
  const vote = (columnIndex: number, rowIndex: number) => {
    const measured =
      photo.range[clamp(rowIndex, 0, height - 1) * width + clamp(columnIndex, 0, width - 1)];
    return Number(
      Number.isFinite(measured) &&
        measured > 0 &&
        expectedRange <= measured * (1 + relativeBias) + absoluteAndSlopeBias
    );
  };
  if (!percentageCloser) return vote(Math.round(column), Math.round(row));
  const firstColumn = Math.floor(column);
  const firstRow = Math.floor(row);
  const columnFraction = column - firstColumn;
  const rowFraction = row - firstRow;
  const top =
    vote(firstColumn, firstRow) * (1 - columnFraction) +
    vote(firstColumn + 1, firstRow) * columnFraction;
  const bottom =
    vote(firstColumn, firstRow + 1) * (1 - columnFraction) +
    vote(firstColumn + 1, firstRow + 1) * columnFraction;
  return top * (1 - rowFraction) + bottom * rowFraction;
}

function sampleLinearPhoto(photo: PhotoDrapeOraclePhoto, pixel: readonly [number, number]) {
  const color: RGB = [0, 0, 0];
  let alpha = 0;
  const x = pixel[0] - 0.5;
  const y = pixel[1] - 0.5;
  for (const row of [Math.floor(y), Math.floor(y) + 1]) {
    for (const column of [Math.floor(x), Math.floor(x) + 1]) {
      const start =
        4 *
        (clamp(row, 0, photo.imageHeight - 1) * photo.imageWidth +
          clamp(column, 0, photo.imageWidth - 1));
      const pixelColor = photo.pixels.subarray(start, start + 4);
      if (!pixelColor.every(value => Number.isFinite(value) && value >= 0 && value <= 1)) continue;
      const weightedAlpha = (1 - Math.abs(column - x)) * (1 - Math.abs(row - y)) * pixelColor[3];
      for (let channel = 0; channel < 3; channel++)
        color[channel] += weightedAlpha * pixelColor[channel];
      alpha += weightedAlpha;
    }
  }
  return {alpha, color: color.map(value => value / alpha) as RGB};
}

function getTerrainPositions(scene: PhotoDrapeOracleScene) {
  const {grid, elevation, validity} = scene;
  const [eastColumn, eastRow, eastOrigin, northColumn, northRow, northOrigin] = grid.affine;
  const centerOffset = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const heights = Float64Array.from(elevation, (sample, index) =>
    (validity && validity[index] === 0) || sample === scene.noDataValue || !Number.isFinite(sample)
      ? NaN
      : sample * (scene.scale ?? 1) + (scene.offset ?? 0)
  );
  return Array.from(heights, (height, index) => {
    const column = index % grid.width;
    const row = Math.floor(index / grid.width);
    const derivative = (before: number, after: number) => {
      const available = [height - before, after - height].filter(Number.isFinite);
      return available.length
        ? available.reduce((sum, value) => sum + value, 0) / available.length
        : 0;
    };
    const columnSlope = derivative(
      column > 0 ? heights[index - 1] : NaN,
      column + 1 < grid.width ? heights[index + 1] : NaN
    );
    const rowSlope = derivative(
      row > 0 ? heights[index - grid.width] : NaN,
      row + 1 < grid.height ? heights[index + grid.width] : NaN
    );
    const determinant = eastColumn * northRow - eastRow * northColumn;
    const gradientEast = (northRow * columnSlope - northColumn * rowSlope) / determinant;
    const gradientNorth = (eastColumn * rowSlope - eastRow * columnSlope) / determinant;
    const normalLength = Math.hypot(gradientEast, gradientNorth, 1);
    return {
      east: eastOrigin + eastColumn * (column + centerOffset) + eastRow * (row + centerOffset),
      north: northOrigin + northColumn * (column + centerOffset) + northRow * (row + centerOffset),
      height,
      normal: [-gradientEast / normalLength, -gradientNorth / normalLength, 1 / normalLength]
    };
  });
}

function projectSample(
  point: ReturnType<typeof getTerrainPositions>[number],
  photo: PhotoDrapeOraclePhoto,
  scene: PhotoDrapeOracleScene
): Sample | undefined {
  if (
    !Number.isFinite(point.height) ||
    (photo.rangeComplete !== undefined && photo.rangeComplete !== 1)
  )
    return;
  const {
    eye,
    cameraToEnu,
    intrinsics,
    earthCurvature = true,
    refractionCoefficient = 0.13
  } = photo.camera;
  const [focalX, skew, principalX, , focalY, principalY] = intrinsics;
  const radius = GPU_EARTH_MEAN_RADIUS_METERS;
  const east = point.east - eye[0];
  const north = point.north - eye[1];
  const up = point.height - eye[2];
  const groundRange = Math.hypot(east, north);
  if (groundRange > (photo.camera.maximumDistance ?? 150_000)) return;
  const curvature = earthCurvature ? (1 - refractionCoefficient) / (2 * radius) : 0;
  const project = (offsetEast: number, offsetNorth: number, offsetUp: number) => {
    const coordinates = [
      offsetEast,
      offsetNorth,
      offsetUp - curvature * (offsetEast ** 2 + offsetNorth ** 2)
    ];
    const [right, down, depth] = [0, 1, 2].map(axis =>
      coordinates.reduce(
        (sum, coordinate, row) => sum + coordinate * cameraToEnu[3 * row + axis],
        0
      )
    );
    return {
      depth,
      pixel: [
        (focalX * right + skew * down) / depth + principalX,
        (focalY * down) / depth + principalY
      ] as const
    };
  };
  const {depth, pixel} = project(east, north, up);
  if (!(depth > 0)) return;

  // Independently project four neighbors on the DEM tangent plane. The signed area of their
  // image derivatives gives pixel density after correcting for the tangent's ground-area scale.
  const [normalEast, normalNorth, normalUp] = point.normal;
  const step = 0.01;
  const left = project(east - step, north, up + (step * normalEast) / normalUp).pixel;
  const right = project(east + step, north, up - (step * normalEast) / normalUp).pixel;
  const bottom = project(east, north - step, up + (step * normalNorth) / normalUp).pixel;
  const top = project(east, north + step, up - (step * normalNorth) / normalUp).pixel;
  const signedPixelArea =
    ((right[0] - left[0]) * (top[1] - bottom[1]) - (right[1] - left[1]) * (top[0] - bottom[0])) /
    (4 * step ** 2);
  if (!(signedPixelArea < 0)) return;

  // Sample the refracted heightfield ray immediately before and after the cell to find its direction.
  const apparentUp = up - curvature * groundRange ** 2;
  const rayHeight = (parameter: number) =>
    parameter * apparentUp + curvature * (parameter * groundRange) ** 2;
  const rayUp = (rayHeight(1.0001) - rayHeight(0.9999)) / 0.0002;
  const pointing = -(normalEast * east + normalNorth * north + normalUp * rayUp);
  if (!(pointing > 0)) return;
  const incidence = clamp(pointing / Math.hypot(groundRange, rayUp), 0, 1);
  const stride = photo.rangeStride ?? 1;
  const rangeHeight = Math.floor(photo.imageHeight / stride);
  if (
    pixel[0] < 0 ||
    pixel[0] >= photo.imageWidth - (photo.imageWidth % stride) ||
    pixel[1] < 0 ||
    pixel[1] >= rangeHeight * stride
  )
    return;
  // Use the spherical chord formula directly, independently of the GPU's tangent/vertical norm.
  const chordSquared =
    4 * (radius + eye[2]) * (radius + point.height) * Math.sin(groundRange / (2 * radius)) ** 2;
  const physicalRange = earthCurvature
    ? Math.sqrt(up ** 2 + chordSquared)
    : Math.hypot(groundRange, up);
  const slopeSlack =
    (1.5 *
      (scene.settings?.slopeBiasScale ?? 0) *
      physicalRange *
      ((2 * Math.atan(photo.imageHeight / (2 * focalY))) / rangeHeight)) /
    Math.max(0.012, incidence);
  const vote = getPhotoDrapeVisibility(
    photo,
    pixel,
    physicalRange,
    (scene.settings?.depthBias ?? 0.05) + slopeSlack,
    scene.settings?.relativeDepthBias ?? 0.001,
    scene.visibility === 'percentage-closer'
  );
  if (vote < (scene.settings?.minimumVisibility ?? 0.5)) return;
  const {alpha, color} = sampleLinearPhoto(photo, pixel);
  if (!(alpha > 0)) return;
  const groundSamplingDistance = 1 / Math.sqrt(-signedPixelArea * normalUp);
  return {
    color,
    angle: Math.acos(incidence),
    groundSamplingDistance,
    quality: (vote * alpha) / groundSamplingDistance
  };
}

type PairConstraint = {first: number; second: number; weight: number; center: RGB};

function getProjectedSamples(scene: PhotoDrapeOracleScene) {
  const points = getTerrainPositions(scene);
  const samples = scene.photos.map(photo =>
    points.map(point => projectSample(point, photo, scene))
  );
  return {points, samples};
}

/** Float64 version of Rigi's overlap median and support rules, applied to DEM cells. */
function getPairConstraints(
  samples: readonly (Sample | undefined)[][],
  scene: PhotoDrapeOracleScene
) {
  const lower = scene.settings?.minimumGainColor ?? 0.02;
  const upper = scene.settings?.maximumGainColor ?? 0.95;
  const pairs =
    scene.overlapPairs === 'all'
      ? samples.flatMap((_, first) =>
          samples.slice(first + 1).map((unused, second) => [first, first + second + 1] as const)
        )
      : scene.overlapPairs;
  const constraints: PairConstraint[] = [];
  for (const [first, second] of pairs) {
    const differences = [[], [], []] as [number[], number[], number[]];
    for (const [index, firstSample] of samples[first].entries()) {
      const secondSample = samples[second][index];
      if (
        !firstSample ||
        !secondSample ||
        [...firstSample.color, ...secondSample.color].some(value => value < lower || value > upper)
      )
        continue;
      for (let channel = 0; channel < 3; channel++) {
        differences[channel].push(
          Math.log(firstSample.color[channel] / secondSample.color[channel])
        );
      }
    }
    const count = differences[0].length;
    if (count < 24) continue;
    const center = differences.map(difference => {
      const ordered = difference.sort((firstValue, secondValue) => firstValue - secondValue);
      return (ordered[Math.floor((count - 1) / 2)] + ordered[Math.floor(count / 2)]) / 2;
    }) as RGB;
    constraints.push({first, second, center, weight: Math.min(1, count / 150)});
  }
  return constraints;
}

export function getPhotoDrapePairConstraints(scene: PhotoDrapeOracleScene) {
  return getPairConstraints(getProjectedSamples(scene).samples, scene);
}

// Rigi's Float64 Cholesky and per-channel reweighting give an independent solve for the
// GPU's batched integer-key sorting and parallel Gauss–Jordan factorization.
function solveGains(
  constraints: readonly PairConstraint[],
  photoCount: number,
  regularization: number
) {
  const weightSum = constraints.reduce((sum, edge) => sum + edge.weight, 0);
  const penalty = Math.max(0.001, regularization * ((2 * weightSum) / photoCount));
  const channels = [0, 1, 2].map(channel => {
    let result = new Float64Array(photoCount);
    if (!constraints.length) return result;
    for (let round = 0; round < 5; round++) {
      const matrix = new Float64Array(photoCount ** 2);
      const next = new Float64Array(photoCount);
      for (let photo = 0; photo < photoCount; photo++) matrix[photo * photoCount + photo] = penalty;
      for (const {first, second, weight, center} of constraints) {
        const difference = center[channel];
        const disagreement = Math.abs(result[first] - result[second] + difference);
        const adjusted = round === 0 ? weight : weight * Math.min(1, 0.1 / disagreement);
        matrix[first * photoCount + first] += adjusted;
        matrix[second * photoCount + second] += adjusted;
        matrix[first * photoCount + second] -= adjusted;
        matrix[second * photoCount + first] -= adjusted;
        next[first] -= adjusted * difference;
        next[second] += adjusted * difference;
      }
      for (let column = 0; column < photoCount; column++) {
        const diagonal = column * photoCount + column;
        for (let previous = 0; previous < column; previous++) {
          matrix[diagonal] -= matrix[column * photoCount + previous] ** 2;
        }
        matrix[diagonal] = Math.sqrt(matrix[diagonal]);
        for (let row = column + 1; row < photoCount; row++) {
          const entry = row * photoCount + column;
          for (let previous = 0; previous < column; previous++) {
            matrix[entry] -=
              matrix[row * photoCount + previous] * matrix[column * photoCount + previous];
          }
          matrix[entry] /= matrix[diagonal];
        }
      }
      for (let row = 0; row < photoCount; row++) {
        for (let previous = 0; previous < row; previous++)
          next[row] -= matrix[row * photoCount + previous] * next[previous];
        next[row] /= matrix[row * photoCount + row];
      }
      for (let row = photoCount - 1; row >= 0; row--) {
        for (let following = row + 1; following < photoCount; following++)
          next[row] -= matrix[following * photoCount + row] * next[following];
        next[row] /= matrix[row * photoCount + row];
      }
      result = next;
    }
    return result;
  });
  return Array.from({length: photoCount}, (_, photo) =>
    channels.map(channel => clamp(channel[photo], -Math.LN2, Math.LN2))
  );
}

export function computePhotoTerrainDrapeOnCPU(scene: PhotoDrapeOracleScene) {
  const {points, samples} = getProjectedSamples(scene);
  const logGains = solveGains(
    getPairConstraints(samples, scene),
    samples.length,
    scene.settings?.gainRegularization ?? 0.1
  );
  const exposure = logGains.map(gain => gain.reduce((sum, channel) => sum + channel, 0) / 3);
  const output = {
    color: new Float32Array(4 * points.length),
    photoIndex: new Uint32Array(points.length).fill(0xffffffff),
    viewAngle: new Float32Array(points.length).fill(NaN),
    groundSamplingDistance: new Float32Array(points.length).fill(NaN),
    validity: new Uint32Array(points.length),
    exposureGain: Float32Array.from(exposure, Math.exp),
    whiteBalanceGain: Float32Array.from(
      logGains.flatMap((gain, photo) => gain.map(channel => Math.exp(channel - exposure[photo])))
    ),
    complete: Number(
      scene.photos.every(photo => photo.rangeComplete === undefined || photo.rangeComplete === 1)
    ),
    approximation: 1
  };
  for (const index of points.keys()) {
    let bestSample: Sample | undefined;
    for (let photo = 0; photo < samples.length; photo++) {
      const sample = samples[photo][index];
      if (sample && (!bestSample || sample.quality > bestSample.quality)) {
        bestSample = sample;
        output.photoIndex[index] = photo;
      }
    }
    if (bestSample) {
      const gain = logGains[output.photoIndex[index]];
      output.color.set(
        [...bestSample.color.map((value, channel) => value * Math.exp(gain[channel])), 1],
        4 * index
      );
      output.viewAngle[index] = bestSample.angle;
      output.groundSamplingDistance[index] = bestSample.groundSamplingDistance;
      output.validity[index] = 1;
    }
  }
  return output;
}
