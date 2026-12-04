// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatDepthCameraSettings} from '../../../src/splat-analysis/operations/splat-depth-camera/splat-depth-camera-parameters';
import type {SplatReferenceRay} from '../reference/splat-ray-reference';

type Center = readonly [number, number];
type Plane = {height: number; centers: readonly Center[]};
type CleanReturn = {range: number; incidenceCosine: number};
type CameraReturn = {range: number; incidenceAngle: number; validity: number};

export const CAMERA_RAYS: readonly SplatReferenceRay[] = [
  {origin: [0, 0, 0], direction: [0, 0, 2], tMax: 16},
  {origin: [0, 0, 0], direction: [3, 0, 4], tMax: 16},
  {origin: [0, 2, 0], direction: [3, 0, 4], tMax: 16},
  {origin: [0, 4, 0], direction: [3, 0, 4], tMax: 16}
];

export const FRONT_PLANE: Plane = {
  height: 4,
  centers: [
    [0, 0],
    [3, 0]
  ]
};
export const BACK_PLANE: Plane = {
  height: 8,
  centers: [
    [0, 0],
    [6, 0],
    [6, 2]
  ]
};

// At 2^23 the spacing below is 0.5 and the spacing above is 1. The resolution
// 61/64 has exponent -1, so the doubled quotient at 2^23 requires the full shift of 25.
export const CAMERA_QUANTISATION_BOUNDARY = {
  ranges: [2 ** 23 - 0.5, 2 ** 23, 2 ** 23 + 1],
  settings: {minimumRange: 2 ** 23 - 0.5, maximumRange: 2 ** 23 + 1, rangeResolution: 61 / 64}
} as const;

/** Exact ray-plane intersections within the sampled patches. Test rays go through patch centers. */
export function traceCameraPlanes(
  ray: SplatReferenceRay,
  planes: readonly Plane[]
): CleanReturn | undefined {
  const [originX, originY, originZ] = ray.origin;
  const [directionX, directionY, directionZ] = ray.direction;
  const directionLength = Math.hypot(...ray.direction);
  let nearest: CleanReturn | undefined;
  for (const {height, centers} of planes) {
    const parameter = (height - originZ) / directionZ;
    const range = parameter * directionLength;
    if (range <= 0 || range > (ray.tMax ?? Infinity) || (nearest && range >= nearest.range)) {
      continue;
    }
    const hitX = originX + parameter * directionX;
    const hitY = originY + parameter * directionY;
    if (centers.some(([x, y]) => Math.hypot(x - hitX, y - hitY) <= 0.25)) {
      nearest = {range, incidenceCosine: Math.abs(directionZ) / directionLength};
    }
  }
  return nearest;
}

/** Independent Philox multiply using exact 64-bit products, with the splat camera counter tag. */
export function getCameraRandomWords(pixel: number, seed: number) {
  const wordMask = 0xffffffffn;
  let counter = [BigInt(pixel), 0n, 3n, 0n];
  let key = [BigInt(seed), 0x534c4944n];
  for (let round = 0; round < 10; round++) {
    const firstProduct = counter[0] * 0xd2511f53n;
    const secondProduct = counter[2] * 0xcd9e8d57n;
    counter = [
      (secondProduct >> 32n) ^ counter[1] ^ key[0],
      secondProduct & wordMask,
      (firstProduct >> 32n) ^ counter[3] ^ key[1],
      firstProduct & wordMask
    ];
    key = [(key[0] + 0x9e3779b9n) & wordMask, (key[1] + 0xbb67ae85n) & wordMask];
  }
  return counter.map(Number);
}

const getOpenUnit = (word: number) => ((word >>> 9) + 0.5) / 2 ** 23;

export function getCameraBoxMullerRadius(radiusWord: number): number {
  return Math.sqrt(-2 * Math.log(getOpenUnit(radiusWord)));
}

/** Evaluates the measurement equations in float64 after encoding settings as float32. */
export function measureCameraReturn(
  pixel: number,
  hit: CleanReturn | undefined,
  settings: GPUSplatDepthCameraSettings = {}
): CameraReturn {
  const missing = {range: NaN, incidenceAngle: NaN, validity: 0};
  const minimum = Math.fround(settings.minimumRange ?? 0.0001);
  const maximum = Math.fround(settings.maximumRange ?? 10_000_000);
  if (
    !hit ||
    !Number.isFinite(hit.range) ||
    hit.range < minimum ||
    hit.range > maximum ||
    !Number.isFinite(hit.incidenceCosine) ||
    hit.incidenceCosine < 0 ||
    hit.incidenceCosine > 1
  ) {
    return missing;
  }

  const [radiusWord, phaseWord, dropoutWord] = getCameraRandomWords(pixel, settings.seed ?? 0);
  const dropoutDraw = (dropoutWord >>> 8) / 2 ** 24;
  const probability = Math.fround(settings.incidenceDropout ?? 0) * (1 - hit.incidenceCosine);
  if (dropoutDraw < probability) return missing;

  const sigma =
    Math.fround(settings.rangeSigmaIntercept ?? 0) +
    Math.fround(settings.rangeSigmaSlope ?? 0) * hit.range;
  const standardNormal =
    getCameraBoxMullerRadius(radiusWord) * Math.cos(2 * Math.PI * getOpenUnit(phaseWord));
  let range = Math.fround(hit.range + sigma * standardNormal);
  const resolution = Math.fround(settings.rangeResolution ?? 0);
  if (resolution > 0) range = Math.fround(Math.floor(range / resolution + 0.5) * resolution);
  if (!Number.isFinite(range) || range < minimum || range > maximum) return missing;
  return {range, incidenceAngle: Math.acos(hit.incidenceCosine), validity: 1};
}
