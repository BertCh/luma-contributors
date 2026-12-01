// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_MAXIMUM_ALPHA,
  GPU_SPLAT_TRANSMITTANCE_FLOOR
} from '../../../src/splat-analysis/operations/splat-limits';
import {
  getGPUSplatRayGridParameterValues,
  GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA,
  type GPUSplatRayGridSettings
} from '../../../src/splat-analysis/operations/splat-ray-grid-port';
import {
  compareSplatRayProjections,
  getSplatCappedVisit,
  getSplatRayMetric,
  getSplatReferenceThreshold,
  getSplatSupportCellRanges,
  getSplatTransmittanceAtFloor,
  selectSplatRayDepthResponses
} from './splat-ray-reference-boundaries';
import type {SplatReferenceScene} from './splat-reference';
import {packSplatTestScene} from './splat-test-scenes';

type Vector3 = readonly [number, number, number];

/** Ray in the local Cartesian scene frame. The direction is normalized before measuring distance. */
export type SplatReferenceRay = {
  origin: readonly [number, number, number];
  direction: readonly [number, number, number];
  /** Inclusive lower distance in scene units. Defaults to zero. */
  tMin?: number;
  /** Inclusive upper distance in scene units. Defaults to positive infinity. */
  tMax?: number;
};

/** Support and compositing controls for the float64 ray oracle. */
export type SplatReferenceRayOptions = {
  /** Positive finite Mahalanobis radius. Defaults to the ray-grid support (3.33). */
  supportSigma?: number;
  /** Inclusive alpha threshold in [0, 1]. Defaults to 1 / 255. The packed cap word means 0.99. */
  minimumAlpha?: number;
  /** Stop the ordered walk below this transmittance in [0, 1]. Defaults to 1e-4. */
  transmittanceFloor?: number;
};

/** One accepted Gaussian maximum on a ray and its contribution to the segment. */
export type SplatReferenceRayResponse = {
  /** Zero-based input row. */
  row: number;
  /** Distance to the Gaussian maximum along the normalized ray. */
  t: number;
  /** Squared Mahalanobis distance at the maximum. */
  mahalanobisSquared: number;
  /** Opacity times the Gaussian at the maximum, capped at decimal 0.99 and rounded to float64. */
  alpha: number;
  /** Incoming transmittance times alpha. */
  weight: number;
  /** Transmittance just before this response, or one for a standalone response. */
  transmittanceBefore: number;
  /** Closed-form integral of the uncapped, unnormalized Gaussian density over the segment. */
  lineIntegral: number;
};

/** The ordered responses, full set of responses, and the two distinct segment products. */
export type SplatReferenceRayResult = {
  /** Front-to-back traversal, ascending distance then row, stopping below the transmittance floor. */
  responses: SplatReferenceRayResponse[];
  /** The same ordering and prefix weights with every accepted response retained. */
  allResponses: SplatReferenceRayResponse[];
  /** Sum of the ordered response weights. This retains opacity below transmittance precision. */
  opacity: number;
  /** Transmittance at the end of the ordered traversal, with early termination. */
  transmittance: number;
  /** Product of (1 - alpha) over all accepted responses, without termination. */
  segmentTransmittance: number;
  /** Sum of the line integrals for every row in support, regardless of peak distance and alpha. */
  densityIntegral: number;
};

type PreparedRay = Required<SplatReferenceRay>;
type SplatRow = {
  position: Vector3;
  scales: Vector3;
  rotation: readonly [number, number, number, number];
  opacity: number;
};
type EvaluatedResponse = {
  projection: NonNullable<ReturnType<typeof getSplatRayMetric>>['projection'];
  response: SplatReferenceRayResponse;
};

const REFERENCE_ID = 'splat-ray-reference';
const ERROR_FUNCTION_SERIES_LIMIT = Math.sqrt(1.5);
const INVERSE_SQUARE_ROOT_PI = 1 / Math.sqrt(Math.PI);
const NARROW_INTEGRAL_STEP = Math.sqrt(Number.EPSILON);

function getErrorFunctionSeries(value: number): number {
  // P(1/2, x^2): 1 + x^2/(3/2) + x^4/((3/2)(5/2)) + ... times the prefactor.
  const square = value * value;
  let term = 1;
  let sum = 1;
  for (let denominator = 1.5; term > Number.EPSILON * sum; denominator++) {
    term *= square / denominator;
    sum += term;
  }
  return 2 * INVERSE_SQUARE_ROOT_PI * value * Math.exp(-square) * sum;
}

function getPositiveErrorFunctionComplement(value: number): number {
  if (value < ERROR_FUNCTION_SERIES_LIMIT) return 1 - getErrorFunctionSeries(value);
  if (value >= 28) return 0; // Beyond the positive float64 range, including infinity.

  // Q(1/2, x^2), evaluated by the continued fraction for the upper incomplete gamma function.
  const square = value * value;
  let denominator = square + 0.5;
  let previousNumerator = Infinity;
  let inverseDenominator = 1 / denominator;
  let fraction = inverseDenominator;
  for (let index = 1; index <= 128; index++) {
    const coefficient = index * (0.5 - index);
    denominator += 2;
    previousNumerator = denominator + coefficient / previousNumerator;
    inverseDenominator = 1 / (denominator + coefficient * inverseDenominator);
    const factor = previousNumerator * inverseDenominator;
    fraction *= factor;
    if (Math.abs(factor - 1) <= Number.EPSILON) break;
  }
  return Math.exp(-square + Math.log(value * INVERSE_SQUARE_ROOT_PI * fraction));
}

/** Float64 error function, with odd symmetry, erf(±Infinity) = ±1, and NaN propagation. */
export function getErrorFunctionOnCPU(value: number): number {
  const magnitude = Math.abs(value);
  if (Number.isNaN(magnitude)) return NaN;
  if (magnitude < ERROR_FUNCTION_SERIES_LIMIT) return getErrorFunctionSeries(value);
  const positive = 1 - getPositiveErrorFunctionComplement(magnitude);
  return value < 0 ? -positive : positive;
}

function getErrorFunctionDifference(lower: number, upper: number): number {
  // Subtract complementary tails when both endpoints are on the same side of the peak.
  if (lower >= 0 && upper >= ERROR_FUNCTION_SERIES_LIMIT) {
    return getPositiveErrorFunctionComplement(lower) - getPositiveErrorFunctionComplement(upper);
  }
  if (upper <= 0 && -lower >= ERROR_FUNCTION_SERIES_LIMIT) {
    return getPositiveErrorFunctionComplement(-upper) - getPositiveErrorFunctionComplement(-lower);
  }
  return getErrorFunctionOnCPU(upper) - getErrorFunctionOnCPU(lower);
}

function readVector(column: ArrayLike<number>, row: number): Vector3 {
  return [column[row * 3], column[row * 3 + 1], column[row * 3 + 2]];
}

function validateSceneShape(scene: SplatReferenceScene): number {
  const rowCount = scene.opacities.length;
  for (const [name, stride, optional] of [
    ['positions', 3, false],
    ['scales', 3, false],
    ['rotations', 4, false],
    ['colors', 4, true],
    ['semanticIds', 1, true],
    ['mask', 1, true]
  ] as const) {
    const column = scene[name];
    if (optional && column === undefined) continue;
    if (column?.length !== rowCount * stride) {
      throw new Error(`${REFERENCE_ID} scene.${name} must have ${rowCount * stride} values`);
    }
  }
  return rowCount;
}

function readRow(scene: SplatReferenceScene, row: number): SplatRow | undefined {
  const position = readVector(scene.positions, row);
  const scales = readVector(scene.scales, row);
  const rotation = [
    scene.rotations[row * 4],
    scene.rotations[row * 4 + 1],
    scene.rotations[row * 4 + 2],
    scene.rotations[row * 4 + 3]
  ] as const;
  const opacity = scene.opacities[row];
  if (
    ![...position, ...scales, ...rotation, opacity].every(Number.isFinite) ||
    scales.some(scale => scale <= 0) ||
    rotation.every(component => component === 0) ||
    opacity < 0 ||
    opacity > 1
  ) {
    return undefined;
  }
  return {position, scales, rotation, opacity};
}

function prepareRay(ray: SplatReferenceRay): PreparedRay | undefined {
  const {origin, direction, tMin = 0, tMax = Infinity} = ray;
  if (
    !origin.every(Number.isFinite) ||
    !direction.every(Number.isFinite) ||
    direction.every(value => value === 0) ||
    !(tMin <= tMax)
  ) {
    return undefined;
  }
  return {origin, direction, tMin, tMax};
}

function validateSupportSigma(supportSigma: number): void {
  if (!(supportSigma > 0) || !Number.isFinite(supportSigma)) {
    throw new Error(`${REFERENCE_ID} supportSigma must be finite and positive`);
  }
}

function getRayOptions(options: SplatReferenceRayOptions): Required<SplatReferenceRayOptions> {
  const {
    supportSigma = GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA,
    minimumAlpha = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    transmittanceFloor = GPU_SPLAT_TRANSMITTANCE_FLOOR
  } = options;
  validateSupportSigma(supportSigma);
  for (const [name, value] of Object.entries({minimumAlpha, transmittanceFloor})) {
    if (!(value >= 0 && value <= 1)) throw new Error(`${REFERENCE_ID} ${name} must be in [0, 1]`);
  }
  return {
    supportSigma,
    minimumAlpha: getSplatReferenceThreshold(minimumAlpha),
    transmittanceFloor
  };
}

function getLineIntegral(
  peakDensity: number,
  t: number,
  deviation: number,
  ray: PreparedRay
): number {
  if (ray.tMin === ray.tMax || peakDensity === 0) return 0;
  const argumentScale = Math.SQRT1_2 / deviation;
  const width = ray.tMax - ray.tMin;
  const lower = (ray.tMin - t) * argumentScale;
  const midpoint = (ray.tMin - t + width / 2) * argumentScale;
  // For exp(-x²), the midpoint rule's first relative correction is
  // (2 * midpoint² - 1) * step² / 12. Use it only when that correction is below rounding.
  if (width * argumentScale * Math.max(1, Math.abs(midpoint)) <= NARROW_INTEGRAL_STEP) {
    return peakDensity * Math.exp(-(midpoint ** 2)) * width;
  }
  const upper = (ray.tMax - t) * argumentScale;
  return (
    peakDensity * deviation * Math.sqrt(Math.PI / 2) * getErrorFunctionDifference(lower, upper)
  );
}

function evaluateRow(
  row: number,
  splat: SplatRow,
  ray: PreparedRay,
  options: Required<SplatReferenceRayOptions>
): {lineIntegral: number; accepted?: EvaluatedResponse} | undefined {
  const metric = getSplatRayMetric(splat, ray, options.supportSigma);
  if (!metric) return undefined;
  const {t, mahalanobisSquared, deviation, inSegment, projection} = metric;
  if (!Number.isFinite(t) || !Number.isFinite(mahalanobisSquared) || !(deviation > 0)) {
    return undefined;
  }

  const peakDensity = splat.opacity * Math.exp(-0.5 * mahalanobisSquared);
  const alpha = Math.min(GPU_SPLAT_MAXIMUM_ALPHA, peakDensity);
  const lineIntegral = getLineIntegral(peakDensity, t, deviation, ray);
  if (!inSegment || alpha < options.minimumAlpha) return {lineIntegral};

  return {
    lineIntegral,
    accepted: {
      projection,
      response: {
        row,
        t,
        mahalanobisSquared,
        alpha,
        weight: alpha,
        transmittanceBefore: 1,
        lineIntegral
      }
    }
  };
}

/**
 * Returns a standalone response with incoming transmittance one. Masked and invalid rows are
 * ignored. The normalized direction defines distance, and the support, alpha and segment tests
 * are inclusive. A ray with zero or nonfinite direction, nonfinite origin, or NaN or reversed
 * bounds has no response. Explicit infinite bounds are useful for full-line oracles.
 */
export function getSplatRayResponseOnCPU(
  scene: SplatReferenceScene,
  row: number,
  ray: SplatReferenceRay,
  options: SplatReferenceRayOptions = {}
): SplatReferenceRayResponse | undefined {
  const rowCount = validateSceneShape(scene);
  const prepared = prepareRay(ray);
  if (
    !prepared ||
    !Number.isInteger(row) ||
    row < 0 ||
    row >= rowCount ||
    scene.mask?.[row] === 0
  ) {
    return undefined;
  }
  const splat = readRow(scene, row);
  return splat && evaluateRow(row, splat, prepared, getRayOptions(options))?.accepted?.response;
}

/**
 * Runs the brute-force ray model over every unmasked, valid scene row in float64.
 * Bounds are inclusive for responses. A point segment integrates to zero. A row in support
 * contributes its closed-form segment integral even if its maximum is outside the segment or
 * below the alpha threshold. Invalid rays produce zero opacity and density and unit transmittance.
 * A capped response uses the decimal factors 0.99 for weight and 0.01 for attenuation.
 */
export function castSplatRayOnCPU(
  scene: SplatReferenceScene,
  ray: SplatReferenceRay,
  options: SplatReferenceRayOptions = {}
): SplatReferenceRayResult {
  const rowCount = validateSceneShape(scene);
  const prepared = prepareRay(ray);
  const allResponses: SplatReferenceRayResponse[] = [];
  const responses: SplatReferenceRayResponse[] = [];
  let opacity = 0;
  let transmittance = 1;
  let segmentTransmittance = 1;
  let densityIntegral = 0;
  if (prepared) {
    const resolved = getRayOptions(options);
    const accepted: EvaluatedResponse[] = [];
    for (let row = 0; row < rowCount; row++) {
      if (scene.mask?.[row] === 0) continue;
      const splat = readRow(scene, row);
      if (!splat) continue;
      const evaluation = evaluateRow(row, splat, prepared, resolved);
      if (!evaluation) continue;
      densityIntegral += evaluation.lineIntegral;
      if (evaluation.accepted) accepted.push(evaluation.accepted);
    }
    accepted.sort(
      (first, second) =>
        compareSplatRayProjections(first.projection, second.projection) ||
        first.response.row - second.response.row
    );
    let terminated = false;
    for (const {response} of accepted) {
      response.transmittanceBefore = segmentTransmittance;
      if (response.alpha === GPU_SPLAT_MAXIMUM_ALPHA) {
        const capped = getSplatCappedVisit(segmentTransmittance);
        response.weight = capped.weight;
        segmentTransmittance = capped.transmittance;
      } else {
        response.weight = segmentTransmittance * response.alpha;
        segmentTransmittance *= 1 - response.alpha;
      }
      allResponses.push(response);
      if (terminated) continue;

      responses.push({...response});
      opacity += response.weight;
      const floor = resolved.transmittanceFloor;
      // Account for one rounded subtraction and multiplication per visited response.
      const uncertainty =
        responses.length *
        Math.max(Number.MIN_VALUE, 4 * Number.EPSILON * Math.max(segmentTransmittance, floor));
      if (floor > 0 && Math.abs(segmentTransmittance - floor) <= uncertainty) {
        const exact = getSplatTransmittanceAtFloor(responses, floor);
        segmentTransmittance = exact.transmittance;
        terminated = exact.belowFloor;
      } else {
        terminated = segmentTransmittance < floor;
      }
      transmittance = segmentTransmittance;
    }
  }
  return {
    responses,
    allResponses,
    opacity: Math.min(1, opacity),
    transmittance,
    segmentTransmittance,
    densityIntegral
  };
}

/**
 * Selects the expected, median, first-surface and maximum-weight depths of an ordered ray cast.
 * A missing product is undefined. All products require a positive visit and final ordered opacity
 * at least `minimumOpacity` (default 1 / 255). Median and first surface use the first positive
 * visit reaching 0.5 or `firstSurfaceOpacity` (default 0.5), respectively. Maximum-weight ties
 * retain the first visit. Tests of opacity compare against the exact transmittance complement:
 * the packed cap word means decimal 0.99, and an opacity threshold of one or more is unreachable.
 * A visit whose published float64 weight underflows to zero cannot select a depth.
 */
export function getSplatRayDepthsOnCPU(
  {responses}: Pick<SplatReferenceRayResult, 'responses'>,
  {
    minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    firstSurfaceOpacity = GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY
  }: {minimumOpacity?: number; firstSurfaceOpacity?: number} = {}
): {expected?: number; median?: number; firstSurface?: number; maximumWeight?: number} {
  const selected = selectSplatRayDepthResponses(responses, minimumOpacity, firstSurfaceOpacity);
  if (!selected) return {};

  let totalWeight = 0;
  let weightedDepth = 0;
  for (const {t, weight} of responses) {
    totalWeight += weight;
    weightedDepth += weight * t;
  }
  const expected = weightedDepth / totalWeight;
  return {
    expected: Number.isFinite(expected) ? expected : undefined,
    median: selected.median?.t,
    firstSurface: selected.firstSurface?.t,
    maximumWeight: selected.maximumWeight.t
  };
}

/**
 * Builds the support-box CSR from float64 inputs, with x fastest, then y, then z. Invalid unmasked rows
 * are counted, and masked rows are skipped before validation. Bounds use the floor and clamp
 * rule from the design, including a box that touches the lower grid edge. On overflow, retain
 * pairs in scene row order and then cell order, with ascending rows per cell. The returned
 * pair array has the requested capacity (or exactly the required count when capacity is omitted).
 */
export function computeSplatRayGridOnCPU(
  scene: SplatReferenceScene,
  settings: GPUSplatRayGridSettings,
  dimensions: readonly [number, number, number],
  options: {pairCapacity?: number} = {}
): {
  cellOffsets: Uint32Array;
  sceneRows: Uint32Array;
  count: number;
  requiredCount: number;
  overflow: number;
  invalidCount: number;
} {
  const rowCount = validateSceneShape(scene);
  const {origin, cellSize, supportSigma = GPU_SPLAT_RAY_DEFAULT_SUPPORT_SIGMA} = settings;
  const {pairCapacity} = options;
  const [columns, rows, layers] = dimensions;
  const cellCount = columns * rows * layers;
  if (
    !dimensions.every(dimension => Number.isInteger(dimension) && dimension > 0) ||
    cellCount >= 0xffffffff
  ) {
    throw new Error(
      `${REFERENCE_ID} dimensions must be positive integers with fewer than 4294967295 cells`
    );
  }
  if (!origin.every(Number.isFinite) || !(cellSize > 0) || !Number.isFinite(cellSize)) {
    throw new Error(
      `${REFERENCE_ID} origin must be finite and cellSize must be finite and positive`
    );
  }
  validateSupportSigma(supportSigma);
  if (
    pairCapacity !== undefined &&
    (!Number.isInteger(pairCapacity) || pairCapacity < 0 || pairCapacity > 0xffffffff)
  ) {
    throw new Error(`${REFERENCE_ID} pairCapacity must be an integer in [0, 4294967295]`);
  }

  const cells: number[][] = Array.from({length: cellCount}, () => []);
  const pairLimit = pairCapacity ?? 0xffffffff;
  let count = 0;
  let requiredCount = 0;
  let invalidCount = 0;
  for (let row = 0; row < rowCount; row++) {
    if (scene.mask?.[row] === 0) continue;
    const splat = readRow(scene, row);
    if (!splat) {
      invalidCount++;
      continue;
    }
    const ranges = getSplatSupportCellRanges(splat, origin, cellSize, supportSigma, dimensions);
    if (!ranges) continue;
    const [horizontal, vertical, depth] = ranges;
    requiredCount +=
      (horizontal[1] - horizontal[0] + 1) *
      (vertical[1] - vertical[0] + 1) *
      (depth[1] - depth[0] + 1);
    for (let layer = depth[0]; layer <= depth[1] && count < pairLimit; layer++) {
      for (let line = vertical[0]; line <= vertical[1] && count < pairLimit; line++) {
        for (let column = horizontal[0]; column <= horizontal[1] && count < pairLimit; column++) {
          cells[column + columns * (line + rows * layer)].push(row);
          count++;
        }
      }
    }
  }

  const cellOffsets = new Uint32Array(cellCount + 1);
  const sceneRows = new Uint32Array(pairCapacity ?? count);
  for (const [cell, listedRows] of cells.entries()) {
    sceneRows.set(listedRows, cellOffsets[cell]);
    cellOffsets[cell + 1] = cellOffsets[cell] + listedRows.length;
  }
  return {
    cellOffsets,
    sceneRows,
    count,
    requiredCount,
    overflow: Number(count < requiredCount),
    invalidCount
  };
}

/**
 * Builds a CSR on the geometry a GPU fixture actually uploads. Use the returned scene for the
 * upload and ray oracle, and the returned parameter words and lists for the grid upload.
 */
export function packSplatRayGridReferenceForGPU(
  scene: SplatReferenceScene,
  settings: GPUSplatRayGridSettings,
  dimensions: readonly [number, number, number],
  options: {pairCapacity?: number} = {}
) {
  const packedScene = packSplatTestScene(scene);
  const parameters = getGPUSplatRayGridParameterValues(settings);
  const packedSettings = {
    origin: [parameters[0], parameters[1], parameters[2]] as const,
    cellSize: parameters[3],
    supportSigma: parameters[4]
  };
  return {
    scene: packedScene,
    settings: packedSettings,
    parameters,
    lists: computeSplatRayGridOnCPU(packedScene, packedSettings, dimensions, options)
  };
}
