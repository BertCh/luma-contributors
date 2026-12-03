// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** A planar track on the CPU, in binary64. */
export type BrownianBridgeTrack = {
  /** Fix x coordinates. */
  x: ArrayLike<number>;
  /** Fix y coordinates. */
  y: ArrayLike<number>;
  /** Strictly increasing fix times, in the unit the variance is per. */
  times: ArrayLike<number>;
};

/** Options of {@link estimateBrownianMotionVariance}. */
export type BrownianMotionVarianceOptions = {
  /**
   * Standard deviation of the location error, in the unit of `x` and `y`: one number for every fix,
   * or one per fix. Defaults to 0.
   */
  locationError?: number | ArrayLike<number>;
};

/** Options of {@link estimateWindowedBrownianMotionVariance}. */
export type WindowedBrownianMotionVarianceOptions = BrownianMotionVarianceOptions & {
  /** Number of fixes per window. Defaults to 31. Windows are centred and clamped to the track ends. */
  windowSize?: number;
};

/** A motion variance estimate and its optimization diagnostic. */
export type BrownianMotionVarianceEstimate = {
  motionVariance: number;
  status: {
    /** True when the returned estimate is exactly the nonnegative lower bound, zero. */
    lowerBoundReached: boolean;
  };
};

/** Sliding-window estimates and the diagnostic for each segment's window. */
export type WindowedBrownianMotionVarianceEstimate = {
  motionVariances: Float64Array;
  segmentStatus: BrownianMotionVarianceEstimate['status'][];
};

/** Settings for the sliding-window BIC fit. */
export type DynamicBrownianMotionVarianceOptions = BrownianMotionVarianceOptions & {
  /** Odd number of fixes per full window, in [7, 127]. Defaults to 31. */
  windowSize?: number;
  /**
   * Odd minimum fix count on either side of a split, counting the shared breakpoint on both sides.
   * In [3, floor((windowSize - 1) / 2)]. Defaults to the largest admissible odd margin up to 11.
   */
  margin?: number;
};

/** Brownian motion variance after sliding-window change-point selection. */
export type DynamicBrownianMotionVarianceEstimate = {
  /** One variance per segment, in length squared per time unit. NaN where validity is zero. */
  motionVariances: Float64Array;
  /** One flag per segment. One requires full available window coverage and all fits usable. */
  validity: Uint32Array;
  /** One zero-based fix row per full window, or 0xffffffff when no split was selected. */
  windowChangePointRows: Uint32Array;
  status: {
    /** Number of full windows without a determinate BIC decision. */
    invalidCount: number;
  };
};

const GRID_POINT_COUNT = 160;
const REFINEMENT_COUNT = 80;
// The CPU fit considers O(windowSize) candidate splits, each with a likelihood over the window.
const MAXIMUM_DYNAMIC_WINDOW_SIZE = 127;
const MISSING_CHANGE_POINT_ROW = 0xffffffff;

function getError(locationError: number | ArrayLike<number> | undefined, index: number): number {
  if (locationError === undefined) {
    return 0;
  }
  return typeof locationError === 'number' ? locationError : locationError[index];
}

/**
 * Log-likelihood terms of the historical leave-one-out estimator in the manner of
 * Horne, Garton, Krone and Lewis (Ecology 88, 2007): every second fix `i` (1, 3, 5, ...) is
 * predicted from the fixes `i - 1` and `i + 1`. With `T = t[i+1] - t[i-1]` and
 * `alpha = (t[i] - t[i-1]) / T` the prediction is the point at fraction `alpha` of the chord, and
 * the observed fix has the isotropic bivariate normal density with variance
 * `s^2 = T alpha (1 - alpha) sigma^2 + (1 - alpha)^2 delta[i-1]^2 + alpha^2 delta[i+1]^2 + delta[i]^2`.
 *
 * The last term, `delta[i]^2`, is the location error of the predicted fix itself: the residual is
 * between two observed positions, and the observed fix `i` carries its own error. The bridge
 * variance in Horne et al. and Kranstauber et al. stops at the first three terms, which
 * describe the true position. The dynamic fit selects this endpoint-error likelihood. With a location
 * error above 0 this estimator therefore returns a smaller motion variance than those packages
 * would for the same input; with a location error of 0 the two forms are the same.
 */
function getVarianceTerms(
  track: BrownianBridgeTrack,
  locationError: number | ArrayLike<number> | undefined,
  first: number,
  last: number,
  includePredictedFixError = true
) {
  const terms: {weight: number; errorVariance: number; squaredResidual: number}[] = [];
  for (let index = first + 1; index + 1 <= last; index += 2) {
    const span = track.times[index + 1] - track.times[index - 1];
    const alpha = (track.times[index] - track.times[index - 1]) / span;
    const expectedX = track.x[index - 1] + alpha * (track.x[index + 1] - track.x[index - 1]);
    const expectedY = track.y[index - 1] + alpha * (track.y[index + 1] - track.y[index - 1]);
    const errorBefore = getError(locationError, index - 1);
    const errorAfter = getError(locationError, index + 1);
    const endpointErrorVariance =
      (1 - alpha) ** 2 * errorBefore ** 2 + alpha ** 2 * errorAfter ** 2;
    terms.push({
      weight: span * alpha * (1 - alpha),
      errorVariance: includePredictedFixError
        ? endpointErrorVariance + getError(locationError, index) ** 2
        : endpointErrorVariance,
      squaredResidual: (track.x[index] - expectedX) ** 2 + (track.y[index] - expectedY) ** 2
    });
  }
  return terms;
}

function getLogLikelihood(
  terms: ReturnType<typeof getVarianceTerms>,
  motionVariance: number
): number {
  let total = 0;
  for (const {weight, errorVariance, squaredResidual} of terms) {
    const variance = weight * motionVariance + errorVariance;
    if (!(variance > 0) || !Number.isFinite(variance)) {
      return -Infinity;
    }
    total += -Math.log(2 * Math.PI * variance) - squaredResidual / (2 * variance);
  }
  return total;
}

/** L(second) - L(first), retaining small changes that disappear in absolute log-likelihoods. */
function getLogLikelihoodDifference(
  terms: ReturnType<typeof getVarianceTerms>,
  first: number,
  second: number
): number {
  let total = 0;
  for (const {weight, errorVariance, squaredResidual} of terms) {
    const variance = weight * first + errorVariance;
    const nextVariance = weight * second + errorVariance;
    if (!(variance > 0) || !(nextVariance > 0)) {
      return getLogLikelihood(terms, second) - getLogLikelihood(terms, first);
    }
    const change = (weight * (second - first)) / variance;
    if (Math.abs(change) >= 0.01) {
      // Do not cancel x against -x for large variance ratios: the remaining logarithm is
      // the entire penalty for a zero residual with a very small location error.
      total +=
        Math.log(variance) -
        Math.log(nextVariance) +
        (squaredResidual === 0
          ? 0
          : (squaredResidual / variance - squaredResidual / nextVariance) / 2);
      continue;
    }
    // x - log1p(x) starts at x^2 / 2. Subtracting the two directly would erase the
    // likelihood gain of a positive optimum very near the nonnegative boundary.
    const logarithmRemainder =
      Math.abs(change) < 0.01
        ? change *
          change *
          (1 / 2 +
            change *
              (-1 / 3 +
                change *
                  (1 / 4 +
                    change * (-1 / 5 + change * (1 / 6 + change * (-1 / 7 + change * (1 / 8)))))))
        : change - Math.log1p(change);
    const residualExcess = (squaredResidual - 2 * variance) / (2 * variance);
    total += logarithmRemainder + ((residualExcess - change) * change) / (1 + change);
  }
  return total;
}

/** Maximum-likelihood motion variance of the given terms, by a log-spaced scan then golden section. */
function maximizeLikelihood(
  terms: ReturnType<typeof getVarianceTerms>
): BrownianMotionVarianceEstimate {
  if (
    terms.length === 0 ||
    terms.some(
      ({weight, errorVariance, squaredResidual}) =>
        !Number.isFinite(weight) ||
        weight <= 0 ||
        !Number.isFinite(errorVariance) ||
        errorVariance < 0 ||
        !Number.isFinite(squaredResidual) ||
        squaredResidual < 0
    )
  ) {
    return {motionVariance: NaN, status: {lowerBoundReached: false}};
  }
  // A zero-error, zero-residual bridge has unbounded density as motion tends to
  // zero. Other zero-error bridges must also have zero residual: any positive
  // residual instead contributes a dominating negative inverse-variance term.
  const zeroErrorTerms = terms.filter(term => term.errorVariance === 0);
  if (zeroErrorTerms.length > 0 && zeroErrorTerms.every(term => term.squaredResidual === 0)) {
    return {motionVariance: 0, status: {lowerBoundReached: true}};
  }
  // Scale of the answer: the closed form of the error-free estimator,
  // sigma^2 = mean(r^2 / (2 w)), which is exact when every location error is 0.
  let scale = 0;
  for (const {weight, squaredResidual} of terms) {
    scale += squaredResidual / (2 * weight);
  }
  scale = scale / terms.length;
  if (!Number.isFinite(scale)) {
    return {motionVariance: NaN, status: {lowerBoundReached: false}};
  }
  if (scale === 0) {
    return {motionVariance: 0, status: {lowerBoundReached: true}};
  }
  if (terms.every(term => term.errorVariance === 0)) {
    return {motionVariance: scale, status: {lowerBoundReached: false}};
  }
  // Heterogeneous errors can produce separate peaks many orders of magnitude apart. Include
  // each term's error transition and positive optimum instead of bracketing only the mean scale.
  const scales = new Set([scale]);
  for (const {weight, errorVariance, squaredResidual} of terms) {
    for (const candidate of [
      errorVariance / weight,
      (squaredResidual / 2 - errorVariance) / weight
    ]) {
      if (candidate > 0 && Number.isFinite(candidate)) scales.add(candidate);
    }
  }
  const candidates = new Set<number>([0]);
  const intervals = [...scales]
    .map(value => [Math.log(value) - 12, Math.log(value) + 6])
    .sort((first, second) => first[0] - second[0]);
  const merged: number[][] = [];
  for (const interval of intervals) {
    const previous = merged[merged.length - 1];
    if (previous && interval[0] <= previous[1]) previous[1] = Math.max(previous[1], interval[1]);
    else merged.push([...interval]);
  }
  for (const [lowest, highest] of merged) {
    const count = Math.ceil((highest - lowest) / (18 / (GRID_POINT_COUNT - 1)));
    for (let index = 0; index <= count; index++) {
      const candidate = Math.exp(lowest + ((highest - lowest) * index) / count);
      if (Number.isFinite(candidate)) candidates.add(candidate);
    }
  }
  const grid = [...candidates].sort((first, second) => first - second);
  let best = NaN;
  const consider = (candidate: number) => {
    if (
      Number.isFinite(getLogLikelihood(terms, candidate)) &&
      (Number.isNaN(best) || getLogLikelihoodDifference(terms, best, candidate) > 0)
    )
      best = candidate;
  };
  for (const candidate of grid) consider(candidate);
  const ratio = (Math.sqrt(5) - 1) / 2;
  for (let index = 0; index < grid.length - 1; index++) {
    // The first interval can contain a maximum even when its positive sample loses to zero.
    // Always refine it before declaring that the nonnegative boundary won.
    if (
      index !== 0 &&
      (getLogLikelihoodDifference(terms, grid[index - 1], grid[index]) < 0 ||
        getLogLikelihoodDifference(terms, grid[index], grid[index + 1]) > 0)
    )
      continue;
    const fromZero = index === 0 || grid[index - 1] === 0;
    let low = fromZero ? 0 : Math.log(grid[index - 1]);
    let high = fromZero ? grid[index + 1] : Math.log(grid[index + 1]);
    const getVariance = (value: number) => (fromZero ? value : Math.exp(value));
    for (let iteration = 0; iteration < REFINEMENT_COUNT; iteration++) {
      const left = high - ratio * (high - low);
      const right = low + ratio * (high - low);
      if (getLogLikelihoodDifference(terms, getVariance(left), getVariance(right)) > 0) low = left;
      else high = right;
    }
    consider(getVariance(0.5 * (low + high)));
  }
  return {motionVariance: best, status: {lowerBoundReached: best === 0}};
}

/**
 * Maximum-likelihood Brownian motion variance of one track (units of length squared per time
 * unit), in the manner of Horne et al. (2007): the variance that best predicts every second fix
 * from its two neighbours. The estimate is the input of {@link GPUBrownianBridgeUtilization}
 * (`motionVariances`). With a zero location error it equals
 * `mean(r^2 / (2 T alpha (1 - alpha)))` over the predicted fixes, which the tests use as a closed
 * form.
 *
 * With a location error the likelihood variance includes the predicted fix's own error
 * (`+ delta[i]^2`, see the terms above), so the estimate is lower than one from the three-term
 * bridge variance of `BBMM` and `move`. On a simulated random walk of true variance 15 with a
 * location error of 20 on every fix this form returned 15.6 and the three-term form 28.5 (review
 * of 2026-11-10, a binary64 script).
 *
 * This is a CPU, binary64 helper. The optimizer uses a log-spaced scan followed by golden-section
 * refinement.
 *
 * @returns The variance, or NaN when there are fewer than three fixes, unusable terms (including
 * non-finite coordinates, times or location errors), or no finite likelihood candidate.
 */
export function estimateBrownianMotionVariance(
  track: BrownianBridgeTrack,
  options: BrownianMotionVarianceOptions = {}
): number {
  return estimateBrownianMotionVarianceWithStatus(track, options).motionVariance;
}

/**
 * The same estimator as {@link estimateBrownianMotionVariance}, including the exact zero
 * candidate. `status.lowerBoundReached` reports whether zero was selected. With fewer than
 * three fixes or unusable terms/likelihoods the estimate is NaN and the flag is false.
 */
export function estimateBrownianMotionVarianceWithStatus(
  track: BrownianBridgeTrack,
  options: BrownianMotionVarianceOptions = {}
): BrownianMotionVarianceEstimate {
  return maximizeLikelihood(
    getVarianceTerms(track, options.locationError, 0, track.times.length - 1)
  );
}

/**
 * Brownian motion variance per segment from a sliding window, the variance input of a dynamic
 * Brownian bridge (Kranstauber et al., 2012) without its change-point step: segment `j` (from fix
 * `j` to fix `j + 1`) takes the variance estimated by {@link estimateBrownianMotionVariance} on a
 * window of `windowSize` fixes centred on it. Windows are shifted to stay inside the track, and a
 * track shorter than the window uses the whole track.
 *
 * Use {@link estimateDynamicBrownianMotionVariance} to compare split windows with BIC.
 *
 * @returns One value per segment (`times.length - 1`), NaN where a window has fewer than three fixes.
 */
export function estimateWindowedBrownianMotionVariance(
  track: BrownianBridgeTrack,
  options: WindowedBrownianMotionVarianceOptions = {}
): Float64Array {
  return computeWindowedMotionVariances(track, options);
}

/** Windowed estimates with the zero-bound diagnostic for each segment, in segment order. */
export function estimateWindowedBrownianMotionVarianceWithStatus(
  track: BrownianBridgeTrack,
  options: WindowedBrownianMotionVarianceOptions = {}
): WindowedBrownianMotionVarianceEstimate {
  const segmentStatus: BrownianMotionVarianceEstimate['status'][] = [];
  return {
    motionVariances: computeWindowedMotionVariances(track, options, segmentStatus),
    segmentStatus
  };
}

function computeWindowedMotionVariances(
  track: BrownianBridgeTrack,
  options: WindowedBrownianMotionVarianceOptions,
  segmentStatus?: BrownianMotionVarianceEstimate['status'][]
): Float64Array {
  const fixCount = track.times.length;
  const windowSize = Math.min(options.windowSize ?? 31, fixCount);
  const variances = new Float64Array(Math.max(fixCount - 1, 0));
  for (let segment = 0; segment < variances.length; segment++) {
    const first = Math.min(
      Math.max(segment + 1 - Math.floor(windowSize / 2), 0),
      fixCount - windowSize
    );
    const estimate = maximizeLikelihood(
      getVarianceTerms(track, options.locationError, first, first + windowSize - 1)
    );
    variances[segment] = estimate.motionVariance;
    segmentStatus?.push(estimate.status);
  }
  return variances;
}

/**
 * Fits a single variance or a pair of variances per full sliding window, following the break
 * search of Kranstauber et al. (2012), DOI 10.1111/j.1365-2656.2012.01955.x. Each candidate
 * partitions the same independent leave-one-out residuals at a shared endpoint. The split wins
 * only when twice its log-likelihood gain exceeds log(window fix count), the BIC penalty for one
 * extra variance used by `move`. Equal scores keep the earlier split. The location-error
 * contribution to each likelihood is from the bridge endpoints (equations 1–2).
 *
 * Only segments between a window's two margin boundaries get its estimate. Their arithmetic
 * mean is published when the segment has the maximum coverage possible on the track, and every
 * covering window has a usable fit. Tracks shorter than the window have no estimates. A window
 * loses its coverage and increments `status.invalidCount` if a pooled or admissible split fit
 * has an unbounded likelihood or a nonfinite fit or score. Where the optimizer forms its
 * initial estimate, the sum of squared residuals divided individually by twice their bridge
 * weights must be at most `Number.MAX_VALUE`, even when the mean would fit in binary64.
 */
export function estimateDynamicBrownianMotionVariance(
  track: BrownianBridgeTrack,
  options: DynamicBrownianMotionVarianceOptions = {}
): DynamicBrownianMotionVarianceEstimate {
  const id = 'dynamic-brownian-motion-variance';
  const windowSize = options.windowSize ?? 31;
  validateCapacity(id, 'windowSize', windowSize, 7, MAXIMUM_DYNAMIC_WINDOW_SIZE);
  validateRequirement(id, windowSize % 2 === 1, 'windowSize must be odd');
  const maximumMargin = (windowSize - 1) / 2;
  const defaultMarginLimit = Math.min(11, maximumMargin);
  const margin = options.margin ?? defaultMarginLimit - ((defaultMarginLimit + 1) % 2);
  validateCapacity(id, 'margin', margin, 3, maximumMargin);
  validateRequirement(id, margin % 2 === 1, 'margin must be odd');
  const {locationError} = options;
  const fixCount = track.times.length;
  validateViewLength(id, 'track.x', track.x, fixCount);
  validateViewLength(id, 'track.y', track.y, fixCount);
  if (locationError !== undefined && typeof locationError !== 'number') {
    validateViewLength(id, 'locationError', locationError, fixCount);
  }

  const segmentCount = Math.max(0, fixCount - 1);
  const motionVariances = new Float64Array(segmentCount);
  const validity = new Uint32Array(segmentCount);
  const coverage = new Uint32Array(segmentCount);
  const windowCount = Math.max(0, fixCount - windowSize + 1);
  const windowChangePointRows = new Uint32Array(windowCount).fill(MISSING_CHANGE_POINT_ROW);
  const maximumCoverage = Math.min(windowCount, windowSize - 2 * margin + 1);
  let invalidCount = 0;

  for (let first = 0; first < windowCount; first++) {
    const last = first + windowSize - 1;
    const fit = fitDynamicVarianceWindow(track, locationError, first, last, margin);
    if (!fit) {
      invalidCount++;
      continue;
    }
    const {changePoint, beforeVariance, afterVariance} = fit;
    windowChangePointRows[first] = changePoint;
    for (let segment = first + margin - 1; segment <= last - margin; segment++) {
      const estimate = segment < changePoint ? beforeVariance : afterVariance;
      coverage[segment]++;
      // Compute the mean directly so a sum of finite variances cannot overflow.
      motionVariances[segment] += (estimate - motionVariances[segment]) / coverage[segment];
    }
  }
  for (let segment = 0; segment < segmentCount; segment++) {
    if (maximumCoverage > 0 && coverage[segment] === maximumCoverage) validity[segment] = 1;
    else motionVariances[segment] = NaN;
  }
  return {motionVariances, validity, windowChangePointRows, status: {invalidCount}};
}

function fitDynamicVarianceWindow(
  track: BrownianBridgeTrack,
  locationError: BrownianMotionVarianceOptions['locationError'],
  first: number,
  last: number,
  margin: number
) {
  // Check every fix and edge: the likelihood uses adjacent triples, and their total time spans
  // may still be positive even when one adjacent step is not strictly increasing.
  for (let row = first; row <= last; row++) {
    const time = track.times[row];
    const error = getError(locationError, row);
    if (
      !Number.isFinite(track.x[row]) ||
      !Number.isFinite(track.y[row]) ||
      !Number.isFinite(time) ||
      (row > first && !(time > track.times[row - 1])) ||
      !Number.isFinite(error) ||
      error < 0
    ) {
      return undefined;
    }
  }
  const terms = getVarianceTerms(track, locationError, first, last, false);
  const pooledVariance = maximizeLikelihood(terms).motionVariance;
  if (
    !Number.isFinite(pooledVariance) ||
    (pooledVariance === 0 && terms.some(term => term.errorVariance === 0))
  ) {
    return undefined;
  }
  const fit = {
    changePoint: MISSING_CHANGE_POINT_ROW,
    beforeVariance: pooledVariance,
    afterVariance: pooledVariance
  };
  let bestGain = Math.log(last - first + 1) / 2;
  // Zero-based even offsets are bridge endpoints, so both sides use the pooled residual parity.
  for (let offset = margin - 1; offset <= last - first - margin + 1; offset += 2) {
    const before = terms.slice(0, offset / 2);
    const after = terms.slice(offset / 2);
    const beforeVariance = maximizeLikelihood(before).motionVariance;
    const afterVariance = maximizeLikelihood(after).motionVariance;
    if (
      !Number.isFinite(beforeVariance) ||
      !Number.isFinite(afterVariance) ||
      (beforeVariance === 0 && before.some(term => term.errorVariance === 0)) ||
      (afterVariance === 0 && after.some(term => term.errorVariance === 0))
    ) {
      return undefined;
    }
    const gain =
      getLogLikelihoodDifference(before, pooledVariance, beforeVariance) +
      getLogLikelihoodDifference(after, pooledVariance, afterVariance);
    if (!Number.isFinite(gain)) return undefined;
    if (gain > bestGain) {
      bestGain = gain;
      fit.changePoint = first + offset;
      fit.beforeVariance = beforeVariance;
      fit.afterVariance = afterVariance;
    }
  }
  return fit;
}
