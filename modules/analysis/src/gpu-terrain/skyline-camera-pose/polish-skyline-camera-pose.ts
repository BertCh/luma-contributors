// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {solveCPUEquilibratedSystem} from '../../analysis-core/kernels/cpu-equilibrated-solve';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  clampSkylineCameraState,
  createSkylineColumnEvaluator,
  getSkylineCameraPose,
  RADIANS_PER_DEGREE,
  SKYLINE_POSE_PARAMETER_COUNT,
  toSkylineCameraState,
  wrapSkylineAngle,
  type SkylineCameraModel
} from './skyline-camera-model';
import {
  getSkylineGridPose,
  MAXIMUM_EXACT_SKYLINE_COUNT,
  MINIMUM_SKYLINE_COLUMNS,
  SKYLINE_CAMERA_POSE_ID,
  SKYLINE_PARAMETER_SLOTS,
  validateSkylineGrid,
  validateSkylineHorizon,
  validateSkylineParameters,
  type GPUSkylineCameraPoseGrid,
  type SkylineCameraPose
} from './skyline-camera-pose-parameters';

export type SkylineCameraPosePolishInput = {
  grid: GPUSkylineCameraPoseGrid;
  /** The same packed settings and input arrays used in the GPU submission. */
  parameters: Float32Array;
  skylineRows: Float32Array;
  horizonAngles: Float32Array;
  azimuthCount: number;
  /** Per-yaw minimum grid costs from the same submission. */
  yawCosts: Float32Array;
  /** Optional per-yaw winning IDs from the same submission. Seeds distinct yaw minima first. */
  yawBestIds?: Uint32Array;
  /** Ranked compact IDs and scalar status from the same submission. */
  candidates: {ids: Uint32Array; count: number; overflow: number};
  /** Total number of attempted LM steps across all seeds. Defaults to 64. */
  maximumIterations?: number;
  /** Residual noise scale in image-row pixels for both robust stages. Defaults to 1. */
  residualScalePixels?: number;
  /** Radius of the winning seed’s yaw basin for confidence, in degrees. Defaults to 8. */
  sidelobeExclusionDegrees?: number;
};

export type SkylineCameraPoseConfidence = {
  /** Heuristic score in [0, 1] based on peak prominence, ambiguity, support and covariance. */
  score: number;
  /** (Mean sidelobe cost - basin minimum) / sidelobe standard deviation. NaN when unavailable. */
  peakToSidelobeRatio: number;
  /** Best distinct refined yaw support divided by winning support. Zero for one completed mode,
   * or NaN while any seed is unfinished or unvisited. */
  modeRatio: number;
  /** Fraction of observed columns with nonzero Tukey weight at the returned pose. */
  inlierFraction: number;
  /** Correlation-adjusted local weighted covariance in degrees squared, row-major [yaw, pitch, roll, horizontal FOV].
   * Null if the four-parameter observation geometry is singular or there are too few inliers. */
  covariance: Float64Array | null;
};

export type SkylineCameraPosePolishResult = {
  pose: SkylineCameraPose | null;
  confidence: SkylineCameraPoseConfidence;
  status: {
    iterationCount: number;
    /** One if every usable live seed completed both robust stages and the budget skipped no seeds. */
    converged: number;
    iterationLimitReached: number;
    /** One when capacity of the GPU shortlist dropped requested seeds. */
    candidateOverflow: number;
  };
};

type Loss = 'huber' | 'tukey';
type FitProblem = {
  model: SkylineCameraModel;
  columns: readonly number[];
  rows: Float32Array;
  minimumMatched: number;
  scale: number;
};
type FitEvaluation = {
  cost: number;
  normal: Float64Array;
  gradient: Float64Array;
  inlierCount: number;
  weightedSquares: number;
  support: number;
};

type SkylineSeed = {
  readonly index: number;
  state: Float64Array;
  phase: Loss | 'converged' | 'unusable';
  fit: FitEvaluation;
  damping: number;
  huberAttempts: number;
};

type SkylineMode = {
  seed: SkylineSeed;
  pose: SkylineCameraPose;
  fit: FitEvaluation;
};

const HUBER_THRESHOLD = 1.345;
const TUKEY_THRESHOLD = 4.685;
const MINIMUM_RESIDUAL_SCALE = 1e-6;
const CONVERGENCE_STEP = 1e-8;
const CONVERGENCE_RELATIVE_COST = 1e-11;
/** Leave room for at least one trial of each loss before allocating work to another seed. */
const MINIMUM_SEED_ALLOTMENT = 2;
/** Huber is a warm start; reserve the remaining iterations for redescending Tukey refinement. */
const MAXIMUM_HUBER_ATTEMPTS = 8;
/** Rigi's separation of independently refined yaw modes, in degrees. */
const MINIMUM_MODE_YAW_SEPARATION = 1;
/** Bound the positive autocorrelation sum as in Rigi, measured in original image columns. */
const MAXIMUM_RESIDUAL_CORRELATION_LAG = 100;
/** One sidelobe gives no estimate of spread. */
const MINIMUM_PSR_SIDELOBE_SAMPLES = 2;
/** Reject covariance when the equilibrated observation geometry loses a fitted direction. */
const MINIMUM_INFORMATION_PIVOT_RATIO = 1e-6;

function evaluateFit(
  problem: FitProblem,
  state: Float64Array,
  loss: Loss,
  linearize: boolean
): FitEvaluation {
  const evaluateColumn = createSkylineColumnEvaluator(
    state,
    problem.model,
    loss === 'huber'
      ? Math.max(problem.model.height, TUKEY_THRESHOLD * problem.scale)
      : TUKEY_THRESHOLD * problem.scale
  );
  const size = SKYLINE_POSE_PARAMETER_COUNT;
  const jacobian = new Float64Array(size);
  const normal = new Float64Array(size * size);
  const gradient = new Float64Array(size);
  let matched = 0;
  let inlierCount = 0;
  let weightedSquares = 0;
  let cost = 0;
  let support = 0;
  const missingResidual = Math.max(problem.model.height, TUKEY_THRESHOLD * problem.scale);
  for (const column of problem.columns) {
    const residual = evaluateColumn(column, problem.rows[column], linearize ? jacobian : undefined);
    const available = Number.isFinite(residual);
    // A finite residual keeps Huber's linear tail. Missing or unverified crossings have a fixed penalty.
    const magnitude = (available ? Math.abs(residual) : missingResidual) / problem.scale;
    matched += Number(!Number.isNaN(residual));
    let weight: number;
    if (loss === 'huber') {
      weight = magnitude <= HUBER_THRESHOLD ? 1 : HUBER_THRESHOLD / magnitude;
      cost +=
        magnitude <= HUBER_THRESHOLD
          ? 0.5 * magnitude * magnitude
          : HUBER_THRESHOLD * (magnitude - 0.5 * HUBER_THRESHOLD);
    } else {
      const squaredRatio = Math.min(1, (magnitude / TUKEY_THRESHOLD) ** 2);
      const complement = 1 - squaredRatio;
      weight = complement ** 2;
      if (available) support += complement ** 3;
      cost +=
        (TUKEY_THRESHOLD ** 2 / 6) * squaredRatio * (3 - 3 * squaredRatio + squaredRatio ** 2);
    }
    if (!available || weight === 0) continue;
    inlierCount++;
    weightedSquares += weight * residual ** 2;
    if (!linearize) continue;
    for (let row = 0; row < size; row++) {
      const weightedDerivative = weight * jacobian[row];
      gradient[row] += weightedDerivative * residual;
      for (let columnIndex = row; columnIndex < size; columnIndex++) {
        const element = weightedDerivative * jacobian[columnIndex];
        normal[columnIndex * size + row] += element;
        if (row !== columnIndex) normal[row * size + columnIndex] += element;
      }
    }
  }
  if (matched < problem.minimumMatched) cost = Infinity;
  return {cost, normal, gradient, inlierCount, weightedSquares, support};
}

function hasTukeySupport(fit: FitEvaluation): boolean {
  return Number.isFinite(fit.cost) && fit.inlierCount >= MINIMUM_SKYLINE_COLUMNS;
}

function startSkylineSeed(
  problem: FitProblem,
  index: number,
  pose: SkylineCameraPose
): SkylineSeed {
  const state = toSkylineCameraState(pose, problem.model.width);
  const fit = evaluateFit(problem, state, 'huber', true);
  return {
    index,
    state,
    phase: Number.isFinite(fit.cost) ? 'huber' : 'unusable',
    fit,
    damping: 1e-3,
    huberAttempts: 0
  };
}

function isActiveSeed(seed: SkylineSeed): boolean {
  return seed.phase === 'huber' || seed.phase === 'tukey';
}

function advanceSkylineSeed(problem: FitProblem, seed: SkylineSeed): void {
  const loss = seed.phase;
  if (loss !== 'huber' && loss !== 'tukey') return;
  const damped = seed.fit.normal.slice();
  for (let index = 0; index < SKYLINE_POSE_PARAMETER_COUNT; index++) {
    const diagonal = index * (SKYLINE_POSE_PARAMETER_COUNT + 1);
    damped[diagonal] += seed.damping * Math.max(1, damped[diagonal]);
  }
  const {solution: delta} = solveCPUEquilibratedSystem(
    damped,
    seed.fit.gradient.map(value => -value),
    0
  );
  let converged = false;
  if (delta) {
    const proposed = seed.state.map((value, index) => value + delta[index]);
    clampSkylineCameraState(proposed, problem.model.width);
    const difference = Math.max(
      ...proposed.map((value, index) => Math.abs(value - seed.state[index]))
    );
    const trial = evaluateFit(problem, proposed, loss, false);
    const improvement = seed.fit.cost - trial.cost;
    if (improvement > 0 && (loss === 'huber' || hasTukeySupport(trial))) {
      converged =
        improvement / Math.max(seed.fit.cost, 1) <= CONVERGENCE_RELATIVE_COST &&
        difference <= Math.sqrt(CONVERGENCE_STEP);
      seed.state = proposed;
      seed.fit = evaluateFit(problem, proposed, loss, true);
      seed.damping = Math.max(1e-7, seed.damping / 3);
    } else {
      converged = difference <= CONVERGENCE_STEP;
      seed.damping *= 10;
    }
  } else {
    seed.damping *= 10;
  }
  if (loss === 'huber') {
    seed.huberAttempts++;
    if (converged || seed.huberAttempts === MAXIMUM_HUBER_ATTEMPTS) {
      seed.fit = evaluateFit(problem, seed.state, 'tukey', true);
      seed.phase = hasTukeySupport(seed.fit) ? 'tukey' : 'unusable';
      seed.damping = 1e-3;
    }
  } else if (converged) {
    seed.phase = 'converged';
  }
}

/** Estimate the integrated positive autocorrelation of inlier residuals at real column lags. */
function getSkylineResidualCorrelation(problem: FitProblem, mode: SkylineMode): number {
  const {inlierCount} = mode.fit;
  if (inlierCount < 8) return 1;
  const evaluate = createSkylineColumnEvaluator(
    mode.seed.state,
    problem.model,
    TUKEY_THRESHOLD * problem.scale
  );
  const residuals = new Float64Array(problem.columns.length);
  let sum = 0;
  for (const [index, column] of problem.columns.entries()) {
    const residual = evaluate(column, problem.rows[column], undefined);
    const inlier = Math.abs(residual) < TUKEY_THRESHOLD * problem.scale;
    residuals[index] = inlier ? residual : NaN;
    if (inlier) sum += residual;
  }
  const mean = sum / inlierCount;
  let squaredSum = 0;
  for (const residual of residuals) {
    if (Number.isFinite(residual)) squaredSum += (residual - mean) ** 2;
  }
  if (!(squaredSum > 0)) return 1;

  let length = 1;
  const maximumLag = Math.min(MAXIMUM_RESIDUAL_CORRELATION_LAG, Math.floor(inlierCount / 2));
  for (let lag = 1; lag <= maximumLag; lag++) {
    let products = 0;
    let pairCount = 0;
    let right = 1;
    for (const [left, column] of problem.columns.entries()) {
      const target = column + lag;
      while (right < problem.columns.length && problem.columns[right] < target) right++;
      if (right === problem.columns.length) break;
      if (
        problem.columns[right] === target &&
        Number.isFinite(residuals[left]) &&
        Number.isFinite(residuals[right])
      ) {
        pairCount++;
        products += (residuals[left] - mean) * (residuals[right] - mean);
      }
    }
    if (pairCount === 0) continue;
    const correlation = products / squaredSum;
    if (correlation < 0.05) break;
    length += 2 * correlation;
  }
  return Math.min(length, inlierCount / 5);
}

function getSkylineCovariance(problem: FitProblem, mode: SkylineMode): Float64Array | null {
  const {fit, pose} = mode;
  const size = SKYLINE_POSE_PARAMETER_COUNT;
  if (fit.inlierCount <= size) return null;
  const variance =
    (fit.weightedSquares * getSkylineResidualCorrelation(problem, mode)) / (fit.inlierCount - size);
  // Convert radians / log focal to degrees / degrees of horizontal FOV.
  const fieldOfViewDerivative = -Math.sin(pose.horizontalFieldOfView * RADIANS_PER_DEGREE);
  const scales = [1, 1, 1, fieldOfViewDerivative];
  const covariance = new Float64Array(size * size);
  for (let column = 0; column < size; column++) {
    const unit = new Float64Array(size);
    unit[column] = 1;
    const {solution} = solveCPUEquilibratedSystem(
      fit.normal,
      unit,
      MINIMUM_INFORMATION_PIVOT_RATIO
    );
    if (!solution) return null;
    for (let row = 0; row < size; row++) {
      covariance[row * size + column] =
        (solution[row] * variance * scales[row] * scales[column]) / RADIANS_PER_DEGREE ** 2;
    }
  }
  return covariance;
}

function yawSeparation(first: number, second: number): number {
  return Math.abs(wrapSkylineAngle(first - second + 180, 360) - 180);
}

function getSkylinePeakToSidelobeRatio(
  input: SkylineCameraPosePolishInput,
  seedIndex: number,
  exclusion: number
) {
  const {yawCosts, grid, parameters} = input;
  const seedYaw = getSkylineGridPose(grid, parameters, seedIndex).yaw;
  let bestCost = Infinity;
  let count = 0;
  let mean = 0;
  let squaredDeviation = 0;
  for (const [index, cost] of yawCosts.entries()) {
    if (!Number.isFinite(cost) || cost < 0) continue;
    const yaw = getSkylineGridPose(grid, parameters, index).yaw;
    if (yawSeparation(yaw, seedYaw) <= exclusion) {
      bestCost = Math.min(bestCost, cost);
      continue;
    }
    count++;
    const difference = cost - mean;
    mean += difference / count;
    squaredDeviation += difference * (cost - mean);
  }
  return count >= MINIMUM_PSR_SIDELOBE_SAMPLES && squaredDeviation > 0 && Number.isFinite(bestCost)
    ? (mean - bestCost) / Math.sqrt(squaredDeviation / count)
    : NaN;
}

function getSkylineSeedIds(input: SkylineCameraPosePolishInput, cellCount: number): number[] {
  const {candidates, grid, parameters, yawCosts, yawBestIds} = input;
  const ranked = Array.from(candidates.ids.subarray(0, candidates.count));
  if (!yawBestIds || !ranked.length) return ranked;
  const id = SKYLINE_CAMERA_POSE_ID;
  const yawCount = grid.yawCount;
  validateViewLength(id, 'yawBestIds', yawBestIds, yawCount);
  const step = parameters[SKYLINE_PARAMETER_SLOTS.yawStart + 1];
  const closesCircle = yawCount * step >= 360 - step * 0.5;
  const costAt = (index: number) => {
    if (!closesCircle && (index < 0 || index >= yawCount)) return Infinity;
    const cost = yawCosts[(index + yawCount) % yawCount];
    return Number.isFinite(cost) && cost >= 0 ? cost : Infinity;
  };
  let start = 0;
  if (closesCircle) {
    // Start between runs so a plateau across the wrap is considered once.
    while (start < yawCount && costAt(start) === costAt(start - 1)) start++;
    if (start === yawCount) return ranked;
  }
  const minima: {index: number; cost: number; yaw: number}[] = [];
  const end = start + yawCount;
  for (let first = start; first < end; ) {
    const cost = costAt(first);
    let next = first + 1;
    while (next < end && costAt(next) === cost) next++;
    if (Number.isFinite(cost) && cost < costAt(first - 1) && cost < costAt(next)) {
      let bestIndex = cellCount;
      for (let position = first; position < next; position++) {
        const yawIndex = position % yawCount;
        const index = yawBestIds[yawIndex];
        validateCapacity(id, `yawBestIds[${yawIndex}]`, index, 0, cellCount - 1);
        validateRequirement(
          id,
          index % yawCount === yawIndex,
          `yawBestIds[${yawIndex}] must reference a cell at the same yaw`
        );
        bestIndex = Math.min(bestIndex, index);
      }
      minima.push({
        index: bestIndex,
        cost,
        yaw: getSkylineGridPose(grid, parameters, bestIndex).yaw
      });
    }
    first = next;
  }
  minima.sort((first, second) => first.cost - second.cost || first.index - second.index);
  const distinct: (typeof minima)[number][] = [];
  for (const minimum of minima) {
    if (
      distinct.every(other => yawSeparation(minimum.yaw, other.yaw) > MINIMUM_MODE_YAW_SEPARATION)
    ) {
      distinct.push(minimum);
      if (distinct.length === ranked.length) break;
    }
  }
  return Array.from(new Set([...distinct.map(minimum => minimum.index), ...ranked])).slice(
    0,
    ranked.length
  );
}

function getSkylineModeRatio(winner: SkylineMode, rankedModes: readonly SkylineMode[]): number {
  if (winner.seed.phase !== 'converged') return NaN;
  // Ignore duplicate fits within the winning yaw mode. Repeats in another mode
  // contribute its strongest support once, irrespective of how many seeds found it.
  let runnerSupport = 0;
  for (const mode of rankedModes) {
    if (
      mode.seed.phase === 'converged' &&
      yawSeparation(mode.pose.yaw, winner.pose.yaw) > MINIMUM_MODE_YAW_SEPARATION
    ) {
      runnerSupport = Math.max(runnerSupport, mode.fit.support);
    }
  }
  return Math.min(1, runnerSupport / winner.fit.support);
}

/**
 * Refines a GPU shortlist on the CPU using float64 Huber then Tukey IRLS, analytic
 * Jacobians and a damped four-parameter LM solve. No GPU buffers are read here.
 *
 * What differs from the GPU contributor: this stage searches continuously near each seed,
 * minimizes robust pixel-row loss, and reports covariance and iteration status. The GPU stage
 * enumerates a discrete grid and supplies the initial candidates and yaw cost profile.
 */
export function polishSkylineCameraPose(
  input: SkylineCameraPosePolishInput
): SkylineCameraPosePolishResult {
  const id = SKYLINE_CAMERA_POSE_ID;
  const {
    grid,
    parameters,
    skylineRows,
    horizonAngles,
    azimuthCount,
    candidates,
    maximumIterations = 64,
    residualScalePixels = 1,
    sidelobeExclusionDegrees = 8
  } = input;
  const cellCount = validateSkylineGrid(id, grid);
  validateSkylineParameters(id, grid, parameters);
  validateCapacity(
    id,
    'skylineRows length',
    skylineRows.length,
    MINIMUM_SKYLINE_COLUMNS,
    MAXIMUM_EXACT_SKYLINE_COUNT
  );
  validateSkylineHorizon(id, azimuthCount, horizonAngles.length);
  const firstAzimuthIndex = parameters[SKYLINE_PARAMETER_SLOTS.firstAzimuthIndex];
  validateCapacity(id, 'firstAzimuthIndex', firstAzimuthIndex, 0, azimuthCount - 1);
  validateViewLength(id, 'yawCosts', input.yawCosts, grid.yawCount);
  validateCapacity(
    id,
    'candidates.count',
    candidates.count,
    0,
    Math.min(candidates.ids.length, cellCount)
  );
  validateCapacity(id, 'candidates.overflow', candidates.overflow, 0, 1);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0);
  validateFiniteNumber(
    id,
    'residualScalePixels',
    residualScalePixels,
    MINIMUM_RESIDUAL_SCALE,
    MAXIMUM_EXACT_SKYLINE_COUNT
  );
  validateFiniteNumber(id, 'sidelobeExclusionDegrees', sidelobeExclusionDegrees, 0, 180);
  for (let rank = 0; rank < candidates.count; rank++) {
    validateCapacity(id, `candidates.ids[${rank}]`, candidates.ids[rank], 0, cellCount - 1);
  }

  const height = parameters[SKYLINE_PARAMETER_SLOTS.imageHeight];
  const columns: number[] = [];
  for (const [column, row] of skylineRows.entries()) {
    if (Number.isFinite(row) && row >= 0 && row < height) columns.push(column);
  }
  const problem: FitProblem = {
    model: {width: skylineRows.length, height, horizonAngles, azimuthCount, firstAzimuthIndex},
    columns,
    rows: skylineRows,
    minimumMatched: Math.max(
      MINIMUM_SKYLINE_COLUMNS,
      Math.ceil(parameters[SKYLINE_PARAMETER_SLOTS.minimumOverlap] * columns.length)
    ),
    scale: residualScalePixels
  };

  const seedIds = getSkylineSeedIds(input, cellCount);
  const initialSeedCount = Math.min(
    seedIds.length,
    Math.max(1, Math.floor(maximumIterations / MINIMUM_SEED_ALLOTMENT))
  );
  let nextRank = 0;
  let iterationCount = 0;
  const seeds: SkylineSeed[] = [];
  const startNextSeed = () => {
    const index = seedIds[nextRank++];
    const seed = startSkylineSeed(problem, index, getSkylineGridPose(grid, parameters, index));
    seeds.push(seed);
    return seed;
  };
  let active = Array.from({length: initialSeedCount}, startNextSeed);
  while (active.length && iterationCount < maximumIterations) {
    const nextRound: SkylineSeed[] = [];
    for (const seed of active) {
      if (iterationCount === maximumIterations) break;
      if (isActiveSeed(seed)) {
        advanceSkylineSeed(problem, seed);
        iterationCount++;
      }
      if (isActiveSeed(seed)) {
        nextRound.push(seed);
      } else if (nextRank < seedIds.length && iterationCount < maximumIterations) {
        nextRound.push(startNextSeed());
      }
    }
    active = nextRound;
  }

  const modes: SkylineMode[] = [];
  for (const seed of seeds) {
    if (seed.phase === 'unusable') continue;
    const fit = seed.phase === 'huber' ? evaluateFit(problem, seed.state, 'tukey', true) : seed.fit;
    if (hasTukeySupport(fit))
      modes.push({seed, pose: getSkylineCameraPose(seed.state, skylineRows.length), fit});
  }
  modes.sort((first, second) => first.fit.cost - second.fit.cost);
  const winner = modes[0];
  const iterationLimitReached =
    iterationCount === maximumIterations && (nextRank < seedIds.length || seeds.some(isActiveSeed));
  const status = {
    iterationCount,
    converged: Number(Boolean(winner) && !iterationLimitReached),
    iterationLimitReached: Number(iterationLimitReached),
    candidateOverflow: candidates.overflow
  };
  if (!winner) {
    return {
      pose: null,
      confidence: {
        score: 0,
        peakToSidelobeRatio: NaN,
        modeRatio: NaN,
        inlierFraction: 0,
        covariance: null
      },
      status
    };
  }
  const covariance = getSkylineCovariance(problem, winner);
  const inlierFraction = winner.fit.inlierCount / columns.length;
  const peakToSidelobeRatio = getSkylinePeakToSidelobeRatio(
    input,
    winner.seed.index,
    sidelobeExclusionDegrees
  );
  const modeRatio = iterationLimitReached ? NaN : getSkylineModeRatio(winner, modes);
  let score = 0;
  if (covariance && Number.isFinite(modeRatio) && Number.isFinite(peakToSidelobeRatio)) {
    const maximumStandardDeviation = Math.sqrt(
      Math.max(covariance[0], covariance[5], covariance[10], covariance[15], 0)
    );
    score =
      (Math.min(1, Math.max(0, peakToSidelobeRatio / 6)) * (1 - modeRatio) * inlierFraction) /
      (1 + maximumStandardDeviation);
  }
  return {
    pose: winner.pose,
    confidence: {peakToSidelobeRatio, modeRatio, score, inlierFraction, covariance},
    status
  };
}
