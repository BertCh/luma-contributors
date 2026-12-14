// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  getGPUSphereRadius,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {getCPUTrajectoryDistance} from '../../analysis-core/operations/cpu-trajectory-distance';
import {
  getMGWRBandwidthConfidenceBounds,
  type MGWRBandwidthEvaluation
} from './mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-on-cpu';
import {
  DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL,
  validateMGWRBandwidthConfidenceIntervalSelection
} from './mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-parameters';
import {validateMultiscaleBandwidthSelection} from './mgwr-bandwidth-selection';
import {getMGWRCoefficientConfidenceIntervalOnCPU} from './mgwr-coefficient-confidence-intervals/mgwr-coefficient-confidence-interval-on-cpu';
import {
  captureMGWRCoefficientConfidenceInterval,
  DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL,
  validateMGWRCoefficientResamples
} from './mgwr-coefficient-confidence-intervals/mgwr-coefficient-confidence-interval-parameters';
import {selectGoldenSectionBandwidthWithStatus} from './gwr-golden-section-nodes';
import {
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_DEFAULT_MAXIMUM_SEARCH_ITERATIONS,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MINIMUM_VARIANCE
} from './geographically-weighted-regression-parameters';
import {fitCPURegressionWithQR} from './cpu-regression-linear-algebra';
import {GPU_ITERATIVE_REGRESSION_STATUS} from './gpu-generalized-geographically-weighted-regression';
import {
  captureMGWRBandwidthConfidenceIntervalOperation,
  captureMGWRFitOperationOutput,
  getMGWRCoefficientResamplePort,
  GPUMultiscaleGeographicallyWeightedRegressionOperation,
  type MultiscaleGeographicallyWeightedRegressionOperationProps
} from './gpu-multiscale-geographically-weighted-regression-operation';

// The contributor has no parameter packer/constants: its documented layout is tolerance first,
// followed by one bandwidth per coefficient, intercept first.
const CONTRIBUTION_TOLERANCE_INDEX = 0;
const COEFFICIENT_BANDWIDTH_START = 1;

/** Packed float32x2 positions, scalar design/response, and the contributor's tolerance/bandwidths. */
export type CPUMultiscaleGeographicallyWeightedRegressionInput = {
  positions: Float32Array;
  predictors: Float32Array;
  response: Float32Array;
  parameters: Float32Array;
  mask?: Uint32Array;
  bandwidthCandidates?: Float32Array;
  /** One float32 confidence level in (0, 1] when computeBandwidthConfidenceInterval is enabled. */
  bandwidthConfidenceIntervalParameters?: Float32Array;
  /** Packed response draws covering the original complete-case sample, with an optional float32 level. */
  coefficientConfidenceInterval?: {responses: readonly Float32Array[]; parameters?: Float32Array};
  noiseVariance?: Float32Array;
};
/** Fixed-bandwidth backfit settings; an index changes traversal only on the GPU. */
export type CPUMultiscaleGeographicallyWeightedRegressionOptions = Pick<
  MultiscaleGeographicallyWeightedRegressionOperationProps,
  | 'predictorCount'
  | 'kernel'
  | 'maximumIterations'
  | 'spatialContext'
  | 'indexGridSize'
  | 'gaussianCutoff'
  | 'bandwidthCandidateCount'
  | 'bandwidthSelection'
> & {
  computeBandwidthConfidenceInterval?: boolean;
  computePartialResponses?: boolean;
  inference?: {varianceConvention?: 'residual-df' | 'smoother-df'};
};
/** Same row layouts and iterative statuses as the contributor, including optional full inference. */
export type CPUMultiscaleGeographicallyWeightedRegressionResult = {
  coefficients: Float32Array;
  fitted: Float32Array;
  codes: Uint32Array;
  iterationCount: Uint32Array;
  /** One flag per design column; any component search exhausted its budget during this run. */
  componentSearchIterationLimitReached: Uint32Array;
  selectedBandwidths: Float32Array;
  partialResponses?: Float32Array;
  conditionalStandardErrors: Float32Array;
  /** Two bounds and one validity flag per design column, intercept first. */
  bandwidthConfidenceInterval?: {bounds: Float32Array; validity: Uint32Array};
  /** Equal-tailed coefficient intervals from independently reselected coupled refits. */
  coefficientConfidenceInterval?: {
    bounds: Float32Array;
    validity: Uint32Array;
    validCount: Uint32Array;
    status: {iterationLimitReached: Uint32Array};
  };
  inference?: {
    standardErrors: Float32Array;
    effectiveParameters: Float32Array;
    summary: Float32Array;
    status: Uint32Array;
  };
};

function validateOptions(
  id: string,
  options: CPUMultiscaleGeographicallyWeightedRegressionOptions
): number | undefined {
  validateMultiscaleBandwidthSelection(
    id,
    options.bandwidthSelection,
    options.bandwidthCandidateCount !== undefined,
    options.bandwidthCandidateCount
  );
  validateCapacity(id, 'predictorCount', options.predictorCount);
  validateCapacity(id, 'maximumIterations', options.maximumIterations ?? 32);
  validateRequirement(
    id,
    options.kernel === undefined || options.kernel === 'bisquare' || options.kernel === 'gaussian',
    'kernel must be gaussian or bisquare'
  );
  if (options.gaussianCutoff !== undefined) {
    validateFiniteNumber(id, 'gaussianCutoff', options.gaussianCutoff, 0);
    validateRequirement(id, options.gaussianCutoff > 0, 'gaussianCutoff must be positive');
  }
  if (options.bandwidthCandidateCount !== undefined)
    validateCapacity(id, 'bandwidthCandidateCount', options.bandwidthCandidateCount);
  validateRequirement(
    id,
    options.inference === undefined ||
      ['residual-df', 'smoother-df'].includes(
        options.inference.varianceConvention ?? 'residual-df'
      ),
    'inference.varianceConvention must be residual-df or smoother-df'
  );
  const context = resolveGPUSpatialContext(id, options.spatialContext, {
    ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
    measure: 'distance'
  });
  const radius = context.metric === 'great-circle' ? getGPUSphereRadius(context) : undefined;
  if (options.indexGridSize) {
    validateRequirement(id, radius === undefined, 'indexGridSize requires planar spatialContext');
    validateCapacity(id, 'indexGridSize[0]', options.indexGridSize[0]);
    validateCapacity(id, 'indexGridSize[1]', options.indexGridSize[1]);
    validateRequirement(
      id,
      options.indexGridSize[0] * options.indexGridSize[1] < 0xffffffff,
      'indexGridSize cell count must be less than 0xffffffff'
    );
  }
  return radius;
}

/**
 * Cyclic additive backfitting from global OLS, with per-component leave-one-out bandwidth
 * selection (finite-grid or continuous golden-section, LOO or AICc), known-variance conditional errors and full response-smoother inference. Each component is replaced at all
 * included foci before the next component starts; exclusions have code 1 and NaN rows.
 *
 * What differs from the GPU contributor:
 * - Float64 QR initializes global coefficients; float64 distances, weighted sums, CV scores and
 *   contributions are rounded once at output. Compare well-conditioned row outputs with 5e-3
 *   relative tolerance. Near-tied CV scores and tolerance boundaries can change selected
 *   bandwidths or completed sweep counts; exact score ties still choose the first candidate.
 * - AICc selection uses each scalar partial-response smoother trace, as mgwr multi_bw;
 *   full-model trace(S) is the sum of the coupled component operator traces (Li and Fotheringham
 *   2020), as reported by inference.summary[0]. Golden-section uses GWR's float32 score tolerance
 *   and also probes the upper endpoint to retain a feasible bandwidth when interiors are invalid.
 * - Optional bandwidth confidence intervals rank the float64 search scores over the latest
 *   sweep's candidates, so membership can differ near an AICc tie or the requested weight threshold.
 * - Optional coefficient intervals retain float64 refit coefficients through quantile interpolation.
 *   Near-tied scores can change the selected bandwidths and thus the empirical interval. The CPU
 *   retains the 2–32 response draw shape but drops the GPU command and dense-work caps.
 * - Shader-only predictor, row, candidate and backfit iteration caps are dropped. maximumIterations
 *   bounds completed sweeps (default 32), as on GPU; finite limit iterates have code 3 and publish
 *   coefficients and fitted values. Conditional and full inference require convergence.
 *   Coefficients and predictions must be representable in float32; output overflow invalidates
 *   the entire coupled fit with code 4 and NaN outputs. Component search-limit flags accumulate
 *   independently of backfit convergence and reset on each call.
 * - The CPU visits all complete-case rows in input order; indexGridSize has no computational
 *   effect. Gaussian cutoff is retained; bisquare weights are zero at or above the bandwidth.
 * - Great-circle distances call the shared float64 transcription of the GPU geodesic helper,
 *   including seam wrapping. Subnormals are retained; non-finite data are excluded as on the GPU.
 * - Full inference propagates the same selected bandwidth history from zero initialization in
 *   float64; its shader row/work caps are dropped. Variance uses float64 fitted values, rather
 *   than re-reading rounded float32 predictions. Conditional errors still use supplied variance.
 * - No getGPU parameter packer exists for this contributor; parameters retain its documented
 *   [contribution tolerance, intercept bandwidth, predictor bandwidths...] layout.
 *
 * @throws If input array lengths disagree with the declared shapes.
 */
export function computeMultiscaleGeographicallyWeightedRegressionOnCPU(
  input: CPUMultiscaleGeographicallyWeightedRegressionInput,
  options: CPUMultiscaleGeographicallyWeightedRegressionOptions
): CPUMultiscaleGeographicallyWeightedRegressionResult {
  const {coefficientConfidenceInterval} = input;
  if (!coefficientConfidenceInterval) return fitMultiscaleRegressionOnCPU(input, options);
  const id = 'computeMultiscaleGeographicallyWeightedRegressionOnCPU';
  const {responses, parameters} = coefficientConfidenceInterval;
  validateMGWRCoefficientResamples(id, responses, Boolean(input.bandwidthCandidates));
  const rowCount = input.response.length;
  for (const [index, response] of responses.entries()) {
    const path = `coefficientConfidenceInterval.responses[${index}]`;
    validateRequirement(id, response instanceof Float32Array, `${path} must be a Float32Array`);
    validateCapacity(id, `${path}.length`, response.length, rowCount, rowCount);
  }
  if (parameters !== undefined) {
    validateRequirement(
      id,
      parameters instanceof Float32Array,
      'coefficientConfidenceInterval.parameters must be a Float32Array'
    );
    validateCapacity(
      id,
      'coefficientConfidenceInterval.parameters.length',
      parameters.length,
      1,
      1
    );
  }
  const result = fitMultiscaleRegressionOnCPU(input, options);
  const included = Array.from(
    result.codes,
    code => code !== GPU_ITERATIVE_REGRESSION_STATUS.EXCLUDED
  );
  const usedRows = Array.from(result.codes.keys()).filter(row => included[row]);
  const columnCount = options.predictorCount + 1;
  const refitOptions: CPUMultiscaleGeographicallyWeightedRegressionOptions = {
    predictorCount: options.predictorCount,
    kernel: options.kernel,
    maximumIterations: options.maximumIterations,
    spatialContext: options.spatialContext,
    indexGridSize: options.indexGridSize,
    gaussianCutoff: options.gaussianCutoff,
    bandwidthCandidateCount: options.bandwidthCandidateCount,
    bandwidthSelection: options.bandwidthSelection
  };
  const sharedInputs = {
    positions: input.positions,
    predictors: input.predictors,
    parameters: input.parameters,
    bandwidthCandidates: input.bandwidthCandidates
  };
  let hitLimit = false;
  const draws = responses.map(response => {
    const coefficients = new Float64Array(rowCount * columnCount).fill(NaN);
    if (usedRows.some(row => !Number.isFinite(response[row]))) return coefficients;
    fitMultiscaleRegressionOnCPU({...sharedInputs, response}, refitOptions, {
      initializeFromZero: Boolean(options.inference),
      included,
      usedRows,
      capture(current, usable, iterationLimitReached) {
        hitLimit ||= iterationLimitReached;
        if (usable) for (const row of usedRows) coefficients.set(current[row], row * columnCount);
      }
    });
    return coefficients;
  });
  result.coefficientConfidenceInterval = getMGWRCoefficientConfidenceIntervalOnCPU(
    draws,
    parameters?.[0] ?? DEFAULT_MGWR_COEFFICIENT_CONFIDENCE_LEVEL,
    hitLimit
  );
  return result;
}

function fitMultiscaleRegressionOnCPU(
  input: CPUMultiscaleGeographicallyWeightedRegressionInput,
  options: CPUMultiscaleGeographicallyWeightedRegressionOptions,
  resample?: {
    initializeFromZero: boolean;
    included: readonly boolean[];
    usedRows: readonly number[];
    capture(coefficients: number[][], usable: boolean, iterationLimitReached: boolean): void;
  }
): CPUMultiscaleGeographicallyWeightedRegressionResult {
  const id = 'computeMultiscaleGeographicallyWeightedRegressionOnCPU';
  const radius = validateOptions(id, options);
  const count = input.response.length;
  const width = options.predictorCount + 1;
  if (input.positions.length !== count * 2)
    throw new Error(`${id} positions length must equal response length * 2`);
  if (input.predictors.length !== count * options.predictorCount)
    throw new Error(`${id} predictors length must equal response length * predictorCount`);
  if (input.mask && input.mask.length !== count)
    throw new Error(`${id} mask length must equal response length`);
  if (input.parameters.length < width + COEFFICIENT_BANDWIDTH_START)
    throw new Error(`${id} parameters must hold tolerance and one bandwidth per coefficient`);
  if (input.noiseVariance && input.noiseVariance.length !== 1)
    throw new Error(`${id} noiseVariance must hold one value`);
  if (
    input.bandwidthCandidates &&
    (!options.bandwidthCandidateCount ||
      input.bandwidthCandidates.length !== width * options.bandwidthCandidateCount)
  )
    throw new Error(
      `${id} bandwidthCandidates length must equal (predictorCount + 1) * bandwidthCandidateCount`
    );
  if (!input.bandwidthCandidates && options.bandwidthCandidateCount !== undefined)
    throw new Error(`${id} bandwidthCandidateCount requires bandwidthCandidates`);
  if (options.computeBandwidthConfidenceInterval) {
    validateMGWRBandwidthConfidenceIntervalSelection(
      id,
      Boolean(input.bandwidthCandidates),
      options.bandwidthSelection?.criterion
    );
    if (input.bandwidthConfidenceIntervalParameters !== undefined)
      validateCapacity(
        id,
        'bandwidthConfidenceIntervalParameters.length',
        input.bandwidthConfidenceIntervalParameters.length,
        1,
        1
      );
  }
  const lastEvaluations = options.computeBandwidthConfidenceInterval
    ? Array.from({length: width}, (): MGWRBandwidthEvaluation[] => [])
    : undefined;
  const included =
    resample?.included ??
    Array.from(
      {length: count},
      (_, row) =>
        (!input.mask || input.mask[row] !== 0) &&
        Number.isFinite(input.response[row]) &&
        Number.isFinite(input.positions[row * 2]) &&
        Number.isFinite(input.positions[row * 2 + 1]) &&
        (radius === undefined || Math.abs(input.positions[row * 2 + 1]) <= 90) &&
        Array.from(
          input.predictors.subarray(
            row * options.predictorCount,
            (row + 1) * options.predictorCount
          )
        ).every(Number.isFinite)
    );
  const usedRows = resample?.usedRows ?? Array.from(included.keys()).filter(row => included[row]);
  const predictor = (row: number, column: number) =>
    column === 0 ? 1 : input.predictors[row * options.predictorCount + column - 1];
  const design = usedRows.map(row =>
    Array.from({length: width}, (_, column) => predictor(row, column))
  );
  const globalResponseOrigin = usedRows.length ? input.response[usedRows[0]] : 0;
  const means = Array.from({length: options.predictorCount}, (_, column) => {
    const origin = usedRows.length ? predictor(usedRows[0], column + 1) : 0;
    return (
      origin +
      usedRows.reduce((sum, row) => sum + (predictor(row, column + 1) - origin), 0) /
        Math.max(1, usedRows.length)
    );
  });
  const centered = design.map(row =>
    row.map((value, column) => (column === 0 ? value : value - means[column - 1]))
  );
  const global =
    !(resample?.initializeFromZero ?? options.inference) && usedRows.length >= width
      ? fitCPURegressionWithQR(
          centered,
          usedRows.map(row => input.response[row] - globalResponseOrigin)
        )
      : undefined;
  const initial = global?.estimate.slice() ?? new Array<number>(width).fill(0);
  if (global)
    initial[0] +=
      globalResponseOrigin -
      means.reduce((sum, mean, column) => sum + mean * initial[column + 1], 0);
  const current = Array.from({length: count}, () => initial.slice());
  const partialResponses = options.computePartialResponses
    ? new Float64Array(count * width).fill(NaN)
    : undefined;
  const responseDerivatives = options.inference
    ? Array.from({length: width}, () =>
        Array.from({length: count}, () => new Array<number>(count).fill(0))
      )
    : undefined;
  const bandwidths = Array.from(
    input.parameters.subarray(COEFFICIENT_BANDWIDTH_START, COEFFICIENT_BANDWIDTH_START + width)
  );
  const tolerance = input.parameters[CONTRIBUTION_TOLERANCE_INDEX];
  const componentSearchIterationLimitReached = new Uint32Array(width);
  const weight = (focus: number, row: number, bandwidth: number) => {
    const distance = getCPUTrajectoryDistance(input.positions, focus, row, radius);
    const ratio = distance / bandwidth;
    if (options.kernel === 'bisquare') return distance >= bandwidth ? 0 : (1 - ratio * ratio) ** 2;
    if (options.gaussianCutoff !== undefined && distance > options.gaussianCutoff * bandwidth)
      return 0;
    return Math.exp(-0.5 * ratio * ratio);
  };
  let code: number = GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT;
  let iterationCount = 0;
  const maximumIterations = options.maximumIterations ?? 32;
  while (
    code === GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT &&
    iterationCount < maximumIterations
  ) {
    const previous = current.map(row => row.slice());
    for (let column = 0; column < width; column++) {
      const partial = Array.from({length: count}, (_, row) => {
        let value = input.response[row];
        for (let other = 0; other < width; other++)
          if (other !== column) value -= predictor(row, other) * current[row][other];
        return value;
      });
      if (partialResponses) {
        for (const row of usedRows) partialResponses[row * width + column] = partial[row];
      }
      const fitScalar = (focus: number, bandwidth: number, leaveOneOut: boolean) => {
        if (!(bandwidth > 0) || !Number.isFinite(bandwidth)) return NaN;
        let numerator = 0;
        let denominator = 0;
        for (const row of usedRows) {
          if (leaveOneOut && row === focus) continue;
          const spatialWeight = weight(focus, row, bandwidth);
          if (!(spatialWeight > 0)) continue;
          const value = predictor(row, column);
          numerator += spatialWeight * value * partial[row];
          denominator += spatialWeight * value * value;
        }
        return denominator > 0 && Number.isFinite(denominator) ? numerator / denominator : NaN;
      };
      if (input.bandwidthCandidates) {
        const usesAICcCriterion = options.bandwidthSelection?.criterion === 'AICc';
        const scoreBandwidth = (bandwidth: number) => {
          let residualSquares = 0;
          let trace = 0;
          for (const focus of usedRows) {
            const coefficient = fitScalar(focus, bandwidth, !usesAICcCriterion);
            const residual = partial[focus] - predictor(focus, column) * coefficient;
            residualSquares += residual * residual;
            if (usesAICcCriterion) {
              const denominator = usedRows.reduce(
                (sum, row) => sum + weight(focus, row, bandwidth) * predictor(row, column) ** 2,
                0
              );
              trace += predictor(focus, column) ** 2 / denominator;
            }
          }
          if (!usedRows.length || !Number.isFinite(residualSquares)) return NaN;
          if (!usesAICcCriterion) return residualSquares;
          const degrees = usedRows.length - trace - 2;
          return degrees > 0 && Number.isFinite(trace)
            ? usedRows.length *
                Math.log(
                  Math.max(
                    residualSquares / usedRows.length,
                    GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MINIMUM_VARIANCE
                  )
                ) +
                usedRows.length * Math.log(2 * Math.PI) +
                (usedRows.length * (usedRows.length + trace)) / degrees
            : NaN;
        };
        const evaluations = lastEvaluations?.[column];
        if (evaluations) evaluations.length = 0;
        const evaluate = evaluations
          ? (bandwidth: number) => {
              const score = scoreBandwidth(bandwidth);
              evaluations.push({bandwidth, score});
              return score;
            }
          : scoreBandwidth;
        if (options.bandwidthSelection?.searchMethod === 'golden-section') {
          const selection = selectGoldenSectionBandwidthWithStatus(
            input.bandwidthCandidates[column * 2],
            input.bandwidthCandidates[column * 2 + 1],
            evaluate,
            options.bandwidthSelection.maximumSearchIterations ??
              GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_DEFAULT_MAXIMUM_SEARCH_ITERATIONS
          );
          bandwidths[column] = selection.bandwidth;
          if (selection.iterationLimitReached) componentSearchIterationLimitReached[column] = 1;
        } else {
          let bestScore = Infinity;
          let best = NaN;
          for (let candidate = 0; candidate < options.bandwidthCandidateCount!; candidate++) {
            const bandwidth =
              input.bandwidthCandidates[column * options.bandwidthCandidateCount! + candidate];
            const score = evaluate(bandwidth);
            if (Number.isFinite(score) && score < bestScore) {
              best = bandwidth;
              bestScore = score;
            }
          }
          bandwidths[column] = best;
        }
      }
      for (let focus = 0; focus < count; focus++)
        current[focus][column] = included[focus]
          ? fitScalar(focus, bandwidths[column], false)
          : NaN;
      if (responseDerivatives) {
        const next = Array.from({length: count}, () => new Array<number>(count).fill(0));
        for (const focus of usedRows) {
          const weights = usedRows.map(row => weight(focus, row, bandwidths[column]));
          const denominator = usedRows.reduce(
            (sum, row, position) => sum + weights[position] * predictor(row, column) ** 2,
            0
          );
          for (const responseRow of usedRows) {
            let numerator = 0;
            for (const [position, row] of usedRows.entries()) {
              let partialDerivative = Number(row === responseRow);
              for (let other = 0; other < width; other++)
                if (other !== column)
                  partialDerivative -=
                    predictor(row, other) * responseDerivatives[other][row][responseRow];
              numerator += weights[position] * predictor(row, column) * partialDerivative;
            }
            next[focus][responseRow] = denominator > 0 ? numerator / denominator : NaN;
          }
        }
        responseDerivatives[column] = next;
      }
    }
    iterationCount++;
    if (!(tolerance > 0) || !Number.isFinite(tolerance)) {
      code = GPU_ITERATIVE_REGRESSION_STATUS.NUMERICAL_FAILURE;
      break;
    }
    let maximumChange = 0;
    let failed = false;
    for (const row of usedRows) {
      for (let column = 0; column < width; column++) {
        const coefficient = current[row][column];
        if (!Number.isFinite(coefficient)) {
          code = Number.isNaN(coefficient)
            ? GPU_ITERATIVE_REGRESSION_STATUS.SINGULAR
            : GPU_ITERATIVE_REGRESSION_STATUS.NUMERICAL_FAILURE;
          failed = true;
          break;
        }
        if (!Number.isFinite(Math.fround(coefficient))) {
          code = GPU_ITERATIVE_REGRESSION_STATUS.NUMERICAL_FAILURE;
          failed = true;
          break;
        }
        const contribution = predictor(row, column) * coefficient;
        const before = predictor(row, column) * previous[row][column];
        if (!Number.isFinite(contribution) || !Number.isFinite(before)) {
          code = GPU_ITERATIVE_REGRESSION_STATUS.NUMERICAL_FAILURE;
          failed = true;
          break;
        }
        maximumChange = Math.max(
          maximumChange,
          Math.abs(contribution - before) / Math.max(1, Math.abs(before))
        );
      }
      const fitted = current[row].reduce(
        (sum, coefficient, column) => sum + predictor(row, column) * coefficient,
        0
      );
      if (!failed && !Number.isFinite(Math.fround(fitted))) {
        code = GPU_ITERATIVE_REGRESSION_STATUS.NUMERICAL_FAILURE;
        failed = true;
      }
      if (failed) break;
    }
    if (failed) break;
    if (usedRows.length === 0) {
      code = GPU_ITERATIVE_REGRESSION_STATUS.EXCLUDED;
      break;
    }
    if (maximumChange <= tolerance) {
      code = GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED;
      break;
    }
  }
  const result: CPUMultiscaleGeographicallyWeightedRegressionResult = {
    coefficients: new Float32Array(count * width).fill(NaN),
    fitted: new Float32Array(count).fill(NaN),
    codes: Uint32Array.from(included, keep =>
      keep ? code : GPU_ITERATIVE_REGRESSION_STATUS.EXCLUDED
    ),
    iterationCount: Uint32Array.of(iterationCount),
    componentSearchIterationLimitReached,
    selectedBandwidths: Float32Array.from(bandwidths),
    conditionalStandardErrors: new Float32Array(count * width).fill(NaN)
  };
  if (partialResponses) {
    const usable =
      code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED ||
      code === GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT;
    result.partialResponses = usable
      ? Float32Array.from(partialResponses)
      : new Float32Array(partialResponses.length).fill(NaN);
  }
  if (lastEvaluations) {
    const bounds = new Float32Array(width * 2).fill(NaN);
    const validity = new Uint32Array(width);
    if (
      code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED ||
      code === GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT
    ) {
      const confidenceLevel =
        input.bandwidthConfidenceIntervalParameters?.[0] ?? DEFAULT_MGWR_BANDWIDTH_CONFIDENCE_LEVEL;
      for (const [column, evaluations] of lastEvaluations.entries()) {
        const interval = getMGWRBandwidthConfidenceBounds(
          evaluations,
          confidenceLevel,
          bandwidths[column]
        );
        if (interval) {
          bounds.set(interval, column * 2);
          validity[column] = 1;
        }
      }
    }
    result.bandwidthConfidenceInterval = {bounds, validity};
  }
  if (
    code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED ||
    code === GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT
  ) {
    const noise = input.noiseVariance?.[0];
    for (const focus of usedRows) {
      result.coefficients.set(current[focus], focus * width);
      result.fitted[focus] = current[focus].reduce(
        (sum, coefficient, column) => sum + predictor(focus, column) * coefficient,
        0
      );
      if (
        code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED &&
        noise !== undefined &&
        noise >= 0 &&
        Number.isFinite(noise)
      )
        for (let column = 0; column < width; column++) {
          let numerator = 0;
          let denominator = 0;
          for (const row of usedRows) {
            const spatialWeight = weight(focus, row, bandwidths[column]);
            const value = predictor(row, column);
            denominator += spatialWeight * value * value;
            numerator += spatialWeight * spatialWeight * value * value;
          }
          const standardError = denominator > 0 ? Math.sqrt(noise * numerator) / denominator : NaN;
          if (Number.isFinite(standardError))
            result.conditionalStandardErrors[focus * width + column] = standardError;
        }
    }
  }
  if (responseDerivatives) {
    const inference = {
      standardErrors: new Float32Array(count * width).fill(NaN),
      effectiveParameters: new Float32Array(width).fill(NaN),
      summary: new Float32Array(4).fill(NaN),
      status: Uint32Array.of(1)
    };
    result.inference = inference;
    if (code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED || usedRows.length === 0) {
      let trace = 0;
      let traceSquared = 0;
      let residualSquares = 0;
      const effectiveParameters = new Array<number>(width).fill(0);
      for (const focus of usedRows) {
        const fitted = current[focus].reduce(
          (sum, coefficient, column) => sum + predictor(focus, column) * coefficient,
          0
        );
        residualSquares += (input.response[focus] - fitted) ** 2;
        for (const responseRow of usedRows) {
          let influence = 0;
          for (let column = 0; column < width; column++)
            influence += predictor(focus, column) * responseDerivatives[column][focus][responseRow];
          traceSquared += influence * influence;
          if (focus === responseRow) trace += influence;
        }
        for (let column = 0; column < width; column++)
          effectiveParameters[column] +=
            predictor(focus, column) * responseDerivatives[column][focus][focus];
      }
      const degrees =
        usedRows.length -
        (options.inference?.varianceConvention === 'smoother-df'
          ? 2 * trace - traceSquared
          : trace);
      const variance = residualSquares / degrees;
      inference.summary.set([trace, traceSquared, variance, degrees]);
      inference.status[0] =
        usedRows.length > 0 &&
        degrees > 0 &&
        variance >= 0 &&
        Number.isFinite(inference.summary[2]) &&
        Number.isFinite(traceSquared)
          ? 0
          : 2;
      if (inference.status[0] === 0) {
        inference.effectiveParameters.set(effectiveParameters);
        for (const focus of usedRows)
          for (let column = 0; column < width; column++) {
            const squares = responseDerivatives[column][focus].reduce(
              (sum, derivative) => sum + derivative * derivative,
              0
            );
            inference.standardErrors[focus * width + column] = Math.sqrt(
              Math.max(0, squares * variance)
            );
          }
      }
    }
  }
  if (resample) {
    const searchLimit = componentSearchIterationLimitReached.some(Boolean);
    resample.capture(
      current,
      code === GPU_ITERATIVE_REGRESSION_STATUS.CONVERGED && !searchLimit,
      code === GPU_ITERATIVE_REGRESSION_STATUS.ITERATION_LIMIT || searchLimit
    );
  }
  return result;
}

/** CPU MGWR, including full inference, without shader size/work caps; the sweep budget is retained. */
export class CPUMultiscaleGeographicallyWeightedRegressionOperation extends CPUAnalysisOperation {
  constructor(props: MultiscaleGeographicallyWeightedRegressionOperationProps) {
    const id = props.id ?? 'multiscale-geographically-weighted-regression';
    const {bandwidthConfidenceInterval, coefficientConfidenceInterval, ...fitProps} = props;
    props = {
      ...fitProps,
      maximumIterations: props.maximumIterations ?? 32,
      bandwidthSelection: props.bandwidthSelection ? {...props.bandwidthSelection} : undefined,
      bandwidthConfidenceInterval: captureMGWRBandwidthConfidenceIntervalOperation(
        id,
        bandwidthConfidenceInterval
      ),
      coefficientConfidenceInterval: captureMGWRCoefficientConfidenceInterval(
        id,
        coefficientConfidenceInterval,
        Boolean(fitProps.bandwidthCandidates),
        'resource-names'
      ),
      output: captureMGWRFitOperationOutput(props.output),
      inference: props.inference
        ? {...props.inference, output: {...props.inference.output}}
        : undefined
    };
    validateOptions(id, props);
    validateCapacity(id, 'rowCount', props.rowCount);
    validateRequirement(
      id,
      !props.output.conditionalStandardErrors || props.noiseVariance !== undefined,
      'output.conditionalStandardErrors requires noiseVariance'
    );
    validateRequirement(
      id,
      (props.bandwidthCandidates !== undefined) === (props.bandwidthCandidateCount !== undefined),
      'bandwidthCandidates and bandwidthCandidateCount must be supplied together'
    );
    const operation = new GPUMultiscaleGeographicallyWeightedRegressionOperation(props);
    super({
      id,
      inputs: operation.inputs,
      outputs: getContributorOutputDeclarations(operation.outputs),
      execute({inputs}) {
        const response = getCPUOperationFloat32Rows(id, inputs, 'response');
        if (response.length !== props.rowCount)
          throw new Error(`${id} response length must equal rowCount`);
        const result = computeMultiscaleGeographicallyWeightedRegressionOnCPU(
          {
            positions: getCPUOperationFloat32Rows(id, inputs, 'positions', 'float32x2'),
            predictors: getCPUOperationFloat32Rows(id, inputs, 'predictors'),
            response,
            parameters: getCPUOperationFloat32Rows(id, inputs, 'parameters'),
            mask: props.mask ? getCPUOperationUint32Rows(id, inputs, 'mask') : undefined,
            bandwidthCandidates: props.bandwidthCandidates
              ? getCPUOperationFloat32Rows(id, inputs, 'bandwidthCandidates')
              : undefined,
            bandwidthConfidenceIntervalParameters:
              props.bandwidthConfidenceInterval?.parameters !== undefined
                ? getCPUOperationFloat32Rows(id, inputs, 'bandwidthConfidenceParameters')
                : undefined,
            coefficientConfidenceInterval: props.coefficientConfidenceInterval
              ? {
                  responses: props.coefficientConfidenceInterval.responses.map((_, index) =>
                    getCPUOperationFloat32Rows(id, inputs, getMGWRCoefficientResamplePort(index))
                  ),
                  parameters:
                    props.coefficientConfidenceInterval.parameters !== undefined
                      ? getCPUOperationFloat32Rows(id, inputs, 'coefficientConfidenceParameters')
                      : undefined
                }
              : undefined,
            noiseVariance: props.noiseVariance
              ? getCPUOperationFloat32Rows(id, inputs, 'noiseVariance')
              : undefined
          },
          {
            ...props,
            computeBandwidthConfidenceInterval: Boolean(props.bandwidthConfidenceInterval),
            computePartialResponses: props.output.partialResponses !== undefined
          }
        );
        const values = {
          ...result,
          bandwidthConfidenceBounds: result.bandwidthConfidenceInterval?.bounds,
          bandwidthConfidenceValidity: result.bandwidthConfidenceInterval?.validity,
          coefficientConfidenceBounds: result.coefficientConfidenceInterval?.bounds,
          coefficientConfidenceValidity: result.coefficientConfidenceInterval?.validity,
          coefficientConfidenceValidCount: result.coefficientConfidenceInterval?.validCount,
          coefficientConfidenceIterationLimitReached:
            result.coefficientConfidenceInterval?.status.iterationLimitReached,
          inferenceStandardErrors: result.inference?.standardErrors,
          inferenceEffectiveParameters: result.inference?.effectiveParameters,
          inferenceSummary: result.inference?.summary,
          inferenceStatus: result.inference?.status
        };
        return Object.fromEntries(
          Object.entries(operation.outputs).map(([port, output]) => [
            output.value,
            values[port as keyof typeof values] as Float32Array | Uint32Array
          ])
        );
      }
    });
  }
}
