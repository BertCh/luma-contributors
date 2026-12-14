// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRegressionOutputDispatches} from './regression-output-dispatches';

import {validateRegressionAllocations} from './spatial-likelihood-allocations';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUMGWRBandwidthConfidenceInterval} from './mgwr-bandwidth-confidence-intervals/index';
import {
  createMGWRBandwidthConfidenceIntervalNode,
  createMGWRBandwidthEvaluationCaptureNode,
  getMGWRBandwidthEvaluationLength
} from './mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-nodes';
import {validateMGWRBandwidthConfidenceIntervalSelection} from './mgwr-bandwidth-confidence-intervals/mgwr-bandwidth-confidence-interval-parameters';
import type {GPUMGWRCoefficientConfidenceInterval} from './mgwr-coefficient-confidence-intervals/index';
import {
  createMGWRCoefficientConfidenceIntervalNode,
  createMGWRCoefficientResampleCaptureNode,
  createMGWRCoefficientResampleInputNodes,
  type MGWRCoefficientResampleWorkspace
} from './mgwr-coefficient-confidence-intervals/mgwr-coefficient-confidence-interval-nodes';
import {
  captureMGWRCoefficientConfidenceInterval,
  MGWR_MAXIMUM_RESAMPLE_WORK
} from './mgwr-coefficient-confidence-intervals/mgwr-coefficient-confidence-interval-parameters';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getGWRGridScratchSizes} from './gwr-scalability-utils';
import {
  createMultiscaleInference,
  MGWR_INFERENCE_MAXIMUM_ROW_COUNT,
  MGWR_INFERENCE_MAXIMUM_WORK
} from './multiscale-inference';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateCommandNodeBudget,
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  getGPUSphereRadius,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getCandidateLoopWGSL} from './local-weighted-least-squares-wgsl';
import {
  createLocalRegressionGrid,
  getRegressionBindings,
  getRegressionWGSL,
  GPU_LOCAL_REGRESSION_MAXIMUM_ROW_COUNT,
  validateRegressionInputs,
  type LocalRegressionInputs
} from './gpu-generalized-geographically-weighted-regression';
import {GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_DEFAULT_MAXIMUM_SEARCH_ITERATIONS} from './geographically-weighted-regression-parameters';
import {getDefaultGWRGridSize} from './gwr-grid-index';
import {
  MGWR_MAXIMUM_CANDIDATE_COUNT,
  getMultiscaleBandwidthAllocationLengths,
  getMultiscaleBandwidthTableRowCount,
  createMultiscaleBandwidthSelection,
  createMultiscaleBandwidthWorkspace,
  validateMultiscaleBandwidthSelection
} from './mgwr-bandwidth-selection';
import {
  createMultiscaleGlobalFit,
  getMultiscaleGlobalFitPartialLength
} from './multiscale-global-fit';

// Upper bound for grid sort/scan setup, initialization, output and conditional-inference nodes.
// The grid's public primitives do not expose estimates; node specs measure this at the row cap.
const MGWR_FIXED_COMMAND_NODE_ALLOWANCE = 256;
// Reset the missing-response word, then match the draw to the original sample.
const MGWR_RESAMPLE_INPUT_COMMAND_NODE_COUNT = 2;
const CONVERGENCE_WORKGROUP_SIZE = 256;
const CONVERGENCE_MAXIMUM_GROUP_COUNT = 256;
const CONVERGENCE_ELEMENTS_PER_GROUP = 1024;

/** MGWR row codes: global backfit outcome on included rows; excluded rows always have code 1. */
export const GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS = {
  /** Entire coupled backfit reached contribution tolerance. */
  CONVERGED: 0,
  /** Masked row or non-finite input. */
  EXCLUDED: 1,
  /** Singular/insufficient component neighborhood or no usable bandwidth candidate. */
  SINGULAR: 2,
  /** Sweep budget exhausted; coefficients and fitted values retain the finite last iterate. */
  ITERATION_LIMIT: 3,
  /** Invalid tolerance, non-finite contribution/prediction, or float32 coefficient/output overflow. */
  NUMERICAL_FAILURE: 4
} as const;

/** Decode an MGWR row code; it reports coupled backfit convergence, not bandwidth-search convergence. */
export function decodeGPUMultiscaleGeographicallyWeightedRegressionStatus(code: number) {
  switch (code) {
    case GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.CONVERGED:
      return 'converged';
    case GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.EXCLUDED:
      return 'excluded';
    case GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.SINGULAR:
      return 'singular';
    case GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.ITERATION_LIMIT:
      return 'iteration-limit';
    case GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.NUMERICAL_FAILURE:
      return 'numerical-failure';
    default:
      return 'unknown';
  }
}

export type GPUMultiscaleGeographicallyWeightedRegressionProps = Omit<
  LocalRegressionInputs,
  | 'indexGridSize'
  | 'offset'
  | 'parameters'
  | 'inference'
  | 'bandwidthSelection'
  | 'leaveOneOut'
  | 'predictExcluded'
  | 'bandwidthMode'
  | 'maximumNeighborCount'
> & {
  /** Automatic planar finite-support grid from 1024 rows; false forces the bounded dense path. */
  indexGridSize?: readonly [number, number] | false;
  /** Per-component partial-response selection; omitted preserves finite-grid leave-one-out SSE. */
  bandwidthSelection?: {
    criterion?: 'leave-one-out' | 'AICc';
    searchMethod?: 'finite-grid' | 'golden-section';
    maximumSearchIterations?: number;
  };
  /** Akaike-weight intervals from each component's AICc evaluations in the last completed sweep. */
  bandwidthConfidenceInterval?: GPUMGWRBandwidthConfidenceInterval;
  /** Equal-tailed coefficient intervals from independent, fully reselected response refits. */
  coefficientConfidenceInterval?: GPUMGWRCoefficientConfidenceInterval;
  /** `[relativeContributionTolerance, interceptBandwidth, predictorBandwidth0, ...]`. */
  parameters: GraphDataView<'float32'>;
  /** Column-major candidates, including intercept. Golden-section uses two positive bounds per column. */
  bandwidthCandidates?: GraphDataView<'float32'>;
  bandwidthCandidateCount?: number;
  /** Known homoskedastic error variance, required for conditionalStandardErrors. */
  noiseVariance?: GraphDataView<'float32'>;
  /** Full backfitting response-smoother propagation, conditional on selected bandwidth history. */
  inference?: {
    varianceConvention?: 'residual-df' | 'smoother-df';
    output: {
      standardErrors: GraphDataView<'float32'>;
      effectiveParameters: GraphDataView<'float32'>;
      /** trace(S), trace(S' S), estimated variance, residual degrees of freedom. */
      summary: GraphDataView<'float32'>;
      /** 0 valid; 1 unsuccessful fit; 2 nonpositive degrees/variance or nonfinite smoother. */
      status: GraphDataView<'uint32'>;
    };
  };
  output: {
    /** Local coefficients, intercept first. Finite last iterate on convergence or iteration limit; NaN on failure/exclusion. */
    coefficients: GraphDataView<'float32'>;
    fitted: GraphDataView<'float32'>;
    /** Per row GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS. Global backfit outcome propagates to every included row. */
    status: {
      /** One status code per observation. */
      codes: GraphDataView<'uint32'>;
      /** One scalar: number of completed backfit sweeps. */
      iterationCount: GraphDataView<'uint32'>;
      /** One flag per design column, intercept first. One if any golden-section search exhausted its budget this run; independent of backfit convergence. Reset on every submission. */
      componentSearchIterationLimitReached?: GraphDataView<'uint32'>;
    };
    selectedBandwidths?: GraphDataView<'float32'>;
    /**
     * Partial responses used by the last completed update of each component, for prediction.
     * One float32 row per observation and design column, intercept first. Excluded rows and
     * failed fits write NaN. Finite iteration-limit fits retain their last sweep's inputs.
     */
    partialResponses?: GraphDataView<'float32'>;
    /** Conditional on all other fitted component surfaces and selected bandwidths; not full MGWR covariance. */
    conditionalStandardErrors?: GraphDataView<'float32'>;
  };
};

/**
 * Gaussian-response multiscale GWR with per-variable distance bandwidths.
 * Cyclic additive backfitting starts all coefficient surfaces at the global least squares fit (zero with full inference). For each variable, regress
 * the partial residual on that variable using its own spatial kernel, then replace that coefficient
 * surface simultaneously at every location. Optional finite-grid or golden-section selection uses
 * leave-one-out partial-residual SSE (default) or Gaussian AICc during every sweep. Grid ties
 * choose the first candidate. Golden-section uses the shared GWR score tolerance and two bounds,
 * probing the upper endpoint too so infeasible interior points do not hide a feasible fit.
 * AICc selection uses the scalar partial-response smoother trace, as mgwr multi_bw. Full-model
 * inference uses trace(S) = sum_j trace(R_j), with R_j the coupled component response operators
 * (Li and Fotheringham 2020), not the sum of independent scalar smoother traces.
 * No valid candidate invalidates the fit. Stop when the largest relative change in any fitted
 * variable contribution is at most tolerance. The sweep budget defaults to 32; finite unfinished
 * fits publish their last coefficients and fitted values with code 3, while inference requires
 * convergence. Fixed graph depth bounds work and propagates singular
 * univariate fits/non-convergence. Conditional coefficient standard errors, when requested, use the
 * caller-supplied noise variance and the univariate linear-smoother weights, holding all other
 * surfaces and selected bandwidths fixed. They do not include backfit or bandwidth-selection
 * uncertainty. Optional inference instead propagates the full coupled response Jacobian,
 * estimates residual variance and reports bandwidth-history-conditioned MGWR standard errors
 * and effective parameters. No readback or regularization.
 * Optional bandwidthConfidenceInterval uses the last completed sweep's finite AICc evaluations
 * per component, including the golden-section upper-bound probe. The interval is the range of
 * the highest-weight distinct candidates needed to reach the confidence level. The selected
 * bandwidth takes precedence among equal scores. It describes uncertainty within the evaluated
 * candidates and is separate from coefficient inference.
 * Optional coefficientConfidenceInterval reruns initialization, component bandwidth selection and
 * all coupled sweeps for each of 2–32 caller-supplied responses on the original complete-case
 * sample. A draw missing any response on that sample contributes no coefficients. Both grid
 * and golden-section searches are supported. Only converged refits with no search-limit flag contribute.
 * The equal-tailed empirical interval (linear interpolation of order statistics) requires every
 * draw to contribute at that coefficient. The valid draw count and iteration-limit flag are
 * published even when bounds are unavailable. The additional dense work bound is 268,435,456
 * focus–neighbor visits, and the combined graph must fit the same command-node budget.
 * Planar finite-support kernels automatically build the shared GWR grid from 1,024 rows.
 * An explicit grid sets its dimensions; `indexGridSize: false` forces dense traversal. Untruncated Gaussian and
 * great-circle fits use the dense fallback. Limits: 65,536 dense rows, 1,048,576 indexed rows,
 * 24 predictors, 128 backfit sweeps, 32 grid candidates, 64 search iterations and the shared
 * 32,768 command-node budget. When full inference is requested, response.length is at most 128
 * and response.length^3 * (predictorCount + 1) * maximumIterations is at most 268,435,456.
 * Output and inference views require exact lengths; parameters permits spare capacity after
 * its predictorCount + 2 values (tolerance plus one bandwidth per design column).
 * Compile-time: shapes, kernel, index, iteration limits, selection and inference modes, and
 * whether partial responses and interval views are supplied, and the number of response draws.
 * Per-frame: data, mask, tolerance, bandwidths/candidates/bounds, response draws, confidence levels
 * and noise variance.
 */
export class GPUMultiscaleGeographicallyWeightedRegression implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly spatialContext: GPUSpatialContext;
  /** Sphere radius of great-circle distances, or null for planar distances. */
  readonly sphereRadius: number | null;
  readonly props: Omit<GPUMultiscaleGeographicallyWeightedRegressionProps, 'indexGridSize'> & {
    indexGridSize?: readonly [number, number];
  };
  constructor(input: GPUMultiscaleGeographicallyWeightedRegressionProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'spatialContext',
      'positions',
      'predictors',
      'predictorCount',
      'response',
      'mask',
      'parameters',
      'kernel',
      'maximumIterations',
      'indexGridSize',
      'gaussianCutoff',
      'bandwidthSelection',
      'bandwidthConfidenceInterval',
      'coefficientConfidenceInterval',
      'bandwidthCandidates',
      'bandwidthCandidateCount',
      'noiseVariance',
      'inference',
      'output'
    ]);
    const output = captureConstructionFields(captured.output, [
      'coefficients',
      'fitted',
      'status',
      'selectedBandwidths',
      'partialResponses',
      'conditionalStandardErrors'
    ]);
    const inference =
      captured.inference &&
      captureConstructionFields(captured.inference, ['varianceConvention', 'output']);
    const declaredGrid = captured.indexGridSize;
    const requestedGrid =
      declaredGrid &&
      (Object.freeze([declaredGrid[0], declaredGrid[1]]) as readonly [number, number]);
    this.id = captured.id ?? 'multiscale-geographically-weighted-regression';
    const interval =
      captured.bandwidthConfidenceInterval &&
      captureConstructionFields(captured.bandwidthConfidenceInterval, ['parameters', 'output']);
    if (interval)
      validateRequirement(
        this.id,
        Boolean(interval.output),
        'bandwidthConfidenceInterval.output requires bounds and validity views'
      );
    this.spatialContext = resolveGPUSpatialContext(this.id, captured.spatialContext, {
      ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    this.sphereRadius =
      this.spatialContext.metric === 'great-circle'
        ? getGPUSphereRadius(this.spatialContext)
        : null;
    const supportsIndexedTraversal =
      this.sphereRadius === null &&
      (captured.kernel === 'bisquare' || captured.gaussianCutoff !== undefined);
    const indexGridSize =
      requestedGrid === false || !supportsIndexedTraversal
        ? undefined
        : (requestedGrid ?? getDefaultGWRGridSize(captured.response.length));
    this.props = Object.freeze({
      ...captured,
      spatialContext: captured.spatialContext && this.spatialContext,
      indexGridSize: indexGridSize && Object.freeze(indexGridSize),
      bandwidthSelection:
        captured.bandwidthSelection &&
        captureConstructionFields(captured.bandwidthSelection, [
          'criterion',
          'searchMethod',
          'maximumSearchIterations'
        ]),
      bandwidthConfidenceInterval:
        interval &&
        Object.freeze({
          ...interval,
          output: captureConstructionFields(interval.output, ['bounds', 'validity'])
        }),
      coefficientConfidenceInterval: captureMGWRCoefficientConfidenceInterval(
        this.id,
        captured.coefficientConfidenceInterval,
        Boolean(captured.bandwidthCandidates),
        'views'
      ),
      output: Object.freeze({
        ...output,
        status: captureConstructionFields(output.status, [
          'codes',
          'iterationCount',
          'componentSearchIterationLimitReached'
        ])
      }),
      inference:
        inference &&
        Object.freeze({
          ...inference,
          output: captureConstructionFields(inference.output, [
            'standardErrors',
            'effectiveParameters',
            'summary',
            'status'
          ])
        })
    });
    const props = this.props;
    validateCapacity(
      this.id,
      'parameters.length (tolerance plus predictorCount + 1 bandwidths)',
      props.parameters.length,
      props.predictorCount + 2
    );
    validateRegressionInputs(
      this.id,
      {...props, indexGridSize: requestedGrid || props.indexGridSize},
      this.sphereRadius !== null,
      indexGridSize ? undefined : GPU_LOCAL_REGRESSION_MAXIMUM_ROW_COUNT
    );
    validateMultiscaleBandwidthSelection(
      this.id,
      props.bandwidthSelection,
      Boolean(props.bandwidthCandidates),
      props.bandwidthCandidateCount
    );
    const identity = {id: this.id, contributor: 'GPUMultiscaleGeographicallyWeightedRegression'};
    const intervalPorts = props.bandwidthConfidenceInterval;
    if (intervalPorts) {
      validateMGWRBandwidthConfidenceIntervalSelection(
        this.id,
        Boolean(props.bandwidthCandidates),
        props.bandwidthSelection?.criterion
      );
      const columnCount = props.predictorCount + 1;
      for (const [name, view, format, length] of [
        ['output.bounds', intervalPorts.output.bounds, 'float32x2', columnCount],
        ['output.validity', intervalPorts.output.validity, 'uint32', columnCount],
        ['parameters', intervalPorts.parameters, 'float32', 1]
      ] as const) {
        if (name === 'parameters' && view === undefined) continue;
        const path = `bandwidthConfidenceInterval.${name}`;
        validateSinglePackedView(view!, [format], identity, path);
        validateCapacity(this.id, `${path}.length`, view!.length, length, length);
      }
    }
    const selectionNodeCount = !props.bandwidthCandidates
      ? 0
      : props.bandwidthSelection?.searchMethod === 'golden-section'
        ? 3 +
          5 *
            (props.bandwidthSelection.maximumSearchIterations ??
              GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_DEFAULT_MAXIMUM_SEARCH_ITERATIONS)
        : 6;
    const refits = props.coefficientConfidenceInterval;
    const rowCount = props.response.length;
    const columnCount = props.predictorCount + 1;
    const maximumIterations = props.maximumIterations ?? 32;
    if (refits) {
      for (const [index, response] of refits.responses.entries()) {
        const path = `coefficientConfidenceInterval.responses[${index}]`;
        validateSinglePackedView(response, ['float32'], identity, path);
        validateCapacity(this.id, `${path}.length`, response.length, rowCount, rowCount);
      }
      const coefficientCount = rowCount * columnCount;
      const {parameters} = refits;
      for (const [name, view, format, length] of [
        ['output.bounds', refits.output.bounds, 'float32x2', coefficientCount],
        ['output.validity', refits.output.validity, 'uint32', coefficientCount],
        ['output.validCount', refits.output.validCount, 'uint32', coefficientCount],
        [
          'output.status.iterationLimitReached',
          refits.output.status.iterationLimitReached,
          'uint32',
          1
        ],
        ...(parameters === undefined ? [] : [['parameters', parameters, 'float32', 1] as const])
      ] as const) {
        const path = `coefficientConfidenceInterval.${name}`;
        validateSinglePackedView(view, [format], identity, path);
        validateCapacity(this.id, `${path}.length`, view.length, length, length);
      }
    }
    // Snapshot/convergence: three per sweep. Each component adds prepare/fit/inference plus
    // selection. The fixed allowance includes optional publication and public index primitives.
    this.estimatedCommandNodeCount =
      MGWR_FIXED_COMMAND_NODE_ALLOWANCE +
      (intervalPorts ? 1 : 0) +
      maximumIterations *
        (3 +
          columnCount *
            (3 +
              selectionNodeCount +
              (intervalPorts ? 1 : 0) +
              (output.partialResponses ? 1 : 0))) +
      (output.partialResponses ? 1 : 0) +
      (refits
        ? 1 +
          refits.responses.length *
            (MGWR_FIXED_COMMAND_NODE_ALLOWANCE +
              MGWR_RESAMPLE_INPUT_COMMAND_NODE_COUNT +
              maximumIterations * (3 + columnCount * (3 + selectionNodeCount)))
        : 0);
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    if (props.bandwidthCandidates) {
      const count = props.bandwidthCandidateCount ?? 0;
      validateCapacity(
        this.id,
        'bandwidthCandidateCount (when bandwidthCandidates is supplied)',
        count,
        1,
        MGWR_MAXIMUM_CANDIDATE_COUNT
      );
      validateSinglePackedView(props.bandwidthCandidates, ['float32'], this.id);
      const length = (props.predictorCount + 1) * count;
      validateCapacity(
        this.id,
        'bandwidthCandidates.length ((predictorCount + 1) * bandwidthCandidateCount when candidates are supplied)',
        props.bandwidthCandidates.length,
        length,
        length
      );
    } else {
      validateRequirement(
        this.id,
        props.bandwidthCandidateCount === undefined,
        'bandwidthCandidateCount requires bandwidthCandidates'
      );
    }
    if (refits) {
      const evaluationCount = getMultiscaleBandwidthTableRowCount(
        props.bandwidthCandidateCount!,
        props.bandwidthSelection
      );
      validateMaximumCount(
        this.id,
        'coefficientConfidenceInterval work (responses.length * response.length^2 * design columns * maximumIterations * (1 + bandwidth evaluations))',
        refits.responses.length *
          rowCount ** 2 *
          columnCount *
          maximumIterations *
          (1 + evaluationCount),
        MGWR_MAXIMUM_RESAMPLE_WORK
      );
    }
    validateRequirement(
      this.id,
      !props.output.conditionalStandardErrors || Boolean(props.noiseVariance),
      'output.conditionalStandardErrors requires noiseVariance'
    );
    if (props.noiseVariance) {
      validateSinglePackedView(props.noiseVariance, ['float32'], this.id);
      validateCapacity(
        this.id,
        'noiseVariance.length (when noiseVariance is supplied)',
        props.noiseVariance.length,
        1,
        1
      );
    }
    for (const [name, view] of Object.entries(getOutputColumns(props.output))) {
      if (!view) continue;
      const isObservationMatrix =
        name === 'coefficients' ||
        name === 'conditionalStandardErrors' ||
        name === 'partialResponses';
      const format =
        isObservationMatrix || name === 'fitted' || name === 'selectedBandwidths'
          ? 'float32'
          : 'uint32';
      const length =
        name === 'iterations'
          ? 1
          : name === 'selectedBandwidths' || name === 'componentSearchIterationLimitReached'
            ? props.predictorCount + 1
            : props.response.length * (isObservationMatrix ? props.predictorCount + 1 : 1);
      const qualifiedName =
        name === 'status'
          ? 'status.codes'
          : name === 'iterations'
            ? 'status.iterationCount'
            : name === 'componentSearchIterationLimitReached'
              ? `status.${name}`
              : name;
      validateSinglePackedView(view, [format], identity, `output.${qualifiedName}`);
      const condition =
        name === 'iterations'
          ? 'one completed-sweep scalar'
          : name === 'selectedBandwidths' || name === 'componentSearchIterationLimitReached'
            ? 'predictorCount + 1 design columns'
            : isObservationMatrix
              ? 'response.length * (predictorCount + 1)'
              : 'response.length rows';
      validateCapacity(
        this.id,
        `output.${qualifiedName}.length (${condition})`,
        view.length,
        length,
        length
      );
    }
    if (props.inference) {
      validateMaximumCount(
        this.id,
        'response.length (when inference is requested)',
        props.response.length,
        MGWR_INFERENCE_MAXIMUM_ROW_COUNT
      );
      validateMaximumCount(
        this.id,
        'inference work: response.length^3 * (predictorCount + 1) * maximumIterations (when inference is requested)',
        props.response.length ** 3 * (props.predictorCount + 1) * (props.maximumIterations ?? 32),
        MGWR_INFERENCE_MAXIMUM_WORK
      );
      validateRequirement(
        this.id,
        ['residual-df', 'smoother-df'].includes(
          props.inference.varianceConvention ?? 'residual-df'
        ),
        'inference.varianceConvention must be residual-df or smoother-df when inference is requested'
      );
      for (const [name, view] of Object.entries(props.inference.output)) {
        validateSinglePackedView(view, [name === 'status' ? 'uint32' : 'float32'], this.id);
        const length =
          name === 'standardErrors'
            ? props.response.length * (props.predictorCount + 1)
            : name === 'effectiveParameters'
              ? props.predictorCount + 1
              : name === 'summary'
                ? 4
                : 1;
        const condition =
          name === 'standardErrors'
            ? 'response.length * (predictorCount + 1)'
            : name === 'effectiveParameters'
              ? 'predictorCount + 1 design columns'
              : name === 'summary'
                ? 'four inference statistics'
                : 'one inference status scalar';
        validateCapacity(
          this.id,
          `inference.output.${name}.length (${condition}; when inference is requested)`,
          view.length,
          length,
          length
        );
      }
    }
    const coefficientIntervalOutputs = getCoefficientIntervalOutputColumns(refits);
    const outputs = {
      ...getOutputColumns(props.output),
      'bandwidthConfidenceInterval.output.bounds': intervalPorts?.output.bounds,
      'bandwidthConfidenceInterval.output.validity': intervalPorts?.output.validity,
      ...coefficientIntervalOutputs,
      ...Object.fromEntries(
        Object.entries(props.inference?.output ?? {}).map(([name, view]) => [
          `inference.output.${name}`,
          view
        ])
      )
    };
    validateRegressionOutputDispatches(this.id, outputs, [
      ['coefficients', 'fitted', 'status', 'iterations'],
      ['inference.output.summary', 'inference.output.status'],
      ['bandwidthConfidenceInterval.output.bounds', 'bandwidthConfidenceInterval.output.validity'],
      ...(refits ? [Object.keys(coefficientIntervalOutputs)] : []),
      {
        read: ['fitted', 'status'],
        write: ['inference.output.summary', 'inference.output.status']
      },
      {
        read: ['inference.output.summary', 'inference.output.status', 'status'],
        write: ['inference.output.standardErrors', 'inference.output.effectiveParameters']
      }
    ]);
    validateGraphOutputsDisjointFromInputs(this.id, outputs, {
      ...Object.fromEntries(
        getRegressionBindings(props).map(binding => [binding.name, binding.view])
      ),
      bandwidthCandidates: props.bandwidthCandidates,
      noiseVariance: props.output.conditionalStandardErrors ? props.noiseVariance : undefined,
      'bandwidthConfidenceInterval.parameters': intervalPorts?.parameters,
      ...getCoefficientIntervalInputColumns(refits)
    });
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const inputBindings = getRegressionBindings(props);
    const interval = props.bandwidthConfidenceInterval;
    const refits = props.coefficientConfidenceInterval;
    validateGraphChunkBindingRanges(graph, id, {
      ...Object.fromEntries(inputBindings.map(binding => [binding.name, binding.view])),
      bandwidthCandidates: props.bandwidthCandidates,
      noiseVariance: props.output.conditionalStandardErrors ? props.noiseVariance : undefined,
      'bandwidthConfidenceInterval.parameters': interval?.parameters,
      'bandwidthConfidenceInterval.output.bounds': interval?.output.bounds,
      'bandwidthConfidenceInterval.output.validity': interval?.output.validity,
      ...getCoefficientIntervalInputColumns(refits),
      ...getCoefficientIntervalOutputColumns(refits),
      ...getOutputColumns(props.output),
      ...Object.fromEntries(
        Object.entries(props.inference?.output ?? {}).map(([name, view]) => [
          `inference.output.${name}`,
          view
        ])
      )
    });
    if (!refits) return this.getFitCommandNodes(graph, id, props).nodes;

    const coefficientCount = props.response.length * (props.predictorCount + 1);
    const workspaceLength = refits.responses.length * coefficientCount;
    validateRegressionAllocations(graph.device, id, {
      'coefficientConfidenceInterval resample coefficients': workspaceLength,
      'coefficientConfidenceInterval resample iteration limits': refits.responses.length,
      'coefficientConfidenceInterval matched response': props.response.length,
      'coefficientConfidenceInterval missing-response flag': 1
    });
    const {nodes, rowStatus: originalRowStatus} = this.getFitCommandNodes(graph, id, props);
    const matchedResponse = createTransientView(
      graph,
      `${id}-resample-matched-response`,
      'float32',
      props.response.length
    );
    const missingResponse = createTransientView(
      graph,
      `${id}-resample-missing-response`,
      'uint32',
      1
    );
    const workspace: MGWRCoefficientResampleWorkspace = {
      coefficients: createTransientView(
        graph,
        `${id}-resample-coefficients`,
        'float32',
        workspaceLength
      ),
      iterationLimits: createTransientView(
        graph,
        `${id}-resample-iteration-limits`,
        'uint32',
        refits.responses.length
      )
    };
    for (const [resampleIndex, response] of refits.responses.entries()) {
      const refitId = `${id}-coefficient-resample-${resampleIndex}`;
      nodes.push(
        ...createMGWRCoefficientResampleInputNodes(graph, {
          id: refitId,
          originalRowStatus,
          response,
          matchedResponse,
          missingResponse,
          excludedCode: GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.EXCLUDED
        }),
        ...this.getFitCommandNodes(
          graph,
          refitId,
          {...props, response: matchedResponse, mask: undefined},
          {workspace, resampleIndex, missingResponse}
        ).nodes
      );
    }
    nodes.push(
      createMGWRCoefficientConfidenceIntervalNode(graph, id, coefficientCount, refits, workspace)
    );
    return nodes;
  }

  private getFitCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    id: string,
    props: GPUMultiscaleGeographicallyWeightedRegression['props'],
    resample?: {
      workspace: MGWRCoefficientResampleWorkspace;
      resampleIndex: number;
      missingResponse: GraphDataView<'uint32'>;
    }
  ): {nodes: GPUCommandNode<Parameters>[]; rowStatus: GraphDataView<'uint32'>} {
    const interval = resample ? undefined : props.bandwidthConfidenceInterval;
    // Match the ordinary fit's initialization. The smoother and its derivative propagation
    // are only needed for the caller's original full inference outputs.
    const useGlobalFit = !props.inference;
    const publishInference = !resample && props.inference;
    const rowCount = props.response.length;
    const columnCount = props.predictorCount + 1;
    const partialResponses = resample ? undefined : props.output.partialResponses;
    const convergenceGroupCount = Math.min(
      CONVERGENCE_MAXIMUM_GROUP_COUNT,
      Math.max(1, Math.ceil((rowCount * columnCount) / CONVERGENCE_ELEMENTS_PER_GROUP))
    );
    const intervalTableRowCount = interval
      ? getMultiscaleBandwidthTableRowCount(
          props.bandwidthCandidateCount!,
          props.bandwidthSelection
        )
      : 0;
    const intervalEvaluationLength = getMGWRBandwidthEvaluationLength(
      columnCount,
      intervalTableRowCount
    );
    // Interval capture uses slot zero. Append the row-sized partial-response dispatch when requested.
    const captureShapes: (readonly [number])[] = [];
    if (interval) captureShapes.push([intervalTableRowCount]);
    const partialResponseSlot = captureShapes.length;
    if (partialResponses) captureShapes.push([rowCount]);
    const sweepShapes: (readonly [number, number?])[] = resample
      ? [
          [rowCount * columnCount],
          [rowCount],
          [convergenceGroupCount * CONVERGENCE_WORKGROUP_SIZE, CONVERGENCE_WORKGROUP_SIZE]
        ]
      : [];
    validateRegressionAllocations(graph.device, id, {
      'coefficient surfaces': rowCount * columnCount,
      'working parameters': columnCount + 1,
      'iteration state': 2,
      'component search flags': columnCount,
      'convergence partials': 3 * convergenceGroupCount,
      'row pairs': 2 * rowCount,
      ...Object.fromEntries(
        getGWRGridScratchSizes(rowCount, props.indexGridSize ?? null).map(([name, bytes]) => [
          name,
          bytes / 4
        ])
      ),
      ...(publishInference ? {'response smoother': rowCount * rowCount * columnCount} : {}),
      ...(useGlobalFit
        ? {
            'global fit': columnCount,
            'global fit partials': getMultiscaleGlobalFitPartialLength(
              rowCount,
              props.predictorCount
            )
          }
        : {}),
      ...(props.bandwidthCandidates
        ? getMultiscaleBandwidthAllocationLengths(
            rowCount,
            props.bandwidthCandidateCount!,
            props.bandwidthSelection
          )
        : {}),
      ...(interval ? {'bandwidth confidence interval evaluations': intervalEvaluationLength} : {}),
      ...(captureShapes.length ? {'capture dispatch gate': 3 * captureShapes.length} : {}),
      ...(sweepShapes.length ? {'resample dispatch gate': 3 * sweepShapes.length} : {})
    });
    const selectionWorkspace = props.bandwidthCandidates
      ? createMultiscaleBandwidthWorkspace(
          graph,
          id,
          props.response.length,
          props.bandwidthCandidateCount!,
          props.bandwidthSelection
        )
      : undefined;
    const intervalEvaluations = interval
      ? createTransientView(
          graph,
          `${id}-bandwidth-interval-evaluations`,
          'float32',
          intervalEvaluationLength
        )
      : undefined;
    const captureGate = captureShapes.length
      ? createWGSLDispatchGate<Parameters>(graph, {
          id: `${id}-${interval ? 'bandwidth-interval' : 'partial-response'}-capture-dispatch`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          shapes: captureShapes
        })
      : undefined;
    const sweepGate = resample
      ? createWGSLDispatchGate<Parameters>(graph, {
          id: `${id}-sweep-dispatch`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          shapes: sweepShapes
        })
      : undefined;
    // Resamples skip ordinary interval/partial capture, so these gates are mutually exclusive.
    // The scalar convergence decision remains direct because it writes the indirect buffer.
    const stopGate = sweepGate ?? captureGate;
    const disarmGate = stopGate?.disarmWGSL ?? '';
    const snapshotDispatch = sweepGate?.getGate(0);
    const componentDispatch = sweepGate?.getGate(1);
    const convergenceDispatch = sweepGate?.getGate(2);
    const rows = props.response.length;
    const columns = props.predictorCount + 1;
    const maximumIterations = props.maximumIterations ?? 32;
    const first = createTransientView(graph, `${id}-first`, 'float32', rows * columns);
    const second = createTransientView(graph, `${id}-second`, 'float32', rows * columns);
    const previous = createTransientView(graph, `${id}-previous`, 'float32', rows * columns);
    const state = createTransientView(graph, `${id}-state`, 'uint32', 2);
    const componentSearchIterationLimitReached =
      (resample ? undefined : props.output.status.componentSearchIterationLimitReached) ??
      createTransientView(graph, `${id}-component-search-limit`, 'uint32', columns);
    const workingParameters = createTransientView(
      graph,
      `${id}-working-parameters`,
      'float32',
      columns + 1
    );
    // Per-workgroup partials (largest change, first non-finite element key, included row count).
    const convergencePartials = createTransientView(
      graph,
      `${id}-convergence-partials`,
      'uint32',
      3 * convergenceGroupCount
    );
    const gridSetup = createLocalRegressionGrid(
      graph,
      id,
      {...props, indexGridSize: props.indexGridSize || undefined},
      this.sphereRadius
    );
    const effective = gridSetup.props;
    const isGrid = gridSetup.grid !== undefined;
    const bindings = getRegressionBindings({...effective, parameters: workingParameters});
    const common = getRegressionWGSL(effective, {sphereRadius: this.sphereRadius});
    // Grid kernels bind positions and a per-row (partial response, predictor value) pair instead
    // of the predictors and response, so they stay within eight storage buffers.
    const gridBindings = gridSetup.grid
      ? [
          {
            name: 'cellOffsets',
            view: gridSetup.grid.cellOffsets,
            type: 'u32' as const,
            access: 'read' as const
          },
          {
            name: 'sortedIds',
            view: gridSetup.grid.sortedIds,
            type: 'u32' as const,
            access: 'read' as const
          }
        ]
      : [];
    const gridCommon = `${getRegressionWGSL(effective, {
      sphereRadius: this.sphereRadius,
      grid: effective.indexGridSize,
      neighborhoodOnly: true
    })}
fn isActive(row: u32) -> bool { return isFiniteBits(pairs[pairsOffset + 2u * row]); }`;
    const pairs =
      isGrid || props.bandwidthCandidates
        ? createTransientView(graph, `${id}-pairs`, 'float32', 2 * rows)
        : undefined;
    const loop = (body: string) => `{\n${getCandidateLoopWGSL(body, true, 'isActive(row)')}\n}`;
    // Full-inference propagation starts from zero surfaces, so only fits without it start every
    // surface at the global ordinary least squares coefficients. This is this kernel's starting
    // point, not a claim about a reference package: a package that starts from a single-bandwidth
    // GWR fit reaches the same fixed point when it is unique, with different iteration counts and
    // a different result when the iteration limit stops the backfitting first.
    const globalFit = useGlobalFit
      ? createTransientView(graph, `${id}-global-fit`, 'float32', columns)
      : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [...gridSetup.nodes];
    if (globalFit) {
      nodes.push(
        ...createMultiscaleGlobalFit(graph, {
          id,
          rowCount: rows,
          predictorCount: props.predictorCount,
          bindings: bindings.filter(binding => binding.name !== 'parameters'),
          declarations: common,
          output: globalFit
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-initialize`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'initialize',
        invocationCount: rows * columns,
        bindings: [
          {name: 'coefficients', view: first, type: 'f32', access: 'read_write'},
          {name: 'state', view: state, type: 'u32', access: 'read_write'},
          {
            name: 'componentSearchIterationLimitReached',
            view: componentSearchIterationLimitReached,
            type: 'u32',
            access: 'read_write'
          },
          ...(stopGate ? [stopGate.binding] : []),
          ...(resample
            ? [
                {
                  name: 'missingResponse',
                  view: resample.missingResponse,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          ...(globalFit
            ? [{name: 'globalFit', view: globalFit, type: 'f32' as const, access: 'read' as const}]
            : [])
        ],
        body: `coefficients[coefficientsOffset + index] = ${globalFit ? `globalFit[globalFitOffset + index % ${columns}u]` : '0.0'};
if (index < ${columns}u) { componentSearchIterationLimitReached[componentSearchIterationLimitReachedOffset + index] = 0u; }
if (index == 0u) { state[stateOffset] = 3u; state[stateOffset + 1u] = 0u; ${stopGate?.armWGSL ?? ''}${
          resample
            ? `
  if (missingResponse[missingResponseOffset] != 0u) {
    state[stateOffset] = ${GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS.EXCLUDED}u; ${disarmGate}
  }`
            : ''
        } }`
      })
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-parameters`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'parameters',
        invocationCount: columns + 1,
        bindings: [
          {name: 'source', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'parameters', view: workingParameters, type: 'f32', access: 'read_write'}
        ],
        body: 'parameters[parametersOffset + index] = source[sourceOffset + index];'
      })
    );
    const inference = publishInference
      ? createMultiscaleInference(graph, this, workingParameters, state)
      : undefined;
    if (inference) nodes.push(inference.initialize());
    let current = first;
    let next = second;
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-snapshot-${iteration}`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'snapshot',
          invocationCount: rows * columns,
          ...snapshotDispatch,
          bindings: [
            {name: 'source', view: current, type: 'f32', access: 'read'},
            {name: 'destination', view: previous, type: 'f32', access: 'read_write'}
          ],
          body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
        })
      );
      for (let column = 0; column < columns; column++) {
        // The dense fit and its capture use the same subtraction order and coefficient surface.
        const getDensePartialResponseWGSL = (row: string, declaration: string) =>
          `${declaration}partial = response[responseOffset + ${row}];
  for (var other = 0u; other < ${columns}u; other++) {
    if (other != ${column}u) { partial -= predictor(${row}, other) * source[sourceOffset + ${row} * ${columns}u + other]; }
  }`;
        if (pairs) {
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-prepare-${iteration}-${column}`,
              operation: 'GPUMultiscaleGeographicallyWeightedRegression',
              variant: `prepare-${column}`,
              invocationCount: rows,
              ...componentDispatch,
              bindings: [
                ...bindings.filter(binding => binding.name !== 'parameters'),
                {name: 'source', view: current, type: 'f32', access: 'read'},
                {name: 'destination', view: next, type: 'f32', access: 'read_write'},
                {name: 'pairs', view: pairs, type: 'f32', access: 'read_write'}
              ],
              declarations: common,
              body: `var partial = response[responseOffset + index];
for (var other = 0u; other < ${columns}u; other++) {
  destination[destinationOffset + index * ${columns}u + other] = source[sourceOffset + index * ${columns}u + other];
  if (other != ${column}u) { partial -= predictor(index, other) * source[sourceOffset + index * ${columns}u + other]; }
}
pairs[pairsOffset + 2u * index] = select(getNaN(), partial, included(index));
pairs[pairsOffset + 2u * index + 1u] = predictor(index, ${column}u);`
            })
          );
        }
        if (partialResponses && captureGate) {
          // The indexed fit consumes prepared pairs. The dense fit computes its partials inline,
          // including when the bandwidth search uses a prepared pair buffer.
          const preparedPairs = isGrid ? pairs : undefined;
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-partial-response-${iteration}-${column}`,
              operation: 'GPUMultiscaleGeographicallyWeightedRegression',
              variant: `partial-response-${column}`,
              invocationCount: rows,
              ...captureGate.getGate(partialResponseSlot),
              bindings: [
                ...(preparedPairs
                  ? [
                      {
                        name: 'pairs',
                        view: preparedPairs,
                        type: 'f32' as const,
                        access: 'read' as const
                      }
                    ]
                  : [
                      ...bindings.filter(binding => binding.name !== 'parameters'),
                      {name: 'source', view: current, type: 'f32' as const, access: 'read' as const}
                    ]),
                {
                  name: 'partials',
                  view: partialResponses,
                  type: 'f32',
                  access: 'read_write'
                }
              ],
              declarations: preparedPairs ? '' : common,
              body: `${
                preparedPairs
                  ? 'let partial = pairs[pairsOffset + 2u * index];'
                  : `var partial = getNaN();
if (included(index)) {
  ${getDensePartialResponseWGSL('index', '')}
}`
              }
partials[partialsOffset + index * ${columns}u + ${column}u] = partial;`
            })
          );
        }
        if (props.bandwidthCandidates && pairs && selectionWorkspace) {
          nodes.push(
            ...createMultiscaleBandwidthSelection(graph, {
              id: `${id}-selection-${iteration}-${column}`,
              positions: effective.positions,
              pairs,
              gridBindings,
              common: gridCommon,
              hasGrid: isGrid,
              rows,
              column,
              candidates: props.bandwidthCandidates,
              candidateCount: props.bandwidthCandidateCount!,
              selection: props.bandwidthSelection,
              parameters: workingParameters,
              state,
              componentSearchIterationLimitReached,
              workspace: selectionWorkspace
            })
          );
          if (intervalEvaluations && captureGate)
            nodes.push(
              createMGWRBandwidthEvaluationCaptureNode(graph, {
                id: `${id}-selection-${iteration}-${column}-capture-interval`,
                column,
                table: selectionWorkspace.table,
                tableRowCount: selectionWorkspace.tableRows,
                tableStride: selectionWorkspace.tableStride,
                gate: captureGate,
                evaluations: intervalEvaluations
              })
            );
        }
        nodes.push(
          isGrid && pairs
            ? createWGSLKernelNode(graph, {
                id: `${id}-sweep-${iteration}-column-${column}`,
                operation: 'GPUMultiscaleGeographicallyWeightedRegression',
                variant: `column-${column}`,
                invocationCount: rows,
                ...componentDispatch,
                bindings: [
                  {name: 'positions', view: effective.positions, type: 'f32', access: 'read'},
                  {name: 'pairs', view: pairs, type: 'f32', access: 'read'},
                  {name: 'parameters', view: workingParameters, type: 'f32', access: 'read'},
                  {name: 'destination', view: next, type: 'f32', access: 'read_write'},
                  {name: 'state', view: state, type: 'u32', access: 'read'},
                  ...gridBindings
                ],
                declarations: gridCommon,
                body: `if (state[stateOffset] != 3u) { return; }
var coefficient = getNaN(); let bandwidth = parameters[parametersOffset + ${column + 1}u];
if (isActive(index) && bandwidth > 0.0 && isFiniteBits(bandwidth)) {
  var numerator = 0.0; var denominator = 0.0;
  let origin = getPosition(index);
  ${loop(`let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    let value = pairs[pairsOffset + 2u * row + 1u]; let partial = pairs[pairsOffset + 2u * row];
    numerator += weight * value * partial; denominator += weight * value * value;`)}
  if (denominator > 0.0 && isFiniteBits(denominator)) { coefficient = numerator / denominator; }
}
destination[destinationOffset + index * ${columns}u + ${column}u] = coefficient;`
              })
            : createWGSLKernelNode(graph, {
                id: `${id}-sweep-${iteration}-column-${column}`,
                operation: 'GPUMultiscaleGeographicallyWeightedRegression',
                variant: `column-${column}`,
                invocationCount: rows,
                ...componentDispatch,
                bindings: [
                  ...bindings,
                  {name: 'source', view: current, type: 'f32', access: 'read'},
                  {name: 'destination', view: next, type: 'f32', access: 'read_write'},
                  {name: 'state', view: state, type: 'u32', access: 'read'}
                ],
                declarations: common,
                body: `for (var column = 0u; column < ${columns}u; column++) { destination[destinationOffset + index * ${columns}u + column] = source[sourceOffset + index * ${columns}u + column]; }
if (state[stateOffset] != 3u) { return; }
var coefficient = getNaN(); let bandwidth = parameters[parametersOffset + ${column + 1}u];
if (included(index) && bandwidth > 0.0 && isFiniteBits(bandwidth)) {
  var numerator = 0.0; var denominator = 0.0;
  for (var row = 0u; row < ${rows}u; row++) {
    if (!included(row)) { continue; }
    let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    ${getDensePartialResponseWGSL('row', 'var ')}
    let value = predictor(row, ${column}u); numerator += weight * value * partial; denominator += weight * value * value;
  }
  if (denominator > 0.0 && isFiniteBits(denominator)) { coefficient = numerator / denominator; }
}
destination[destinationOffset + index * ${columns}u + ${column}u] = coefficient;`
              })
        );
        if (inference) nodes.push(inference.advance(iteration, column));
        [current, next] = [next, current];
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-convergence-${iteration}`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'convergence',
          invocationCount: convergenceGroupCount * CONVERGENCE_WORKGROUP_SIZE,
          workgroupSize: CONVERGENCE_WORKGROUP_SIZE,
          guardIndex: false,
          ...convergenceDispatch,
          bindings: [
            ...bindings.filter(binding => binding.name !== 'parameters'),
            {name: 'source', view: current, type: 'f32', access: 'read'},
            {name: 'previous', view: previous, type: 'f32', access: 'read'},
            {name: 'partials', view: convergencePartials, type: 'u32', access: 'read_write'},
            {name: 'state', view: state, type: 'u32', access: 'read'}
          ],
          declarations: `${common}
var<workgroup> sharedChange: array<f32, ${CONVERGENCE_WORKGROUP_SIZE}>;
var<workgroup> sharedKey: array<u32, ${CONVERGENCE_WORKGROUP_SIZE}>;
var<workgroup> sharedCount: array<u32, ${CONVERGENCE_WORKGROUP_SIZE}>;`,
          // Each thread strides over the flattened (row, column) elements and keeps the largest
          // relative change, the lowest flat element key of a non-finite value, and its included
          // row count; a workgroup tree merges them into one partial. Maximum, minimum and
          // integer sums are order independent, so the decision equals the serial scan exactly.
          body: `let isRunning = state[stateOffset] == 3u;
var localChange = 0.0; var localKey = 0xffffffffu; var localCount = 0u;
let elementCount = select(0u, ${rows * columns}u, isRunning);
for (var element = index; element < elementCount; element += INVOCATION_COUNT) {
  let row = element / ${columns}u; let column = element % ${columns}u;
  if (!included(row)) { continue; }
  if (column == 0u) { localCount++; }
  let coefficient = source[sourceOffset + element];
  // Key bit 0 distinguishes a non-finite contribution (state 4) from a coefficient (state 2).
  if (!isFiniteBits(coefficient)) {
    let isInfinity = (bitcast<u32>(coefficient) & 0x7fffffffu) == 0x7f800000u;
    localKey = element * 2u + select(0u, 1u, isInfinity); break;
  }
  if (column == 0u) {
    var prediction = 0.0;
    var predictionInputsFinite = true;
    for (var predictionColumn = 0u; predictionColumn < ${columns}u; predictionColumn++) {
      let predictionCoefficient = source[sourceOffset + row * ${columns}u + predictionColumn];
      predictionInputsFinite = predictionInputsFinite && isFiniteBits(predictionCoefficient);
      prediction += predictor(row, predictionColumn) * predictionCoefficient;
    }
    if (predictionInputsFinite && !isFiniteBits(prediction)) { localKey = element * 2u + 1u; break; }
  }
  let contribution = predictor(row, column) * coefficient;
  let previousContribution = predictor(row, column) * previous[previousOffset + element];
  if (!isFiniteBits(contribution) || !isFiniteBits(previousContribution)) { localKey = element * 2u + 1u; break; }
  localChange = max(localChange, abs(contribution - previousContribution) / max(1.0, abs(previousContribution)));
}
sharedChange[localInvocationIndex] = localChange; sharedKey[localInvocationIndex] = localKey; sharedCount[localInvocationIndex] = localCount;
workgroupBarrier();
for (var stride = ${CONVERGENCE_WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride >> 1u) {
  if (localInvocationIndex < stride) {
    sharedChange[localInvocationIndex] = max(sharedChange[localInvocationIndex], sharedChange[localInvocationIndex + stride]);
    sharedKey[localInvocationIndex] = min(sharedKey[localInvocationIndex], sharedKey[localInvocationIndex + stride]);
    sharedCount[localInvocationIndex] += sharedCount[localInvocationIndex + stride];
  }
  workgroupBarrier();
}
if (localInvocationIndex == 0u) {
  let group = index / ${CONVERGENCE_WORKGROUP_SIZE}u;
  partials[partialsOffset + 3u * group] = bitcast<u32>(sharedChange[0]);
  partials[partialsOffset + 3u * group + 1u] = sharedKey[0];
  partials[partialsOffset + 3u * group + 2u] = sharedCount[0];
}`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-convergence-decide-${iteration}`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'convergence-decide',
          // contract-allow: single-invocation -- convergence partials are capped by CONVERGENCE_MAXIMUM_GROUP_COUNT = 256.
          invocationCount: 1,
          bindings: [
            {name: 'parameters', view: workingParameters, type: 'f32', access: 'read'},
            {name: 'partials', view: convergencePartials, type: 'u32', access: 'read'},
            {name: 'state', view: state, type: 'u32', access: 'read_write'},
            ...(stopGate ? [stopGate.binding] : [])
          ],
          declarations: IS_FINITE_BITS_WGSL,
          body: `if (state[stateOffset] != 3u) { return; }
state[stateOffset + 1u] += 1u;
let tolerance = parameters[parametersOffset]; if (!(tolerance > 0.0) || !isFiniteBits(tolerance)) { state[stateOffset] = 4u; ${disarmGate} return; }
var maximumChange = 0.0; var firstKey = 0xffffffffu; var count = 0u;
for (var group = 0u; group < ${convergenceGroupCount}u; group++) {
  maximumChange = max(maximumChange, bitcast<f32>(partials[partialsOffset + 3u * group]));
  firstKey = min(firstKey, partials[partialsOffset + 3u * group + 1u]);
  count += partials[partialsOffset + 3u * group + 2u];
}
if (firstKey != 0xffffffffu) { state[stateOffset] = select(2u, 4u, (firstKey & 1u) == 1u); ${disarmGate} return; }
if (count == 0u) { state[stateOffset] = 1u; ${disarmGate} }
else if (maximumChange <= tolerance) { state[stateOffset] = 0u; ${disarmGate} }`
        })
      );
    }
    // Publish separately to keep every kernel within the default eight-storage-buffer limit.
    const outputState = createTransientView(graph, `${id}-output-state`, 'uint32', rows);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-row-status`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'row-status',
        invocationCount: rows,
        bindings: [
          ...bindings,
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'rowStatus', view: outputState, type: 'u32', access: 'read_write'}
        ],
        declarations: common,
        body: 'rowStatus[rowStatusOffset + index] = select(1u, state[stateOffset], included(index));'
      })
    );
    if (resample) {
      const fitStatus = GPU_MULTISCALE_GEOGRAPHICALLY_WEIGHTED_REGRESSION_STATUS;
      nodes.push(
        createMGWRCoefficientResampleCaptureNode(graph, {
          id,
          resampleIndex: resample.resampleIndex,
          workspace: resample.workspace,
          coefficientCount: rows * columns,
          columnCount: columns,
          initialSurface: first,
          alternateSurface: second,
          rowStatus: outputState,
          state,
          searchLimits: componentSearchIterationLimitReached,
          convergedCode: fitStatus.CONVERGED,
          iterationLimitCode: fitStatus.ITERATION_LIMIT
        })
      );
      return {nodes, rowStatus: outputState};
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPUMultiscaleGeographicallyWeightedRegression',
        variant: 'publish',
        invocationCount: rows,
        bindings: [
          {name: 'source', view: current, type: 'f32', access: 'read'},
          {name: 'rowStatus', view: outputState, type: 'u32', access: 'read'},
          {name: 'predictors', view: props.predictors, type: 'f32', access: 'read'},
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {
            name: 'coefficients',
            view: props.output.coefficients,
            type: 'f32',
            access: 'read_write'
          },
          {name: 'fitted', view: props.output.fitted, type: 'f32', access: 'read_write'},
          {name: 'status', view: props.output.status.codes, type: 'u32', access: 'read_write'},
          {
            name: 'iterations',
            view: props.output.status.iterationCount,
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: GET_NAN_WGSL,
        body: `let code = rowStatus[rowStatusOffset + index]; var prediction = 0.0;
for (var column = 0u; column < ${columns}u; column++) {
  let coefficient = select(getNaN(), source[sourceOffset + index * ${columns}u + column], code == 0u || code == 3u);
  coefficients[coefficientsOffset + index * ${columns}u + column] = coefficient;
  var value = 1.0; if (column > 0u) { value = predictors[predictorsOffset + index * ${props.predictorCount}u + column - 1u]; }
  prediction += value * coefficient;
}
fitted[fittedOffset + index] = prediction; status[statusOffset + index] = code;
if (index == 0u) { iterations[iterationsOffset] = state[stateOffset + 1u]; }`
      })
    );
    if (partialResponses) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-invalidate-partial-responses`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'invalidate-partial-responses',
          invocationCount: rows * columns,
          bindings: [
            {name: 'rowStatus', view: outputState, type: 'u32', access: 'read'},
            {
              name: 'partials',
              view: partialResponses,
              type: 'f32',
              access: 'read_write'
            }
          ],
          declarations: GET_NAN_WGSL,
          body: `let code = rowStatus[rowStatusOffset + index / ${columns}u];
if (code != 0u && code != 3u) { partials[partialsOffset + index] = getNaN(); }`
        })
      );
    }
    if (props.output.selectedBandwidths)
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-bandwidths`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'publish-bandwidths',
          invocationCount: columns,
          bindings: [
            {name: 'parameters', view: workingParameters, type: 'f32', access: 'read'},
            {
              name: 'bandwidths',
              view: props.output.selectedBandwidths,
              type: 'f32',
              access: 'read_write'
            }
          ],
          body: 'bandwidths[bandwidthsOffset + index] = parameters[parametersOffset + index + 1u];'
        })
      );
    if (isGrid && pairs && props.output.conditionalStandardErrors && props.noiseVariance) {
      for (let column = 0; column < columns; column++) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-conditional-prepare-${column}`,
            operation: 'GPUMultiscaleGeographicallyWeightedRegression',
            variant: `conditional-prepare-${column}`,
            invocationCount: rows,
            bindings: [
              ...bindings.filter(binding => binding.name !== 'parameters'),
              {name: 'pairs', view: pairs, type: 'f32', access: 'read_write'}
            ],
            declarations: common,
            body: `pairs[pairsOffset + 2u * index] = select(getNaN(), 0.0, included(index));
pairs[pairsOffset + 2u * index + 1u] = predictor(index, ${column}u);`
          }),
          createWGSLKernelNode(graph, {
            id: `${id}-conditional-inference-${column}`,
            operation: 'GPUMultiscaleGeographicallyWeightedRegression',
            variant: `conditional-inference-${column}`,
            invocationCount: rows,
            bindings: [
              {name: 'positions', view: effective.positions, type: 'f32', access: 'read'},
              {name: 'pairs', view: pairs, type: 'f32', access: 'read'},
              {name: 'parameters', view: workingParameters, type: 'f32', access: 'read'},
              {name: 'noiseVariance', view: props.noiseVariance, type: 'f32', access: 'read'},
              {name: 'state', view: state, type: 'u32', access: 'read'},
              {
                name: 'standardErrors',
                view: props.output.conditionalStandardErrors,
                type: 'f32',
                access: 'read_write'
              },
              ...gridBindings
            ],
            declarations: gridCommon,
            body: `var standardError = getNaN(); let noise = noiseVariance[noiseVarianceOffset];
if (state[stateOffset] == 0u && isActive(index) && noise >= 0.0 && isFiniteBits(noise)) {
  let bandwidth = parameters[parametersOffset + ${column + 1}u]; var numerator = 0.0; var denominator = 0.0;
  let origin = getPosition(index);
  ${loop(`let weight = spatialWeight(index, row, bandwidth); if (!(weight > 0.0)) { continue; }
    let value = pairs[pairsOffset + 2u * row + 1u];
    denominator += weight * value * value; numerator += weight * weight * value * value;`)}
  if (denominator > 0.0) { let estimate = sqrt(noise * numerator) / denominator; if (isFiniteBits(estimate)) { standardError = estimate; } }
}
standardErrors[standardErrorsOffset + index * ${columns}u + ${column}u] = standardError;`
          })
        );
      }
    } else if (props.output.conditionalStandardErrors && props.noiseVariance)
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-conditional-inference`,
          operation: 'GPUMultiscaleGeographicallyWeightedRegression',
          variant: 'conditional-inference',
          invocationCount: rows * columns,
          bindings: [
            ...bindings,
            {name: 'noiseVariance', view: props.noiseVariance, type: 'f32', access: 'read'},
            {name: 'state', view: state, type: 'u32', access: 'read'},
            {
              name: 'standardErrors',
              view: props.output.conditionalStandardErrors,
              type: 'f32',
              access: 'read_write'
            }
          ],
          declarations: common,
          body: `let focus = index / ${columns}u; let column = index % ${columns}u;
var standardError = getNaN(); let noise = noiseVariance[noiseVarianceOffset];
if (state[stateOffset] == 0u && included(focus) && noise >= 0.0 && isFiniteBits(noise)) {
  let bandwidth = parameters[parametersOffset + column + 1u]; var numerator = 0.0; var denominator = 0.0;
  for (var row = 0u; row < ${rows}u; row++) {
    if (!included(row)) { continue; }
    let weight = spatialWeight(focus, row, bandwidth); let value = predictor(row, column);
    denominator += weight * value * value; numerator += weight * weight * value * value;
  }
  if (denominator > 0.0) { let estimate = sqrt(noise * numerator) / denominator; if (isFiniteBits(estimate)) { standardError = estimate; } }
}
standardErrors[standardErrorsOffset + index] = standardError;`
        })
      );
    if (inference) nodes.push(...inference.finish());
    if (interval && intervalEvaluations && selectionWorkspace)
      nodes.push(
        createMGWRBandwidthConfidenceIntervalNode(graph, {
          id,
          columnCount,
          tableRowCount: selectionWorkspace.tableRows,
          state,
          workingParameters,
          evaluations: intervalEvaluations,
          interval
        })
      );
    return {nodes, rowStatus: outputState};
  }
}

function getOutputColumns(output: GPUMultiscaleGeographicallyWeightedRegressionProps['output']) {
  const {status, ...columns} = output;
  return {
    ...columns,
    status: status.codes,
    iterations: status.iterationCount,
    componentSearchIterationLimitReached: status.componentSearchIterationLimitReached
  };
}

function getCoefficientIntervalInputColumns(
  interval: GPUMGWRCoefficientConfidenceInterval | undefined
) {
  if (!interval) return {};
  return {
    'coefficientConfidenceInterval.parameters': interval.parameters,
    ...Object.fromEntries(
      interval.responses.map(
        (response, index) =>
          [`coefficientConfidenceInterval.responses[${index}]`, response] as const
      )
    )
  };
}

function getCoefficientIntervalOutputColumns(
  interval: GPUMGWRCoefficientConfidenceInterval | undefined
) {
  if (!interval) return {};
  return {
    'coefficientConfidenceInterval.output.bounds': interval.output.bounds,
    'coefficientConfidenceInterval.output.validity': interval.output.validity,
    'coefficientConfidenceInterval.output.validCount': interval.output.validCount,
    'coefficientConfidenceInterval.output.status.iterationLimitReached':
      interval.output.status.iterationLimitReached
  };
}
