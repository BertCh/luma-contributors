// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getParetoRankingCommandNodeCount,
  getParetoRankingCommandNodes
} from './pareto-ranking-nodes';
import {
  DEFAULT_PARETO_MAXIMUM_ITERATIONS,
  GPU_PARETO_RANKING_MAXIMUM_ITERATIONS,
  GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT,
  GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
} from './pareto-ranking-parameters';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'unresolvedCount',
  'invalidCount'
] as const;

/**
 * Each destination contains one uint32. Iterations count completed fronts; convergence means
 * every valid row was ranked. Invalid rows include masked rows. Unresolved rows are valid
 * rows left unranked by the iteration budget.
 */
export type GPUParetoRankingStatus = Required<
  GPUIterationStatusPort & Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> & GPUInvalidStatusPort
>;

export type GPUParetoRankingOutput = {
  /** Per-row zero-based front rank, or GPU_PARETO_RANKING_MISSING_ROW when unranked. */
  rank: GraphDataView<'uint32'>;
  /** Per-row normalized NSGA-II crowding distance. Infinite at front boundaries. NaN for unranked rows or detected underflow. */
  crowdingDistance: GraphDataView<'float32'>;
  /** Number of valid rows strictly dominating each row in the original population. Zero for excluded rows. */
  dominanceCount: GraphDataView<'uint32'>;
  /** One for eligible rows, including unresolved rows; zero for excluded rows. */
  validity: GraphDataView<'uint32'>;
  /** Lowest-index row attaining the best weighted score per vector, or GPU_PARETO_RANKING_MISSING_ROW. */
  bestRows: GraphDataView<'uint32'>;
  /** Number of vectors won by each row divided by weightVectorCount. Zero for excluded rows. */
  bestFraction: GraphDataView<'float32'>;
  status: GPUParetoRankingStatus;
};

export type GPUParetoRankingProps = {
  /** Prefix for nodes and transient buffers. Defaults to 'GPUParetoRanking'. */
  id?: string;
  /** Packed float32 row-major objective matrix with rowCount × objectiveCount values. */
  objectives: GraphDataView<'float32'>;
  /** Number of objective columns, 1–16. */
  objectiveCount: number;
  /** Optional uint32 view with one word per row. Zero excludes a row. */
  mask?: GraphDataView<'uint32'>;
  /** Packed directions and weight vectors from getGPUParetoRankingParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Number of weight vectors, 1–64. */
  weightVectorCount: number;
  /** Fronts to resolve, 0–1024. Defaults to the smaller of rowCount and 64. */
  maximumIterations?: number;
  /** Caller-owned views. Per-row views contain rowCount elements. */
  output: GPUParetoRankingOutput;
};

/**
 * Exact non-dominated sorting of finite objectives. Tiled all-pairs comparisons build incoming
 * dominance counts, and GPU-gated rounds peel whole fronts. Equal objective vectors never
 * dominate each other. A masked or nonfinite row is excluded from all results.
 *
 * Crowding uses the sum of front-range-normalized neighboring gaps. Sorting is stable by
 * input row index on objective ties. Fronts with one or two rows get infinite distance;
 * in larger fronts nonconstant objectives mark endpoints infinite, and constant objectives
 * contribute zero. Distances use float32 arithmetic. The GPU reports NaN for a crowding sum below
 * 2⁻⁹⁷ if any nonzero gap normalizes to zero or a subnormal, or if scaling sends one of that gap's
 * nonzero neighbors to zero or a subnormal. The row still has its usual validity and rank.
 *
 * Weighted winners use exact products and sums of the supplied float32 values, with minimize
 * objectives negated. They are computed over all eligible rows regardless of the peeling budget.
 * Equal mathematical scores resolve to the lowest input row index.
 * A malformed weight vector in the parameter view has no winner; a malformed direction
 * excludes every row. Fractions have the full vector count as the denominator.
 *
 * Compile-time: id, row count (derived from objectives.length), objectiveCount, weightVectorCount,
 * maximumIterations, and the identity and shape of each input/output view.
 * Per-frame: objective, mask, and parameter contents. Output buffers are overwritten on replay.
 */
export class GPUParetoRanking implements GPUCommandNodeProducer {
  readonly id: string;
  readonly rowCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUParetoRankingProps>;
  private readonly maximumIterations: number;

  constructor(inputProps: GPUParetoRankingProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'objectives',
      'objectiveCount',
      'mask',
      'parameters',
      'weightVectorCount',
      'maximumIterations',
      'output'
    ]);
    const id = props.id ?? 'GPUParetoRanking';
    const identity = {id, contributor: 'GPUParetoRanking'};
    validateRequirement(identity, Boolean(props.output), 'output must contain the result views');
    const outputFields = captureConstructionFields(props.output, [
      'rank',
      'crowdingDistance',
      'dominanceCount',
      'validity',
      'bestRows',
      'bestFraction',
      'status'
    ]);
    validateRequirement(
      identity,
      Boolean(outputFields.status),
      'output.status must contain the status views'
    );
    const status = captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS);
    const output = Object.freeze({...outputFields, status});
    const {objectives, objectiveCount, mask, parameters, weightVectorCount} = props;
    validateCapacity(
      identity,
      'objectiveCount',
      objectiveCount,
      1,
      GPU_PARETO_RANKING_MAXIMUM_OBJECTIVE_COUNT
    );
    validateCapacity(
      identity,
      'weightVectorCount',
      weightVectorCount,
      1,
      GPU_PARETO_RANKING_MAXIMUM_WEIGHT_VECTOR_COUNT
    );
    validateSinglePackedView(objectives, ['float32'], identity, 'objectives');
    validateRequirement(
      identity,
      objectives.length % objectiveCount === 0,
      'objectives length must be a multiple of objectiveCount'
    );
    const rowCount = objectives.length / objectiveCount;
    validateCapacity(
      identity,
      'rowCount (objectives rows)',
      rowCount,
      1,
      GPU_PARETO_RANKING_MAXIMUM_ROW_COUNT
    );
    const maximumIterations =
      props.maximumIterations ?? Math.min(rowCount, DEFAULT_PARETO_MAXIMUM_ITERATIONS);
    validateCapacity(
      identity,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_PARETO_RANKING_MAXIMUM_ITERATIONS
    );
    const validateView = (
      name: string,
      view: GraphDataView,
      format: 'uint32' | 'float32',
      length: number
    ) => {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(identity, name, view, length);
    };
    validateView('parameters', parameters, 'float32', (weightVectorCount + 1) * objectiveCount);
    if (mask !== undefined) validateView('mask', mask, 'uint32', rowCount);
    validateView('output.rank', output.rank, 'uint32', rowCount);
    validateView('output.crowdingDistance', output.crowdingDistance, 'float32', rowCount);
    validateView('output.dominanceCount', output.dominanceCount, 'uint32', rowCount);
    validateView('output.validity', output.validity, 'uint32', rowCount);
    validateView('output.bestRows', output.bestRows, 'uint32', weightVectorCount);
    validateView('output.bestFraction', output.bestFraction, 'float32', rowCount);
    const writableViews = {
      'output.rank': output.rank,
      'output.crowdingDistance': output.crowdingDistance,
      'output.dominanceCount': output.dominanceCount,
      'output.validity': output.validity,
      'output.bestRows': output.bestRows,
      'output.bestFraction': output.bestFraction,
      ...Object.fromEntries(STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]]))
    };
    for (const field of STATUS_FIELDS)
      validateView(`output.status.${field}`, status[field], 'uint32', 1);
    validateDisjointWritableViews(id, writableViews, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, writableViews, {objectives, mask, parameters});
    validateWritableBuffersDisjointFromReadOnly(
      identity,
      {'output.dominanceCount': output.dominanceCount},
      {'output.validity': output.validity}
    );
    if (maximumIterations > 0) {
      validateWritableBuffersDisjointFromReadOnly(
        identity,
        {'output.rank': output.rank},
        {'output.validity': output.validity}
      );
    }
    validateWritableBuffersDisjointFromReadOnly(
      identity,
      {'output.crowdingDistance': output.crowdingDistance},
      {'output.rank': output.rank}
    );
    this.estimatedCommandNodeCount = getParetoRankingCommandNodeCount(
      rowCount,
      objectiveCount,
      maximumIterations
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = Object.freeze({...props, output});
    this.rowCount = rowCount;
    this.maximumIterations = maximumIterations;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getParetoRankingCommandNodes(graph, {
      ...this.props,
      id: this.id,
      rowCount: this.rowCount,
      maximumIterations: Math.min(this.maximumIterations, this.rowCount)
    });
  }
}
