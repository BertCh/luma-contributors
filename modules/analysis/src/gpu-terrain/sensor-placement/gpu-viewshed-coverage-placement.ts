// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {getCoreDefaultBuffer} from '../../analysis-core/graph-support/buffer-identity';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import type {GPUCompactOutput} from '../../analysis-core/kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getViewshedCoveragePlacementNodes} from './coverage-placement-kernels';
import {
  COVERAGE_SCORE_WORKGROUP_SIZE,
  COVERAGE_WORD_BIT_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT,
  GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH
} from './coverage-placement-parameters';

const PLACEMENT_STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'invalidCount'
] as const;
const STATUS_FIELDS = ['count', 'requiredCount', 'overflow', ...PLACEMENT_STATUS_FIELDS] as const;

/** Named one-row outputs. All words are rewritten on graph replay. */
export type GPUViewshedCoveragePlacementStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

export type GPUViewshedCoveragePlacementOutput = Omit<GPUCompactOutput, 'status'> & {
  /** Newly chosen candidate indices in greedy order. Read `[0, status.count)`. */
  ids: GPUCompactOutput['ids'];
  /** Newly covered weight per chosen site, aligned with `ids`. */
  marginalGains: GraphDataView<'float32'>;
  /** Sum of weights of targets covered by any fixed or chosen site, one float32 row. */
  coveredWeight: GraphDataView<'float32'>;
  /** One count per target, including every fixed and newly chosen site that sees it. */
  coverageCounts: GraphDataView<'uint32'>;
  /** Completion and cardinality for the greedy result. Fixed sites are not counted in `count`. */
  status: GPUViewshedCoveragePlacementStatus;
};

export type GPUViewshedCoveragePlacementProps = {
  id?: string;
  candidateCount: number;
  targetCount: number;
  /**
   * One candidate-major unsigned word matrix, exactly `candidateCount * ceil(targetCount / 32)`
   * rows. Bit `targetIndex % 32` of the corresponding word means visible. Final-word padding
   * bits are ignored. Raster targets use the source affine's row-major cell order.
   */
  visibilityMasks: GraphDataView<'uint32'>;
  /** Optional float32 target weights, one per target, with zero allowed. Omit for unit weights. */
  targetWeights?: GraphDataView<'float32'>;
  /** Maximum total sites (k), including fixed sites. The selection can stop with fewer sites. */
  maximumSiteCount: number;
  /** Optional distinct, in-range indices of already chosen sites. They consume site slots. */
  fixedSites?: GraphDataView<'uint32'>;
  /** Optional positive uint32 costs in integer units, one per candidate. Fixed sites cost nothing. */
  costs?: GraphDataView<'uint32'>;
  /** Required with costs. One uint32 cost budget for new sites; use the placement packer. */
  parameters?: GraphDataView<'uint32'>;
  /** Maximum new greedy picks to perform. Defaults to `maximumSiteCount - fixedSites.length`. */
  maximumIterations?: number;
  /** Both selection columns must have `maximumSiteCount - fixedSites.length` rows. */
  output: GPUViewshedCoveragePlacementOutput;
};

/**
 * Greedy weighted coverage of a caller-supplied packed visibility relation. Coordinate-free:
 * target rows are positional identities, and no distance or raster resampling is performed here.
 * Each round maximizes positive marginal gain (or gain divided by cost among affordable sites)
 * and breaks ties by lowest candidate index. Fixed-width integer sums represent every supported
 * float32 weight exactly. Cost mode compares ratios by exact cross-multiplication. Only the
 * published marginal gains and covered weight are rounded to float32.
 *
 * Compile-time: counts, budgets expressed in site/iteration counts, and which input views exist.
 * Per-frame: every view's contents, including fixed indices, target weights, costs and cost budget.
 * Invalid fixed indices, repeat occurrences, weights outside zero or [2^-100, 2^100], and costs
 * outside [1, 2^24] count in `invalidCount`. Invalid data publishes zero coverage and no picks.
 *
 * `complete` and `converged` certify the requested greedy run reached its site cap or that
 * no positive feasible gain remained. They are zero on invalid input or if an explicit iteration
 * cap interrupted the run. On interruption the contributor publishes its partial result and
 * sets `iterationLimitReached`. `iterationCount` counts new picks. The selection has capacity for
 * all k minus fixed sites, so `requiredCount = count` and `overflow = 0`.
 * `approximation` is one for a usable result because greedy approximates the global optimum.
 */
export class GPUViewshedCoveragePlacement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly props: GPUViewshedCoveragePlacementProps;
  private readonly wordCount: number;
  private readonly tilesPerCandidate: number;
  private readonly maximumIterations: number;
  private readonly roundCount: number;

  constructor(props: GPUViewshedCoveragePlacementProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'candidateCount',
      'targetCount',
      'visibilityMasks',
      'targetWeights',
      'maximumSiteCount',
      'fixedSites',
      'costs',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'GPUViewshedCoveragePlacement';
    validateRequirement(
      id,
      Boolean(captured.output) && typeof captured.output === 'object',
      'output must be an object with caller-owned destinations'
    );
    const output = captureConstructionFields(captured.output, [
      'ids',
      'marginalGains',
      'coveredWeight',
      'coverageCounts',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.status) && typeof output.status === 'object',
      'output.status must be an object with named scalar destinations'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    const snapshot = Object.freeze({...captured, output: Object.freeze({...output, status})});
    const {candidateCount, targetCount, maximumSiteCount, fixedSites, costs, parameters} = snapshot;

    validateCapacity(
      id,
      'candidateCount',
      candidateCount,
      1,
      GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT
    );
    validateCapacity(id, 'targetCount', targetCount, 1, GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT);
    validateCapacity(
      id,
      'maximumSiteCount',
      maximumSiteCount,
      0,
      Math.min(candidateCount, GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT)
    );
    if (fixedSites) {
      validateMaximumCount(id, 'fixedSites.length', fixedSites.length, maximumSiteCount);
    }
    const selectionCapacity = maximumSiteCount - (fixedSites?.length ?? 0);
    const maximumIterations = snapshot.maximumIterations ?? selectionCapacity;
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, selectionCapacity);
    validateRequirement(
      id,
      Boolean(costs) === Boolean(parameters),
      'costs and parameters must be supplied together'
    );

    const wordCount = Math.ceil(targetCount / COVERAGE_WORD_BIT_COUNT);
    const maskWordCount = candidateCount * wordCount;
    validateMaximumCount(
      id,
      'visibilityMasks required length',
      maskWordCount,
      GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT
    );
    const validateView = (
      name: string,
      view: GraphDataView,
      format: 'uint32' | 'float32',
      expectedLength?: number
    ) => {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (expectedLength !== undefined) {
        validateViewLength(id, name, view, expectedLength);
      }
    };
    validateView('visibilityMasks', snapshot.visibilityMasks, 'uint32', maskWordCount);
    if (snapshot.targetWeights)
      validateView('targetWeights', snapshot.targetWeights, 'float32', targetCount);
    if (fixedSites) validateView('fixedSites', fixedSites, 'uint32');
    if (costs) validateView('costs', costs, 'uint32', candidateCount);
    if (parameters)
      validateView(
        'parameters',
        parameters,
        'uint32',
        GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH
      );
    validateCompactOutput(id, snapshot.output);
    validateViewLength(id, 'output.ids', output.ids, selectionCapacity);
    validateViewLength(id, 'output.status.requiredCount', status.requiredCount, 1);
    validateView('output.marginalGains', output.marginalGains, 'float32', selectionCapacity);
    validateView('output.coveredWeight', output.coveredWeight, 'float32', 1);
    validateView('output.coverageCounts', output.coverageCounts, 'uint32', targetCount);
    for (const field of PLACEMENT_STATUS_FIELDS) {
      validateView(`output.status.${field}`, status[field], 'uint32', 1);
    }

    const outputs = getOutputViews(snapshot.output);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (maximumIterations > 0) {
      validateDisjointWritableViews(id, {
        'output.ids': output.ids,
        'output.marginalGains': output.marginalGains
      });
      validateWritableBuffersDisjointFromReadOnly(
        id,
        {'output.coverageCounts': output.coverageCounts},
        {'output.ids': output.ids}
      );
    }
    validateDisjointWritableViews(id, {
      'output.status.count': status.count,
      'output.status.requiredCount': status.requiredCount,
      'output.status.overflow': status.overflow,
      'output.status.iterationCount': status.iterationCount
    });
    validateDisjointWritableViews(id, {
      'output.status.invalidCount': status.invalidCount,
      'output.status.complete': status.complete,
      'output.status.converged': status.converged,
      'output.status.approximation': status.approximation,
      'output.status.iterationLimitReached': status.iterationLimitReached
    });
    validateGraphOutputsDisjointFromInputs(id, outputs, getInputViews(snapshot));
    validateWritableImportHandles(id, getOutputViews(snapshot.output, maximumIterations > 0));

    // An extra score-only round proves whether a smaller iteration cap left any feasible gain.
    this.roundCount = maximumIterations + Number(maximumIterations < selectionCapacity);
    const hasInputValidation = Boolean(snapshot.targetWeights || costs || fixedSites?.length);
    // Initialize, clear, seed, count cover, sum weight (two nodes), publish (two nodes).
    // Each pick uses five nodes. A final score-only probe omits the coverage update.
    this.estimatedCommandNodeCount =
      8 +
      Number(hasInputValidation) +
      5 * maximumIterations +
      4 * (this.roundCount - maximumIterations);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.id = id;
    this.props = snapshot;
    this.wordCount = wordCount;
    this.tilesPerCandidate = Math.ceil(wordCount / COVERAGE_SCORE_WORKGROUP_SIZE);
    this.maximumIterations = maximumIterations;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, wordCount, tilesPerCandidate, maximumIterations, roundCount} = this;
    const inputs = getInputViews(props);
    validateGraphViewsBelongToGraph(id, graph, [
      ...Object.values(inputs),
      ...Object.values(getOutputViews(props.output))
    ]);
    validateGraphChunkBindingRanges(graph, id, {
      ...inputs,
      fixedSites: inputs.fixedSites?.length ? inputs.fixedSites : undefined,
      ...getOutputViews(props.output, maximumIterations > 0)
    });
    return getViewshedCoveragePlacementNodes(graph, {
      id,
      props,
      wordCount,
      tilesPerCandidate,
      maximumIterations,
      roundCount
    });
  }
}

function getInputViews(props: GPUViewshedCoveragePlacementProps) {
  const {visibilityMasks, targetWeights, fixedSites, costs, parameters} = props;
  return {visibilityMasks, targetWeights, fixedSites, costs, parameters};
}

function getOutputViews(output: GPUViewshedCoveragePlacementOutput, includeSelection = true) {
  const {ids, marginalGains, coveredWeight, coverageCounts, status} = output;
  return {
    ...(includeSelection ? {'output.ids': ids, 'output.marginalGains': marginalGains} : {}),
    'output.coveredWeight': coveredWeight,
    'output.coverageCounts': coverageCounts,
    ...Object.fromEntries(STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]]))
  };
}

function validateWritableImportHandles(
  id: string,
  outputs: Readonly<Record<string, GraphDataView | undefined>>
): void {
  // Encode requires all active views of a writable physical buffer to use one import handle.
  const importedOutputs = new Map<object, {name: string; handle: GraphDataView['buffer']}>();
  for (const [name, view] of Object.entries(outputs)) {
    const handle = view?.buffer;
    if (!handle?.defaultBuffer) continue;
    const buffer = getCoreDefaultBuffer(handle.defaultBuffer);
    const physicalHandle = buffer.handle;
    const physicalBuffer =
      (typeof physicalHandle === 'object' && physicalHandle !== null) ||
      typeof physicalHandle === 'function'
        ? physicalHandle
        : buffer;
    const previous = importedOutputs.get(physicalBuffer);
    if (previous) {
      validateRequirement(
        id,
        previous.handle === handle,
        `${name} and ${previous.name} must use one graph handle for their shared default buffer`
      );
    } else {
      importedOutputs.set(physicalBuffer, {name, handle});
    }
  }
}
