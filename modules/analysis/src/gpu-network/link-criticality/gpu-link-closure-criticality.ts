// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  GPUScenarioEnsemble,
  type GPUScenarioEnsembleFold,
  type GPUScenarioEnsembleProps,
  type GPUScenarioEnsembleSummary
} from '../../analysis-core/scenario-ensemble/index';
import {AnalysisValidationError} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkCostMatrixIterations} from '../network-accessibility/network-cost-matrix-construction';
import {getLinkClosureModelNodes} from './link-criticality-kernels';
import {
  DEFAULT_LINK_CLOSURE_ITERATIONS,
  LINK_CLOSURE_MODEL_FIXED_NODE_ALLOWANCE,
  LINK_CRITICALITY_ID,
  MAXIMUM_LINK_CLOSURE_CANDIDATES,
  MAXIMUM_LINK_CLOSURE_ROWS
} from './link-criticality-parameters';

export type GPULinkClosureCriticalityStatus = {
  /** 1 certifies this comparison and includes it in the ensemble's finite-cost-delta fold. */
  readonly complete: Buffer;
  /** 1 when baseline.complete differs from 1. */
  readonly inputIncomplete: Buffer;
  /** 1 when scenario routing reached its float32 fixpoint. */
  readonly converged: Buffer;
  /** 1 when the closure search exhausts maximumIterations before convergence. */
  readonly iterationLimitReached: Buffer;
  /** Number of invalid OD rows, out-of-range candidate slots and oversized passable edge weights. */
  readonly invalidCount: Buffer;
};

export type GPULinkClosureCriticalityOutput = {
  /**
   * Packed origin-major float32 route labels, one per OD pair. When converged is zero,
   * finite labels are provisional and +Infinity means the search has yet to reach the pair.
   */
  readonly costs: Buffer;
  /** Float32 sum of scenario minus baseline reachable demand. */
  readonly reachableDemandDelta: Buffer;
  /** Float32 sum of scenario minus baseline costs for pairs finite in both matrices. */
  readonly finiteCostDelta: Buffer;
  /** Uint32 number of baseline-reachable pairs made unreachable, including zero-demand pairs. */
  readonly newlyDisconnectedPairs: Buffer;
  readonly status: GPULinkClosureCriticalityStatus;
};

export type GPULinkClosureCandidate = {
  /** One uint32 CSR edge slot in [0, edgeCount). Its identity may change between submissions. */
  readonly edgeRow: Buffer;
  readonly output: GPULinkClosureCriticalityOutput;
};

export type GPULinkClosureCriticalityProps = {
  readonly id?: string;
  readonly device: Device;
  /** One uint32 word, required by GPUScenarioEnsemble. The closure model is deterministic. */
  readonly seed: Buffer;
  readonly topology: {
    readonly nodeCount: number;
    readonly edgeCount: number;
    /** Uint32 CSR offsets with nodeCount + 1 words, starting at 0 and ending at edgeCount. */
    readonly offsets: Buffer;
    /** Uint32 destination node per directed CSR slot. */
    readonly neighbors: Buffer;
    /** Float32 cost per directed slot. Passable costs lie in [0, 2^80]. */
    readonly weights: Buffer;
  };
  readonly originCount: number;
  readonly targetCount: number;
  /** Uint32 vertex per origin row, one zero-cost start per row. */
  readonly origins: Buffer;
  /** Uint32 vertex per destination column. */
  readonly destinations: Buffer;
  /** Packed float32 nonnegative demand <= 2^100 per OD pair, in origin-major order. */
  readonly demand: Buffer;
  readonly baseline: {
    /**
     * Origin-major costs for the same inputs, zero additional closures and no cutoff.
     * Round each edge relaxation to float32 with the same device arithmetic as the scenario.
     * Use GPUNetworkCostMatrix on the same device, with impassable weights encoded as -1.
     */
    readonly costs: Buffer;
    /** Uint32 1 certifies the supplied baseline. The caller owns its freshness. */
    readonly complete: Buffer;
  };
  /** Independent single directed-slot closures in caller order, one batch per entry. */
  readonly candidates: readonly GPULinkClosureCandidate[];
  readonly maximumIterations?: number;
  readonly localIterations?: number;
  /** GPUEnsembleFold configuration and scratch for one cell, the finiteCostDelta. */
  readonly fold: GPUScenarioEnsembleFold;
  readonly summary: GPUScenarioEnsembleSummary;
};

const STATUS_FIELDS = [
  'complete',
  'inputIncomplete',
  'converged',
  'iterationLimitReached',
  'invalidCount'
] as const;
const FLOAT_SCALAR = {format: 'float32', length: 1} as const;
const UINT_SCALAR = {format: 'uint32', length: 1} as const;

/**
 * Evaluates independent directed CSR edge-slot closures over one reusable GPU routing graph.
 * Each batch masks one slot in a fresh weight scratch copy and compares the new OD matrix to
 * the same read-only, explicitly supplied baseline. Parallel slots keep their own identities.
 *
 * Compile-time: device, counts, maximumIterations (default 64), localIterations (default 16),
 * fold layout and buffer identities. Per-frame: all buffer contents, including candidate slots.
 * Buffers hold packed prefixes at byte zero. Outputs other than costs hold one word. Outputs
 * and writable fold storage are disjoint from inputs and each other. finiteCostDelta and status.complete
 * also need COPY_SRC usage for folding. See GPUScenarioEnsemble for submission and lifetime.
 *
 * Reachable means finite route cost with no travel cutoff. Negative, NaN and infinite weights
 * map to the network's impassable sentinel. Oversized positive finite weights also map to the
 * sentinel and invalidate the comparison. The caller supplies well-formed CSR and live vertex
 * IDs and refreshes the baseline whenever the shared routing inputs change. An uncertified
 * comparison writes NaN deltas and a zero disconnected count. The scenario costs remain
 * available for inspecting routing progress. Use status.complete to interpret the aggregates.
 */
export class GPULinkClosureCriticality
  extends GPUScenarioEnsemble
  implements GPUCommandNodeProducer
{
  constructor(props: GPULinkClosureCriticalityProps) {
    const ensembleProps = getLinkClosureEnsembleProps(props);
    try {
      super(ensembleProps);
    } catch (error) {
      if (!(error instanceof AnalysisValidationError)) throw error;
      const problem = error.message.slice(error.id.length + 1);
      const publicProblem = getPublicLinkClosurePaths(problem);
      if (problem === publicProblem) throw error;
      throw new AnalysisValidationError(error.id, publicProblem, {
        code: error.code,
        path: getPublicLinkClosurePaths(error.path),
        received: error.received,
        expected:
          typeof error.expected === 'string'
            ? getPublicLinkClosurePaths(error.expected)
            : error.expected
      });
    }
  }
}

function getLinkClosureEnsembleProps(
  props: GPULinkClosureCriticalityProps
): GPUScenarioEnsembleProps {
  const captured = captureConstructionFields(props, [
    'id',
    'device',
    'seed',
    'topology',
    'originCount',
    'targetCount',
    'origins',
    'destinations',
    'demand',
    'baseline',
    'candidates',
    'maximumIterations',
    'localIterations',
    'fold',
    'summary'
  ]);
  const {
    id = LINK_CRITICALITY_ID,
    device,
    seed,
    originCount,
    targetCount,
    origins,
    destinations,
    demand,
    maximumIterations = DEFAULT_LINK_CLOSURE_ITERATIONS,
    localIterations,
    fold,
    summary
  } = captured;
  const candidateInput = captured.candidates;
  validateRequirement(id, Array.isArray(candidateInput), 'candidates must be an array');
  const candidateCount = candidateInput.length;
  validateCapacity(id, 'candidates.length', candidateCount, 1, MAXIMUM_LINK_CLOSURE_CANDIDATES);
  const candidateEntries = Array.from(
    {length: candidateCount},
    (_, index): GPULinkClosureCandidate => candidateInput[index]
  );
  validateRequirement(
    id,
    Boolean(captured.topology && typeof captured.topology === 'object'),
    'topology must supply a sized CSR'
  );
  validateRequirement(
    id,
    Boolean(captured.baseline && typeof captured.baseline === 'object'),
    'baseline must supply costs and a completeness word'
  );
  const topology = captureConstructionFields(captured.topology, [
    'nodeCount',
    'edgeCount',
    'offsets',
    'neighbors',
    'weights'
  ]);
  const baseline = captureConstructionFields(captured.baseline, ['costs', 'complete']);
  const {nodeCount, edgeCount} = topology;
  validateCapacity(id, 'topology.nodeCount', nodeCount, 1, MAXIMUM_LINK_CLOSURE_ROWS);
  validateCapacity(id, 'topology.edgeCount', edgeCount, 1, MAXIMUM_LINK_CLOSURE_ROWS);
  validateCapacity(id, 'originCount', originCount, 1, MAXIMUM_LINK_CLOSURE_ROWS);
  validateCapacity(id, 'targetCount', targetCount, 1, MAXIMUM_LINK_CLOSURE_ROWS);
  validateMaximumCount(
    id,
    'originCount * topology.nodeCount',
    originCount * nodeCount,
    MAXIMUM_LINK_CLOSURE_ROWS
  );
  const pairCount = originCount * targetCount;
  validateMaximumCount(id, 'originCount * targetCount', pairCount, MAXIMUM_LINK_CLOSURE_ROWS);
  validateNetworkCostMatrixIterations(id, {maximumIterations, localIterations});

  const candidates = candidateEntries.map((candidate, candidateIndex) => {
    const path = `candidates[${candidateIndex}]`;
    validateRequirement(
      id,
      candidate !== null && typeof candidate === 'object',
      `${path} must supply edgeRow and output`
    );
    const {edgeRow, output} = captureConstructionFields(candidate, ['edgeRow', 'output']);
    validateRequirement(
      id,
      output !== null && typeof output === 'object',
      `${path}.output must supply result buffers`
    );
    const ports = captureConstructionFields(output, [
      'costs',
      'reachableDemandDelta',
      'finiteCostDelta',
      'newlyDisconnectedPairs',
      'status'
    ]);
    validateRequirement(
      id,
      ports.status !== null && typeof ports.status === 'object',
      `${path}.output.status must supply complete, inputIncomplete, converged, iterationLimitReached and invalidCount`
    );
    return {
      edgeRow,
      ...ports,
      status: captureWritableStatusFields(id, ports.status, STATUS_FIELDS, `${path}.output.status`)
    };
  });
  const plan = {id, nodeCount, edgeCount, originCount, maximumIterations, localIterations};
  return {
    id,
    device,
    seed,
    cellCount: 1,
    scenarioCount: candidates.length,
    parameterCount: 1,
    maximumModelCommandNodes: maximumIterations + LINK_CLOSURE_MODEL_FIXED_NODE_ALLOWANCE,
    shared: {
      offsets: {...UINT_SCALAR, length: nodeCount + 1, buffer: topology.offsets},
      neighbors: {...UINT_SCALAR, length: edgeCount, buffer: topology.neighbors},
      weights: {...FLOAT_SCALAR, length: edgeCount, buffer: topology.weights},
      origins: {...UINT_SCALAR, length: originCount, buffer: origins},
      destinations: {...UINT_SCALAR, length: targetCount, buffer: destinations},
      demand: {...FLOAT_SCALAR, length: pairCount, buffer: demand},
      baselineCosts: {...FLOAT_SCALAR, length: pairCount, buffer: baseline.costs},
      baselineComplete: {...UINT_SCALAR, buffer: baseline.complete}
    },
    stateLayout: {
      costs: {...FLOAT_SCALAR, length: pairCount},
      reachableDemandDelta: FLOAT_SCALAR,
      newlyDisconnectedPairs: UINT_SCALAR,
      inputIncomplete: UINT_SCALAR,
      converged: UINT_SCALAR,
      iterationLimitReached: UINT_SCALAR,
      invalidCount: UINT_SCALAR
    },
    batches: candidates.map(candidate => ({
      parameters: candidate.edgeRow,
      state: {
        costs: candidate.costs,
        reachableDemandDelta: candidate.reachableDemandDelta,
        newlyDisconnectedPairs: candidate.newlyDisconnectedPairs,
        inputIncomplete: candidate.status.inputIncomplete,
        converged: candidate.status.converged,
        iterationLimitReached: candidate.status.iterationLimitReached,
        invalidCount: candidate.status.invalidCount
      }
    })),
    addModelNodes: context => getLinkClosureModelNodes(context, plan),
    fold,
    output: {
      values: candidates.map(candidate => candidate.finiteCostDelta),
      validity: candidates.map(candidate => candidate.status.complete),
      summary
    }
  };
}

const SHARED_PUBLIC_PATHS: Readonly<Record<string, string>> = {
  offsets: 'topology.offsets',
  neighbors: 'topology.neighbors',
  weights: 'topology.weights',
  origins: 'origins',
  destinations: 'destinations',
  demand: 'demand',
  baselineCosts: 'baseline.costs',
  baselineComplete: 'baseline.complete'
};

/** Preserve the ensemble's validation details while exposing the caller's prop paths. */
function getPublicLinkClosurePaths(message: string): string {
  return message
    .replace(
      /\bshared\.(\w+)\.buffer\b/g,
      (path, field: string) => SHARED_PUBLIC_PATHS[field] ?? path
    )
    .replace(/\bbatches\[(\d+)\]\.parameters\b/g, 'candidates[$1].edgeRow')
    .replace(
      /\bbatches\[(\d+)\]\.state\.(\w+)\b/g,
      (_path, index: string, field: string) =>
        `candidates[${index}].output.${STATUS_FIELDS.some(status => status === field) ? 'status.' : ''}${field}`
    )
    .replace(/\boutput\.values\[(\d+)\]/g, 'candidates[$1].output.finiteCostDelta')
    .replace(/\boutput\.validity\[(\d+)\]/g, 'candidates[$1].output.status.complete')
    .replace(/\boutput\.summary\b/g, 'summary');
}
