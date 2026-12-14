// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  validateWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getGPUGridIndexMaximumCellCount,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getFacilityCompactionLevelCounts} from '../location-allocation/facility-selected-compaction';
import {GPU_LOCATION_ALLOCATION_MAXIMUM_SWAP_ITERATIONS} from '../location-allocation/gpu-location-allocation';
import {createSparseFacilityCoverageNodes} from './sparse-facility-coverage';
import {getFacilityDemandTileCount} from './sparse-facility-demand-reduction';
import {createSparseFacilitySearchNodes} from './sparse-facility-search';
import {
  FACILITY_SCORE_WORD_COUNT,
  FACILITY_SWAP_RECORD_WORD_COUNT,
  getFacilityWinnerBlockCounts
} from './sparse-facility-score';
import {getFacilitySwapEdgeTileCount} from './sparse-facility-swaps';
import {
  GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH,
  SPARSE_FACILITY_MAXIMUM_ENTRIES,
  SPARSE_FACILITY_MAXIMUM_GRID_CELLS,
  SPARSE_FACILITY_MAXIMUM_OPEN_COUNT,
  SPARSE_FACILITY_MAXIMUM_PAIRS,
  SPARSE_FACILITY_MAXIMUM_ROWS,
  SPARSE_FACILITY_MAXIMUM_STARTS,
  SPARSE_FACILITY_WORKGROUP_SIZE
} from './sparse-facility-location-parameters';

const COVERAGE_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
const SEARCH_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

/** Upper allowance for grid indexing, the saturated scan and both coverage radix sorts. */
const COVERAGE_NODE_ALLOWANCE = 256;
/** Upper allowance per start for selection setup, exact score reduction and summary publication. */
const START_NODE_ALLOWANCE = 24;
/** Upper allowance for final assignment, status publication, and initialization. */
const RESULT_NODE_ALLOWANCE = 32;

export type GPUSparseFacilityLocationObjective = 'maximum-coverage' | 'p-median';

export type GPUSparseFacilityLocationOutput = {
  /** Candidate-major CSR. IDs within a row ascend. Only the first status.count edges are live. */
  coverage: {
    offsets: GraphDataView<'uint32'>;
    demandRows: GraphDataView<'uint32'>;
    distances: GraphDataView<'float32'>;
    /** The caller's demand weights gathered onto live edges. */
    weights: GraphDataView<'float32'>;
    status: Required<Pick<GPUBoundedResultStatusPort, (typeof COVERAGE_STATUS_FIELDS)[number]>>;
  };
  /** One 0/1 open flag per candidate. Exactly k are open on a complete solution. */
  selectedFacilities: GraphDataView<'uint32'>;
  /** Nearest open candidate per demand. 0xffffffff when unserved. Ties use the lower row. */
  assignments: GraphDataView<'uint32'>;
  /** Euclidean cost per demand, +Infinity when unserved. */
  assignedCosts: GraphDataView<'float32'>;
  /** Covered weight for maximum coverage, weighted distance on served demand for p-median. */
  objective: GraphDataView<'float32'>;
  /** Total weight of demand assigned to an open facility, for either objective. */
  coveredWeight: GraphDataView<'float32'>;
  status: Required<Pick<GPUBoundedResultStatusPort, (typeof SEARCH_STATUS_FIELDS)[number]>>;
};

export type GPUSparseFacilityLocationProps = {
  id?: string;
  /** Packed planar positions, one row per candidate site. */
  candidatePositions: GraphDataView<'float32x2'>;
  /** Packed planar positions, one row per demand site. */
  demandPositions: GraphDataView<'float32x2'>;
  /** Finite nonnegative weights at most 2^39, one per demand row. */
  demandWeights: GraphDataView<'float32'>;
  /** Native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** A packed float32 view filled with getGPUSparseFacilityLocationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Maximum grid columns and rows. The radius search resolves the actual lattice each frame. */
  gridSize: readonly [number, number];
  objective: GPUSparseFacilityLocationObjective;
  /** Number k of facilities to open, from 1 through the smaller of 64 and the candidate count. */
  maximumFacilityCount: number;
  /** Maximum applied swaps per start (0–1,000, default 32). */
  maximumIterations?: number;
  /** Count of starts including ordinary greedy (1–8, default 1). */
  startCount?: number;
  /** A one-row uint32 rotation seed, required for more than one start. */
  seed?: GraphDataView<'uint32'>;
  output: GPUSparseFacilityLocationOutput;
};

function getViewEntries(props: GPUSparseFacilityLocationProps) {
  const {output} = props;
  return {
    inputs: {
      candidatePositions: props.candidatePositions,
      demandPositions: props.demandPositions,
      demandWeights: props.demandWeights,
      parameters: props.parameters,
      seed: props.seed
    },
    outputs: {
      'output.coverage.offsets': output.coverage.offsets,
      'output.coverage.demandRows': output.coverage.demandRows,
      'output.coverage.distances': output.coverage.distances,
      'output.coverage.weights': output.coverage.weights,
      'output.coverage.status.count': output.coverage.status.count,
      'output.coverage.status.requiredCount': output.coverage.status.requiredCount,
      'output.coverage.status.overflow': output.coverage.status.overflow,
      'output.selectedFacilities': output.selectedFacilities,
      'output.assignments': output.assignments,
      'output.assignedCosts': output.assignedCosts,
      'output.objective': output.objective,
      'output.coveredWeight': output.coveredWeight,
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount,
      'output.status.approximation': output.status.approximation,
      'output.status.iterationCount': output.status.iterationCount,
      'output.status.converged': output.status.converged,
      'output.status.iterationLimitReached': output.status.iterationLimitReached
    }
  };
}

/**
 * Fixed-cardinality facility selection on a radius-search CSR. P-median maximizes served weight
 * first and minimizes weighted distance on that served subset second. Maximum coverage maximizes
 * covered weight. Each later start forces a seed-rotated first candidate, then runs greedy and
 * the same best-improving swap search as the ordinary start. Tied starts keep the earliest result.
 *
 * Per-frame: positions, weights, seed and parameter view contents. Compile-time: their layouts,
 * output layouts, objective, spatial context, grid shape, facility budget and search budgets.
 * The parameter bounds must have finite, normal float32 spans on both axes even if subnormal
 * endpoints flush to zero.
 *
 * `complete` certifies full coverage input and a usable fixed-k solution. Capacity overflow or
 * invalid input suppresses the solution. `approximation` is one on a usable heuristic solution.
 * `iterationCount` sums applied swaps across starts. `converged` requires every start to have
 * proved swap-local convergence using exact products of the float32 distances and weights.
 * `iterationLimitReached`
 * is one when any usable start exhausts the budget. A zero budget still publishes greedy.
 */
export class GPUSparseFacilityLocation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSparseFacilityLocationProps>;
  readonly maximumIterations: number;
  readonly startCount: number;
  readonly estimatedCommandNodeCount: number;

  constructor(input: GPUSparseFacilityLocationProps) {
    const captured = captureConstructionFields(input, [
      'id',
      'candidatePositions',
      'demandPositions',
      'demandWeights',
      'spatialContext',
      'parameters',
      'gridSize',
      'objective',
      'maximumFacilityCount',
      'maximumIterations',
      'startCount',
      'seed',
      'output'
    ]);
    const id = captured.id ?? 'sparse-facility-location';
    const validateOutputMap = (path: string, value: unknown) =>
      validateRequirement(
        id,
        value !== null && typeof value === 'object' && !Array.isArray(value),
        `${path} must be an object`
      );
    validateOutputMap('output', captured.output);
    validateRequirement(
      id,
      Array.isArray(captured.gridSize) && captured.gridSize.length === 2,
      'gridSize must be a two-element [columns, rows] tuple'
    );
    const output = captureConstructionFields(captured.output, [
      'coverage',
      'selectedFacilities',
      'assignments',
      'assignedCosts',
      'objective',
      'coveredWeight',
      'status'
    ]);
    validateOutputMap('output.coverage', output.coverage);
    const coverage = captureConstructionFields(output.coverage, [
      'offsets',
      'demandRows',
      'distances',
      'weights',
      'status'
    ]);
    validateOutputMap('output.status', output.status);
    validateOutputMap('output.coverage.status', coverage.status);
    validateWritableStatusFields(id, output.status, SEARCH_STATUS_FIELDS);
    validateWritableStatusFields(
      id,
      coverage.status,
      COVERAGE_STATUS_FIELDS,
      'output.coverage.status'
    );
    const props = Object.freeze({
      ...captured,
      gridSize: Object.freeze([captured.gridSize[0], captured.gridSize[1]] as const),
      spatialContext: resolveGPUSpatialContext(id, captured.spatialContext, {
        coordinateSpaces: ['planar'],
        metrics: ['native'],
        measure: 'distance'
      }),
      output: Object.freeze({
        ...output,
        coverage: Object.freeze({
          ...coverage,
          status: captureConstructionFields(coverage.status, COVERAGE_STATUS_FIELDS)
        }),
        status: captureConstructionFields(output.status, SEARCH_STATUS_FIELDS)
      })
    });
    this.id = id;
    this.props = props;
    this.maximumIterations = props.maximumIterations ?? 32;
    this.startCount = props.startCount ?? 1;

    const {inputs, outputs} = getViewEntries(props);
    for (const [name, view] of Object.entries(inputs)) {
      if (name === 'seed' && view === undefined) continue;
      const format = name.endsWith('Positions')
        ? 'float32x2'
        : name === 'seed'
          ? 'uint32'
          : 'float32';
      validateSinglePackedView(view!, [format], `${id} ${name}`, id);
    }
    const facilityCount = props.candidatePositions.length;
    const demandCount = props.demandPositions.length;
    validateCapacity(id, 'candidatePositions rows', facilityCount, 1, SPARSE_FACILITY_MAXIMUM_ROWS);
    validateCapacity(id, 'demandPositions rows', demandCount, 1, SPARSE_FACILITY_MAXIMUM_ROWS);
    validateViewLength(id, 'demandWeights', props.demandWeights, demandCount);
    validateViewLength(
      id,
      'parameters',
      props.parameters,
      GPU_SPARSE_FACILITY_LOCATION_PARAMETER_LENGTH
    );
    validateCapacity(
      id,
      'gridSize columns',
      props.gridSize[0],
      1,
      SPARSE_FACILITY_MAXIMUM_GRID_CELLS
    );
    validateCapacity(id, 'gridSize rows', props.gridSize[1], 1, SPARSE_FACILITY_MAXIMUM_GRID_CELLS);
    validateMaximumCount(
      id,
      'gridSize cells',
      props.gridSize[0] * props.gridSize[1],
      SPARSE_FACILITY_MAXIMUM_GRID_CELLS
    );
    validateCapacity(
      id,
      'maximumFacilityCount',
      props.maximumFacilityCount,
      1,
      Math.min(facilityCount, SPARSE_FACILITY_MAXIMUM_OPEN_COUNT)
    );
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_LOCATION_ALLOCATION_MAXIMUM_SWAP_ITERATIONS
    );
    validateCapacity(id, 'startCount', this.startCount, 1, SPARSE_FACILITY_MAXIMUM_STARTS);
    validateRequirement(
      id,
      this.startCount === 1 || props.seed !== undefined,
      'seed must be a one-row uint32 view when startCount exceeds 1'
    );
    if (props.seed !== undefined) validateViewLength(id, 'seed', props.seed, 1);
    validateRequirement(
      id,
      props.objective === 'maximum-coverage' || props.objective === 'p-median',
      'objective must be maximum-coverage or p-median'
    );
    const hasSwapRounds = this.maximumIterations > 0 && props.maximumFacilityCount < facilityCount;
    if (hasSwapRounds) {
      validateMaximumCount(
        id,
        'maximumFacilityCount * candidatePositions rows',
        props.maximumFacilityCount * facilityCount,
        SPARSE_FACILITY_MAXIMUM_PAIRS
      );
    }
    for (const [name, view] of Object.entries(outputs)) {
      const floatFormat =
        name.endsWith('.distances') ||
        name.endsWith('.weights') ||
        name === 'output.objective' ||
        name === 'output.coveredWeight' ||
        name === 'output.assignedCosts';
      validateSinglePackedView(view, [floatFormat ? 'float32' : 'uint32'], `${id} ${name}`, id);
      if (name.includes('.status.')) validateViewLength(id, name, view, 1);
    }
    const edgeCapacity = coverage.demandRows.length;
    validateCapacity(
      id,
      'output.coverage.demandRows capacity',
      edgeCapacity,
      1,
      SPARSE_FACILITY_MAXIMUM_ENTRIES
    );
    validateViewLength(id, 'output.coverage.offsets', coverage.offsets, facilityCount + 1);
    validateViewLength(id, 'output.coverage.weights', coverage.weights, edgeCapacity);
    validateViewLength(id, 'output.coverage.distances', coverage.distances, edgeCapacity);
    validateViewLength(id, 'output.selectedFacilities', output.selectedFacilities, facilityCount);
    validateViewLength(id, 'output.assignments', output.assignments, demandCount);
    validateViewLength(id, 'output.assignedCosts', output.assignedCosts, demandCount);
    validateViewLength(id, 'output.objective', output.objective, 1);
    validateViewLength(id, 'output.coveredWeight', output.coveredWeight, 1);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const outputBuffers = new Map<ReturnType<typeof getGraphViewBufferIdentity>, string>();
    for (const [name, view] of Object.entries(outputs)) {
      const identity = getGraphViewBufferIdentity(view);
      const previous = outputBuffers.get(identity);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a distinct output buffer from ${previous}`
      );
      outputBuffers.set(identity, name);
    }
    const reductionCount = getFacilityWinnerBlockCounts(facilityCount).length;
    const tiledDemand = getFacilityDemandTileCount(demandCount) > 1;
    const tiledEdges = getFacilitySwapEdgeTileCount(demandCount, edgeCapacity) > 0;
    const swapRoundCount = hasSwapRounds
      ? 5 +
        2 * Number(tiledDemand) +
        Number(tiledEdges) +
        getFacilityWinnerBlockCounts(props.maximumFacilityCount * facilityCount).length +
        2 * getFacilityCompactionLevelCounts(facilityCount).length
      : 0;
    this.estimatedCommandNodeCount =
      COVERAGE_NODE_ALLOWANCE +
      RESULT_NODE_ALLOWANCE +
      this.startCount *
        (START_NODE_ALLOWANCE +
          props.maximumFacilityCount * (4 + reductionCount) +
          this.maximumIterations * swapRoundCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, startCount, maximumIterations} = this;
    const {inputs, outputs} = getViewEntries(props);
    const views = {...inputs, ...outputs};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    const facilityCount = props.candidatePositions.length;
    const demandCount = props.demandPositions.length;
    validateMaximumCount(
      id,
      'gridSize cells',
      props.gridSize[0] * props.gridSize[1],
      getGPUGridIndexMaximumCellCount(graph.device)
    );
    const hasSwapRounds = maximumIterations > 0 && props.maximumFacilityCount < facilityCount;
    const {limits} = graph.device;
    validateMaximumCount(id, 'workgroup size', 256, limits.maxComputeWorkgroupSizeX);
    validateMaximumCount(
      id,
      'workgroup invocations',
      256,
      limits.maxComputeInvocationsPerWorkgroup
    );
    validateMaximumCount(
      id,
      'storage bindings per shader stage',
      8,
      limits.maxStorageBuffersPerShaderStage
    );
    // All contributors below use these packed, row-sized buffers or smaller scalar/scan buffers.
    // Check before registering names so a refused declaration can be retried on the same graph.
    validateMaximumCount(
      id,
      'score workgroup storage bytes',
      FACILITY_SWAP_RECORD_WORD_COUNT * 4 * SPARSE_FACILITY_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupStorageSize
    );
    const gridCellCount = props.gridSize[0] * props.gridSize[1];
    const edgeCapacity = props.output.coverage.demandRows.length;
    const [swapBlocks] = getFacilityWinnerBlockCounts(props.maximumFacilityCount * facilityCount);
    const demandTiles = getFacilityDemandTileCount(demandCount);
    const edgeTileWorkgroups =
      2 * props.maximumFacilityCount * getFacilitySwapEdgeTileCount(demandCount, edgeCapacity);
    const maximumWorkgroupCount = Math.max(
      facilityCount,
      demandTiles,
      hasSwapRounds
        ? Math.max(swapBlocks, edgeTileWorkgroups, props.maximumFacilityCount * demandTiles)
        : 0,
      Math.ceil(Math.max(edgeCapacity, gridCellCount + 1, demandCount + facilityCount) / 32)
    );
    validateMaximumCount(
      id,
      'dispatch workgroups',
      maximumWorkgroupCount,
      limits.maxComputeWorkgroupsPerDimension ** 3
    );
    for (const [name, byteLength] of [
      ['grid cell offsets', 4 * (gridCellCount + 1)],
      ['normalized demand positions', 8 * demandCount],
      ['position and weight diagnostics', 4 * (demandCount + facilityCount)],
      ['coverage sort columns', 4 * edgeCapacity],
      ['demand transpose offsets', 4 * (demandCount + 1)],
      ['demand state', (hasSwapRounds ? 12 : 4) * demandCount],
      ['candidate scores', FACILITY_SWAP_RECORD_WORD_COUNT * 4 * facilityCount],
      [
        'demand score partials',
        demandTiles > 1
          ? FACILITY_SCORE_WORD_COUNT *
            4 *
            demandTiles *
            (hasSwapRounds ? props.maximumFacilityCount : 1)
          : 0
      ],
      [
        'swap removal and edge score partials',
        hasSwapRounds
          ? FACILITY_SCORE_WORD_COUNT * 4 * (props.maximumFacilityCount + edgeTileWorkgroups)
          : 0
      ],
      ['swap block scores', hasSwapRounds ? FACILITY_SWAP_RECORD_WORD_COUNT * 4 * swapBlocks : 0]
    ] as const) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce the corresponding row or facility capacity'
      );
      validateMaximumCount(id, `${name} bytes`, byteLength, limits.maxBufferSize);
    }
    const coverage = createSparseFacilityCoverageNodes(graph, id, props);
    const nodes = [
      ...coverage.nodes,
      ...createSparseFacilitySearchNodes(graph, {
        id,
        props,
        startCount,
        maximumIterations,
        coverage
      })
    ];
    validateMaximumCount(
      id,
      'actual command node count',
      nodes.length,
      this.estimatedCommandNodeCount
    );
    return nodes;
  }
}
