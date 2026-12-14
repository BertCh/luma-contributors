// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRegionalizationWeightsCompleteness} from './adjacency-loss-suppression';
import {GPU_WARD_MUTUAL_SELECTION_RADIX_BIN_COUNT} from './ward-mutual-selection';
import {HASH_UINT32_WGSL} from '../../analysis-core/kernels/hash-uint32';
import {clamp} from '@math.gl/core/matrix';
import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getStorageBindingElementLimit,
  validateCapacity,
  validateRequirement,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {type GPUSpatialWeights, validateGPUSpatialWeights} from '../spatial-weights/index';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {
  createStandardizeColumnsNode,
  getRegionalizationSeedParameterValues,
  REGIONALIZATION_SEED_PARAMETER_LENGTH,
  validateRegionalizationParameters,
  getGPURegionalizationMaximumSlotCount,
  validateRegionalizationSlotCount
} from './regionalization-inputs';

import {WardActiveGraph, type WardActiveAdjacency} from './ward-active-graph';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {getWardMutualSelectionNodes} from './ward-mutual-selection';
import {
  estimateWardCommandNodeCount,
  WARD_MUTUAL_COOPERATIVE_MAXIMUM_ROW_COUNT
} from './regionalization-command-budget';

export const GPU_WARD_MAXIMUM_COLUMNS = 8;
/**
 * Largest region table of {@link GPUWardRegions} on `device`, in float32 words:
 * `rows * (columnCount + 1)` for standardized data, or `rows * (2 * columnCount + 2)` for raw
 * data (size, representative-relative sums, representative values and a runtime-zero word), so
 * 33554432 on a default device (128 MiB bindings).
 *
 * @param device Device whose `maxStorageBufferBindingSize` applies.
 */
export function getGPUWardMaximumRegionTableWordCount(device: Device): number {
  return getStorageBindingElementLimit(device, 4);
}
const GPU_WARD_REDUCTION_WORKGROUP_SIZE = 256;

/** Number of `uint32` words of {@link GPUWardRegionsProps.parameters}: `[seed]`. */
export const GPU_WARD_REGIONS_PARAMETER_LENGTH = REGIONALIZATION_SEED_PARAMETER_LENGTH;

/** Per-frame settings of {@link GPUWardRegions}, packed by {@link getGPUWardRegionsParameterValues}. */
export type GPUWardRegionsSettings = {
  /** Reproducible tie-order seed, an integer in `[0, 2^32 - 1]`. Defaults to 0. */
  seed?: number;
};

/**
 * Packs {@link GPUWardRegionsSettings} into the {@link GPU_WARD_REGIONS_PARAMETER_LENGTH}
 * `uint32` words of {@link GPUWardRegionsProps.parameters}.
 */
export function getGPUWardRegionsParameterValues(
  settings: GPUWardRegionsSettings = {}
): Uint32Array {
  return getRegionalizationSeedParameterValues('GPUWardRegions', settings.seed);
}

/** Words of {@link GPUWardRegionsOutput.status}. */
export const GPU_WARD_STATUS_LAYOUT = {
  iterationCount: 0,
  converged: 1,
  iterationLimitReached: 2,
  invalidCount: 3,
  length: 4
} as const;

/**
 * Word of {@link GPUWardRegionsOutput.status} that receives the number of merge rounds executed by
 * the `'mutual-nearest'` {@link GPUWardRegionsProps.mergeSchedule}. It is optional: it is written
 * only when `output.status` holds more than {@link GPU_WARD_STATUS_LAYOUT}`.length` words, and never by the
 * `'sequential'` schedule (whose rounds are its merges).
 */
export const GPU_WARD_ROUND_COUNT_STATUS_WORD = GPU_WARD_STATUS_LAYOUT.length;

/** Merge order of {@link GPUWardRegions}; see {@link GPUWardRegionsProps.mergeSchedule}. */
export type GPUWardMergeSchedule = 'sequential' | 'mutual-nearest';

export type GPUWardRegionsProps = {
  id?: string;
  /**
   * Spatial weights that constrain which regions may merge. Two rows are adjacent when either
   * lists the other, so directed (for example k-nearest-neighbor) weights are symmetrized inside
   * the contributor; weights that declare `information.symmetric === true` are used as they are. At most
   * {@link getGPURegionalizationMaximumSlotCount} `neighbors` slots (16777216 on a default
   * device).
   * If `status.overflow` or `status.candidateOverflow` is nonzero, merges are disabled and the
   * partition is suppressed: labels are `0xffffffff`, objective is NaN and converged is zero.
   */
  weights: GPUSpatialWeights;
  /** Row-major feature values. */
  values: GraphDataView<'float32'>;
  columnCount?: number;
  /**
   * Standardize every column to mean 0 and population standard deviation 1 (divisor `n`, the
   * `StandardScaler` convention, over finite entries) before merging, so columns in different
   * units weigh equally. Defaults to true; pass false when `values` is already on a common scale.
   * `output.objective` is then in standardized units.
   */
  standardize?: boolean;
  targetRegionCount: number;
  /**
   * Maximum adjacent-region merges (`'sequential'`) or maximum merge rounds (`'mutual-nearest'`).
   * Must not exceed `rowCount - targetRegionCount`. Every iteration is unrolled at compile time.
   */
  maximumIterations: number;
  /**
   * Compile-time merge order. Defaults to `'sequential'`: one merge per iteration, always the
   * globally cheapest adjacent pair, so `n - k` iterations are needed.
   *
   * `'mutual-nearest'` merges, in one round, every pair of regions that are each other's cheapest
   * adjacent region (reciprocal nearest neighbors, ties by the same seed-keyed total pair order),
   * often reducing the number of rounds substantially. A star adjacency still needs `n - k`
   * rounds: only the center and its chosen leaf are reciprocal. `maximumIterations` is an
   * upper bound on rounds, not a logarithmic convergence guarantee. When a round would pass
   * `targetRegionCount`, only the cheapest pairs in that total order are merged. Ward's linkage
   * is reducible without contiguity constraints (complete adjacency), so the set of merges of the
   * whole dendrogram is the same; but a round also merges expensive pairs before cheaper pairs
   * that only appear after other merges of the round, so stopping at `targetRegionCount` can give
   * a different partition than `'sequential'`. The two agree when the target is a natural cut
   * (every merge below the cut is cheaper than every merge above it, for example well separated
   * clusters), and the result is always a valid partition whose `objective` is its exact
   * within-region sum of squared deviations. With contiguity constraints Ward can also have
   * inversions (a merged region can be cheaper to join than its parts), which makes the two
   * schedules differ further. In this mode `status[iterationCount]` still counts merges applied.
   */
  mergeSchedule?: GPUWardMergeSchedule;
  /**
   * Per-frame `uint32` words ({@link GPU_WARD_REGIONS_PARAMETER_LENGTH}): the tie-order seed,
   * written with {@link getGPUWardRegionsParameterValues}.
   */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUWardRegionsOutput;
};

/** Caller-owned outputs of {@link GPUWardRegions}. */
export type GPUWardRegionsOutput = {
  /** Region label per row: the smallest row of its region, or `0xffffffff` for incomplete adjacency. */
  labels: GraphDataView<'uint32'>;
  /** Within-region sum of squared deviations, or NaN when adjacency loss suppresses the partition. */
  objective: GraphDataView<'float32'>;
  /**
   * Four words indexed by {@link GPU_WARD_STATUS_LAYOUT}; `iterationCount` is the number of merges
   * applied in either schedule. A fifth word ({@link GPU_WARD_ROUND_COUNT_STATUS_WORD}) is
   * written when present and the schedule is `'mutual-nearest'`.
   */
  status: GraphDataView<'uint32'>;
};

/**
 * Spatially constrained Ward agglomeration with an explicit merge budget.
 *
 * `output.objective` is the within-region sum of squared deviations of the returned
 * partition (every row starts as its own region with zero, each merge adds its Ward increase),
 * the same quantity as `withinSumOfSquares` of `GPURegionPartitionEvaluation` on the same table.
 *
 * Default change: columns are standardized (`standardize`, default true); the previous raw-value
 * behavior is `standardize: false`. Adjacency is the undirected union of the weights and their
 * transpose, so a directed link is a link in both directions.
 *
 * Every row begins as its own region. Each iteration merges the adjacent region pair with the
 * smallest Ward increase in within-region squared error. Ties use a stable seed-keyed pair order.
 * With `mergeSchedule: 'mutual-nearest'` each iteration is a round that merges all mutually
 * cheapest pairs at once (see {@link GPUWardRegionsProps.mergeSchedule}).
 * Disconnected weights can prevent the requested region count; `output.status` reports
 * that condition without readback during execution. Once no merge is possible (no adjacent
 * region pair remains, the target is reached, or the input is invalid) the remaining unrolled
 * iterations are gated off on the GPU through indirect dispatches with zero workgroups.
 * Both schedules accept 1–8 attribute columns and a target of 1 through the input row count.
 * The iteration budget is at most the input row count minus the target. Mutual-nearest uses
 * cooperative selection through 4,096 rows and distributed selection above that size. The
 * estimated graph is limited to 32,768 command nodes. At a 128 MiB storage binding limit,
 * the input CSR is capped at 16,777,216 slots and the region table at 33,554,432 words.
 */
export class GPUWardRegions implements GPUCommandNodeProducer {
  /** Upper bound including the transitive active-graph and selection nodes. */
  readonly estimatedCommandNodeCount: number;
  readonly id: string;
  readonly props: Readonly<GPUWardRegionsProps>;
  readonly rowCount: number;
  readonly columnCount: number;

  constructor(props: GPUWardRegionsProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'weights',
      'values',
      'columnCount',
      'standardize',
      'targetRegionCount',
      'maximumIterations',
      'mergeSchedule',
      'parameters',
      'output'
    ]);
    const weights = captureConstructionFields(snapshot.weights, [
      'offsets',
      'neighbors',
      'weights',
      'distances',
      'status',
      'information',
      'spatialContext'
    ]);
    const information = weights.information
      ? captureConstructionFields(weights.information, [
          'rowCount',
          'transform',
          'symmetric',
          'hasSelfWeights',
          'provenance'
        ])
      : undefined;
    props = Object.freeze({
      ...snapshot,
      weights: Object.freeze({
        ...weights,
        status: weights.status
          ? captureConstructionFields(weights.status, [
              'count',
              'requiredCount',
              'overflow',
              'candidateOverflow',
              'complete',
              'uncertainCount',
              'unresolvedCount',
              'invalidCount',
              'iterationCount',
              'converged',
              'iterationLimitReached',
              'approximation'
            ])
          : undefined,
        information: information
          ? Object.freeze({
              ...information,
              provenance: information.provenance
                ? captureConstructionFields(information.provenance, [
                    'source',
                    'criterion',
                    'neighborCount',
                    'radius',
                    'order'
                  ])
                : undefined
            })
          : undefined,
        spatialContext: weights.spatialContext
          ? snapshotConstructionSpatialContext(weights.spatialContext)
          : undefined
      }),
      output: captureConstructionFields(snapshot.output, ['labels', 'objective', 'status'])
    });
    this.id = props.id ?? 'ward-regions';
    this.props = props;
    this.rowCount = validateGPUSpatialWeights(this.id, props.weights);
    validateRegionalizationWeightsCompleteness(this.id, props.weights);
    this.columnCount = props.columnCount ?? 1;
    const {id, rowCount, columnCount} = this;
    const {output} = props;
    validateCapacity(id, 'columnCount', columnCount, 1, GPU_WARD_MAXIMUM_COLUMNS);
    validateCapacity(id, 'targetRegionCount', props.targetRegionCount, 1, rowCount);
    validateCapacity(
      id,
      'maximumIterations',
      props.maximumIterations,
      0,
      rowCount - props.targetRegionCount
    );
    this.estimatedCommandNodeCount = estimateWardCommandNodeCount(
      rowCount,
      props.maximumIterations,
      props.mergeSchedule === 'mutual-nearest'
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    if (
      props.mergeSchedule !== undefined &&
      props.mergeSchedule !== 'sequential' &&
      props.mergeSchedule !== 'mutual-nearest'
    ) {
      validateRequirement(
        id,
        false,
        `mergeSchedule must be 'sequential' or 'mutual-nearest'; received mergeSchedule=${props.mergeSchedule}`,
        {
          code: 'INVALID_OPTION',
          path: 'mergeSchedule',
          received: props.mergeSchedule,
          expected: ['sequential', 'mutual-nearest']
        }
      );
    }
    validateRegionalizationParameters(id, props.parameters, GPU_WARD_REGIONS_PARAMETER_LENGTH);
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    if (props.values.length !== rowCount * columnCount) {
      validateRequirement(
        id,
        false,
        `values length must equal rows * columnCount; received props.values.length=${props.values.length}`
      );
    }
    validateSinglePackedView(output.labels, ['uint32'], `${id} output.labels`);
    if (output.labels.length !== rowCount) {
      validateRequirement(
        id,
        false,
        `output.labels length must equal the weights row count; received output.labels.length=${output.labels.length}`
      );
    }
    validateSinglePackedView(output.objective, ['float32'], `${id} output.objective`);
    validateSinglePackedView(output.status, ['uint32'], `${id} output.status`);
    if (output.objective.length < 1) {
      validateRequirement(
        id,
        false,
        `output.objective must hold one value; received output.objective.length=${output.objective.length}`
      );
    }
    if (output.status.length < GPU_WARD_STATUS_LAYOUT.length) {
      validateRequirement(
        id,
        false,
        `output.status must hold ${GPU_WARD_STATUS_LAYOUT.length} words; received output.status.length=${output.status.length}, GPU_WARD_STATUS_LAYOUT.length=${GPU_WARD_STATUS_LAYOUT.length}`
      );
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [output.labels, output.objective, output.status],
      [
        props.weights.offsets,
        props.weights.neighbors,
        props.weights.weights,
        props.weights.status?.overflow,
        props.weights.status?.candidateOverflow,
        props.values,
        props.parameters
      ]
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, columnCount} = this;
    const {output, parameters} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      props.weights.offsets,
      props.weights.neighbors,
      props.weights.weights,
      props.weights.status?.overflow,
      props.weights.status?.candidateOverflow,
      props.values,
      parameters,
      output.labels,
      output.objective,
      output.status
    ]);
    validateRegionalizationSlotCount(
      id,
      props.weights,
      getGPURegionalizationMaximumSlotCount(graph.device)
    );
    const regionStride = props.standardize === false ? 2 * columnCount + 2 : columnCount + 1;
    validateMaximumCount(
      id,
      'rows x region statistic stride',
      rowCount * regionStride,
      getGPUWardMaximumRegionTableWordCount(graph.device)
    );
    const regions = createTransientView(graph, `${id}-regions`, 'float32', rowCount * regionStride);
    const mutual = props.mergeSchedule === 'mutual-nearest';
    const hasRoundCountWord = output.status.length > GPU_WARD_ROUND_COUNT_STATUS_WORD;
    // Sequential: [regions left]. Mutual-nearest: [regions left, rounds, exhausted, round merges,
    // round cost bits].
    const state = createTransientView(graph, `${id}-state`, 'uint32', mutual ? 5 : 1);
    const standardize = props.standardize !== false;
    const table = standardize
      ? createTransientView(graph, `${id}-table`, 'float32', rowCount * columnCount)
      : props.values;
    const activeGraph = new WardActiveGraph(graph, id, rowCount, props.weights);
    const mutualBuffers = mutual
      ? {
          rowCost: createTransientView(graph, `${id}-row-cost`, 'uint32', rowCount),
          rowOther: createTransientView(graph, `${id}-row-other`, 'uint32', rowCount),
          regionCost: createTransientView(graph, `${id}-region-cost`, 'uint32', rowCount),
          regionKey: createTransientView(graph, `${id}-region-key`, 'uint32', rowCount),
          regionOther: createTransientView(graph, `${id}-region-other`, 'uint32', rowCount),
          mergeFlag: createTransientView(graph, `${id}-merge-flag`, 'uint32', rowCount),
          selectionSummary: createTransientView(graph, `${id}-selection-summary`, 'uint32', 7),
          selectionHistogram: createTransientView(
            graph,
            `${id}-selection-histogram`,
            'uint32',
            GPU_WARD_MUTUAL_SELECTION_RADIX_BIN_COUNT
          )
        }
      : null;
    const candidateCostA = createTransientView(
      graph,
      `${id}-candidate-cost-a`,
      'float32',
      rowCount
    );
    const candidateCostB = createTransientView(
      graph,
      `${id}-candidate-cost-b`,
      'float32',
      rowCount
    );
    const candidateFirstA = createTransientView(
      graph,
      `${id}-candidate-first-a`,
      'uint32',
      rowCount
    );
    const candidateFirstB = createTransientView(
      graph,
      `${id}-candidate-first-b`,
      'uint32',
      rowCount
    );
    const candidateSecondA = createTransientView(
      graph,
      `${id}-candidate-second-a`,
      'uint32',
      rowCount
    );
    const candidateSecondB = createTransientView(
      graph,
      `${id}-candidate-second-b`,
      'uint32',
      rowCount
    );
    const candidateKeyA = createTransientView(graph, `${id}-candidate-key-a`, 'uint32', rowCount);
    const candidateKeyB = createTransientView(graph, `${id}-candidate-key-b`, 'uint32', rowCount);
    // Workgroup-tree argmin stages over the (cost, key, first, second) total order. Each stage
    // shrinks the candidate list by the workgroup size instead of by two, so a 100k-row problem
    // needs three dispatches per merge instead of seventeen. The plan is the same every merge.
    const reductionStages: {activeCount: number; workgroupSize: number; nextCount: number}[] = [];
    for (let activeCount = mutual ? 1 : rowCount; activeCount > 1; ) {
      const workgroupSize = clamp(
        2 ** Math.ceil(Math.log2(activeCount)),
        2,
        GPU_WARD_REDUCTION_WORKGROUP_SIZE
      );
      const nextCount = Math.ceil(activeCount / workgroupSize);
      reductionStages.push({activeCount, workgroupSize, nextCount});
      activeCount = nextCount;
    }
    // Indirect dispatch triples of the gated per-merge kernels: slot 0 for the row-parallel
    // candidates and relabel kernels, slot 1 + s for reduction stage s. The apply kernel zeroes
    // every x once no further merge is possible, so the remaining iterations launch nothing. The
    // apply kernel itself stays ungated: one buffer must not be both an indirect argument and
    // storage-written in one dispatch.
    const rowWorkgroupSize = getAutomaticWGSLKernelWorkgroupSize(rowCount);
    const gate =
      props.maximumIterations > 0
        ? createWGSLDispatchGate(graph, {
            id: `${id}-merge-dispatch`,
            operation: 'GPUWardRegions',
            shapes: [
              [rowCount, rowWorkgroupSize],
              // Slot 1: the one-workgroup cooperative kernels of the mutual-nearest rounds.
              ...(mutual
                ? [[GPU_WARD_REDUCTION_WORKGROUP_SIZE, GPU_WARD_REDUCTION_WORKGROUP_SIZE] as const]
                : []),
              ...reductionStages.map(stage => [stage.activeCount, stage.workgroupSize] as const)
            ]
          })
        : null;
    const declarations = `const ROW_COUNT: u32 = ${rowCount}u;
const COLUMN_COUNT: u32 = ${columnCount}u;
const REGION_STRIDE: u32 = ${regionStride}u;
const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;
const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
${IS_FINITE_FLOAT_WGSL}
fn regionCount(region: u32) -> f32 { return regions[regionsOffset + region * REGION_STRIDE]; }
fn regionSum(region: u32, column: u32) -> f32 { return regions[regionsOffset + region * REGION_STRIDE + 1u + column]; }`;
    // Stable seed-keyed pair order. The seed is the per-frame parameter word, so a new seed is a
    // buffer write; only kernels that bind `parameters` include this function.
    const pairKeyWGSL = `${HASH_UINT32_WGSL}
fn pairKey(first: u32, second: u32) -> u32 {
  return hashUint32((first * 0x9e3779b9u) ^ second ^ parameters[parametersOffset]);
}`;
    const parametersBinding: WGSLKernelBinding = {
      name: 'parameters',
      view: parameters,
      type: 'u32',
      access: 'read'
    };
    const nodes: GPUCommandNode<Parameters>[] = [
      ...activeGraph.getInitializeNodes(),
      ...(standardize
        ? [
            createStandardizeColumnsNode<Parameters>(graph, {
              id: `${id}-standardize`,
              operation: 'GPUWardRegions',
              values: props.values,
              scaled: table,
              rowCount,
              columnCount
            })
          ]
        : []),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-initialize-status`,
        operation: 'GPUWardRegions',
        variant: 'initialize-status',
        invocationCount: 1,
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read_write'},
          {
            name: 'objective',
            view: output.objective,
            type: 'f32',
            access: 'read_write'
          },
          {name: 'status', view: output.status, type: 'u32', access: 'read_write'},
          ...(gate && props.weights.status?.overflow
            ? [
                {
                  name: 'inputOverflow',
                  view: props.weights.status.overflow,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          ...(gate && props.weights.status?.candidateOverflow
            ? [
                {
                  name: 'inputCandidateOverflow',
                  view: props.weights.status.candidateOverflow,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          ...(gate ? [gate.binding] : [])
        ],
        body: `state[stateOffset] = ${rowCount}u;
  ${
    mutual
      ? `state[stateOffset + 1u] = 0u;
  state[stateOffset + 2u] = 0u;
  state[stateOffset + 3u] = 0u;
  state[stateOffset + 4u] = 0u;`
      : ''
  }
  objective[objectiveOffset] = 0.0;
  status[statusOffset] = 0u;
  status[statusOffset + 1u] = 0u;
  status[statusOffset + 2u] = 0u;
  status[statusOffset + 3u] = 0u;
  ${mutual && hasRoundCountWord ? `status[statusOffset + ${GPU_WARD_ROUND_COUNT_STATUS_WORD}u] = 0u;` : ''}
  ${
    gate
      ? `if (${props.weights.status?.overflow ? 'inputOverflow[inputOverflowOffset] != 0u' : 'false'} ||
      ${props.weights.status?.candidateOverflow ? 'inputCandidateOverflow[inputCandidateOverflowOffset] != 0u' : 'false'}) {
    ${gate.disarmWGSL}
  } else {
    ${gate.armWGSL}
  }`
      : ''
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-initialize-regions`,
        operation: 'GPUWardRegions',
        variant: 'initialize-regions',
        invocationCount: rowCount,
        bindings: [
          {name: 'offsets', view: props.weights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: props.weights.neighbors, type: 'u32', access: 'read'},
          {name: 'values', view: props.values, type: 'f32', access: 'read'},
          {name: 'table', view: table, type: 'f32', access: 'read'},
          {name: 'labels', view: output.labels, type: 'u32', access: 'read_write'},
          {name: 'regions', view: regions, type: 'f32', access: 'read_write'},
          {
            name: 'status',
            view: output.status,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        ],
        declarations,
        body: `labels[labelsOffset + index] = index;
  let regionBase = regionsOffset + index * REGION_STRIDE;
  regions[regionBase] = 1.0;
  var invalidCount = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    invalidCount += select(0u, 1u, !isFiniteFloat(values[valuesOffset + index * COLUMN_COUNT + column]));
    regions[regionBase + 1u + column] = ${standardize ? 'table[tableOffset + index * COLUMN_COUNT + column]' : '0.0'};
    ${standardize ? '' : 'regions[regionBase + 1u + COLUMN_COUNT + column] = table[tableOffset + index * COLUMN_COUNT + column];'}
  }
  ${standardize ? '' : 'regions[regionBase + REGION_STRIDE - 1u] = 0.0;'}
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    invalidCount += select(0u, 1u, neighbors[neighborsOffset + slot] >= ROW_COUNT);
  }
  if (invalidCount > 0u) { atomicAdd(&status[statusOffset + 3u], invalidCount); }`
      })
    ];

    for (let iteration = 0; iteration < props.maximumIterations; iteration++) {
      const contracted = activeGraph.getRoundNodes(
        iteration,
        gate!,
        regions,
        columnCount,
        !standardize
      );
      nodes.push(...contracted.nodes);
      const adjacency = contracted.adjacency;
      if (mutualBuffers) {
        nodes.push(
          ...this.createMutualNearestRoundNodes(graph, {
            iteration,
            buffers: mutualBuffers,
            adjacency,
            parents: activeGraph.parents,
            changed: activeGraph.changed,
            regions,
            state,
            gate: gate!,
            rowWorkgroupSize,
            declarations,
            pairKeyWGSL,
            parametersBinding
          })
        );
        continue;
      }
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-iteration-${iteration}-candidates`,
          operation: 'GPUWardRegions',
          variant: 'adjacent-candidates',
          invocationCount: rowCount,
          workgroupSize: rowWorkgroupSize,
          ...gate!.getGate(0),
          bindings: [
            {name: 'heads', view: adjacency.heads, type: 'u32', access: 'read'},
            {name: 'edges', view: adjacency.edges, type: 'u32', access: 'read'},
            {name: 'links', view: adjacency.links, type: 'u32', access: 'read'},
            {name: 'costs', view: adjacency.costs, type: 'f32', access: 'read'},
            {name: 'costOut', view: candidateCostA, type: 'f32', access: 'read_write'},
            {name: 'firstOut', view: candidateFirstA, type: 'u32', access: 'read_write'},
            {name: 'secondOut', view: candidateSecondA, type: 'u32', access: 'read_write'},
            parametersBinding
          ],
          declarations: `const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
${pairKeyWGSL}`,
          // The gate guarantees more than TARGET_REGION_COUNT regions remain: it is armed while
          // state > target and disarmed by the merge that reaches the target.
          body: `var bestFirst = NONE;
  var bestSecond = NONE;
  var bestIncrease = LARGE_INCREASE;
  var bestKey = NONE;
  {
    var edge = heads[headsOffset + index];
    loop {
      if (edge == NONE) { break; }
      let first = edges[edgesOffset + 2u * edge];
      let second = edges[edgesOffset + 2u * edge + 1u];
      let increase = costs[costsOffset + edge];
      edge = links[linksOffset + 2u * edge + select(1u, 0u, first == index)];
      if (first != index) { continue; }
      let key = pairKey(first, second);
      if (increase < bestIncrease || (increase == bestIncrease &&
          (key < bestKey || (key == bestKey && (first < bestFirst || (first == bestFirst && second < bestSecond)))))) {
        bestFirst = first; bestSecond = second; bestIncrease = increase; bestKey = key;
      }
    }
  }
  costOut[costOutOffset + index] = bestIncrease;
  firstOut[firstOutOffset + index] = bestFirst;
  secondOut[secondOutOffset + index] = bestSecond;`
        })
      );

      // The order is total, so the winner does not depend on the tree shape. The first stage
      // derives pair keys from the candidates, which replaces a separate key kernel.
      let sourceCost = candidateCostA;
      let sourceFirst = candidateFirstA;
      let sourceSecond = candidateSecondA;
      let sourceKey: GraphDataView<'uint32'> | null = null;
      let destinationCost = candidateCostB;
      let destinationFirst = candidateFirstB;
      let destinationSecond = candidateSecondB;
      let destinationKey = candidateKeyB;
      let spareKey = candidateKeyA;
      for (const [
        reduction,
        {activeCount, workgroupSize, nextCount}
      ] of reductionStages.entries()) {
        const keyExpression = sourceKey
          ? 'keyIn[keyInOffset + index]'
          : 'select(pairKey(first, second), NONE, first == NONE)';
        // The first stage derives keys (and reads the seed); later stages read the key buffer.
        const keyBindings: WGSLKernelBinding[] = sourceKey
          ? [{name: 'keyIn', view: sourceKey, type: 'u32', access: 'read'}]
          : [parametersBinding];
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-iteration-${iteration}-reduce-${reduction}`,
            operation: 'GPUWardRegions',
            variant: 'workgroup-reduction',
            invocationCount: activeCount,
            workgroupSize,
            guardIndex: false,
            ...gate!.getGate(1 + reduction),
            bindings: [
              {name: 'costIn', view: sourceCost, type: 'f32', access: 'read'},
              {name: 'firstIn', view: sourceFirst, type: 'u32', access: 'read'},
              {name: 'secondIn', view: sourceSecond, type: 'u32', access: 'read'},
              ...keyBindings,
              {name: 'costOut', view: destinationCost, type: 'f32', access: 'read_write'},
              {name: 'firstOut', view: destinationFirst, type: 'u32', access: 'read_write'},
              {name: 'secondOut', view: destinationSecond, type: 'u32', access: 'read_write'},
              {name: 'keyOut', view: destinationKey, type: 'u32', access: 'read_write'}
            ],
            declarations: `const INPUT_COUNT: u32 = ${activeCount}u;
const OUTPUT_COUNT: u32 = ${nextCount}u;
const WORKGROUP_SIZE: u32 = ${workgroupSize}u;
const NONE: u32 = 0xffffffffu;
const LARGE_INCREASE: f32 = 3.402823466e+38;
var<workgroup> sharedCost: array<f32, ${workgroupSize}>;
var<workgroup> sharedKey: array<u32, ${workgroupSize}>;
var<workgroup> sharedFirst: array<u32, ${workgroupSize}>;
var<workgroup> sharedSecond: array<u32, ${workgroupSize}>;
${sourceKey ? '' : pairKeyWGSL}
fn isBetter(slot: u32, other: u32) -> bool {
  let cost = sharedCost[slot];
  let otherCost = sharedCost[other];
  if (cost != otherCost) { return cost < otherCost; }
  let key = sharedKey[slot];
  let otherKey = sharedKey[other];
  if (key != otherKey) { return key < otherKey; }
  let first = sharedFirst[slot];
  let otherFirst = sharedFirst[other];
  if (first != otherFirst) { return first < otherFirst; }
  return sharedSecond[slot] < sharedSecond[other];
}`,
            // No early return: every invocation of a workgroup must reach the barriers.
            body: `var cost = LARGE_INCREASE;
  var first = NONE;
  var second = NONE;
  var key = NONE;
  if (index < INPUT_COUNT) {
    cost = costIn[costInOffset + index];
    first = firstIn[firstInOffset + index];
    second = secondIn[secondInOffset + index];
    key = ${keyExpression};
  }
  sharedCost[localInvocationIndex] = cost;
  sharedKey[localInvocationIndex] = key;
  sharedFirst[localInvocationIndex] = first;
  sharedSecond[localInvocationIndex] = second;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (localInvocationIndex < stride && isBetter(localInvocationIndex + stride, localInvocationIndex)) {
      let winner = localInvocationIndex + stride;
      sharedCost[localInvocationIndex] = sharedCost[winner];
      sharedKey[localInvocationIndex] = sharedKey[winner];
      sharedFirst[localInvocationIndex] = sharedFirst[winner];
      sharedSecond[localInvocationIndex] = sharedSecond[winner];
    }
    workgroupBarrier();
  }
  let group = index / WORKGROUP_SIZE;
  if (localInvocationIndex == 0u && group < OUTPUT_COUNT) {
    costOut[costOutOffset + group] = sharedCost[0];
    firstOut[firstOutOffset + group] = sharedFirst[0];
    secondOut[secondOutOffset + group] = sharedSecond[0];
    keyOut[keyOutOffset + group] = sharedKey[0];
  }`
          })
        );
        // Ping-pong: the stage output becomes the next input; the old key buffer is reused.
        const nextKey = destinationKey;
        [sourceCost, destinationCost] = [destinationCost, sourceCost];
        [sourceFirst, destinationFirst] = [destinationFirst, sourceFirst];
        [sourceSecond, destinationSecond] = [destinationSecond, sourceSecond];
        sourceKey = nextKey;
        destinationKey = spareKey;
        spareKey = nextKey;
      }

      // The parent update runs before apply, which may disarm the gate at the target.
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-iteration-${iteration}-relabel`,
          operation: 'GPUWardRegions',
          variant: 'merge-parent',
          invocationCount: 1,
          bindings: [
            {name: 'first', view: sourceFirst, type: 'u32', access: 'read'},
            {name: 'second', view: sourceSecond, type: 'u32', access: 'read'},
            {name: 'parents', view: activeGraph.parents, type: 'u32', access: 'read_write'},
            {name: 'changed', view: activeGraph.changed, type: 'u32', access: 'read_write'},
            {name: 'status', view: output.status, type: 'u32', access: 'read'},
            {name: 'dispatch', view: gate!.view, type: 'u32', access: 'read'}
          ],
          declarations: 'const NONE: u32 = 0xffffffffu;',
          body: `let firstRegion = first[firstOffset];
  let secondRegion = second[secondOffset];
  if (dispatch[dispatchOffset] != 0u && status[statusOffset + 3u] == 0u && firstRegion != NONE) {
    parents[parentsOffset + secondRegion] = firstRegion;
    changed[changedOffset + firstRegion] = 1u; changed[changedOffset + secondRegion] = 1u;
  }`
        }),
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-iteration-${iteration}-apply`,
          operation: 'GPUWardRegions',
          variant: 'apply-merge',
          // contract-allow: single-invocation -- feature-column loop, columnCount <= GPU_WARD_MAXIMUM_COLUMNS (8), enforced at construction.
          invocationCount: 1,
          bindings: [
            {name: 'cost', view: sourceCost, type: 'f32', access: 'read'},
            {name: 'first', view: sourceFirst, type: 'u32', access: 'read'},
            {name: 'second', view: sourceSecond, type: 'u32', access: 'read'},
            {name: 'regions', view: regions, type: 'f32', access: 'read_write'},
            {name: 'state', view: state, type: 'u32', access: 'read_write'},
            {
              name: 'objective',
              view: output.objective,
              type: 'f32',
              access: 'read_write'
            },
            {name: 'status', view: output.status, type: 'u32', access: 'read_write'},
            gate!.binding
          ],
          declarations: `const COLUMN_COUNT: u32 = ${columnCount}u;
const REGION_STRIDE: u32 = ${regionStride}u;
const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;
const NONE: u32 = 0xffffffffu;
${standardize ? '' : ROUNDED_DIFFERENCE_WGSL}`,
          // A zero x in slot 0 means an earlier iteration disarmed the gate; the candidate buffers
          // then hold a stale winner that must not be applied again.
          body: `if (dispatch[dispatchOffset] == 0u) { return; }
  let firstRegion = first[firstOffset];
  let secondRegion = second[secondOffset];
  if (firstRegion != NONE && state[stateOffset] > TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u) {
    let firstBase = regionsOffset + firstRegion * REGION_STRIDE;
    let secondBase = regionsOffset + secondRegion * REGION_STRIDE;
    ${standardize ? '' : 'let secondCount = regions[secondBase];\n    let runtimeZero = bitcast<u32>(regions[firstBase + REGION_STRIDE - 1u]);'}
    regions[firstBase] += regions[secondBase];
    regions[secondBase] = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      ${
        standardize
          ? 'regions[firstBase + 1u + column] += regions[secondBase + 1u + column];'
          : `let originDifference = getRoundedDifference(regions[secondBase + 1u + COLUMN_COUNT + column], regions[firstBase + 1u + COLUMN_COUNT + column], runtimeZero);
      regions[firstBase + 1u + column] += regions[secondBase + 1u + column] + secondCount * originDifference;`
      }
      regions[secondBase + 1u + column] = 0.0;
    }
    objective[objectiveOffset] += cost[costOffset];
    state[stateOffset] -= 1u;
    status[statusOffset] += 1u;
  }
  // No adjacent pair, the target reached, or invalid input: no later merge can happen.
  if (firstRegion == NONE || state[stateOffset] <= TARGET_REGION_COUNT || status[statusOffset + 3u] != 0u) {
    ${gate!.disarmWGSL}
  }`
        })
      );
    }

    nodes.push(...activeGraph.getPublishNodes(output.labels));
    if (mutualBuffers) {
      nodes.push(this.createMutualNearestFinalizeNode(graph, state));
      nodes.push(...this.getIncompleteAdjacencySuppressionNodes(graph));
      return nodes;
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finalize`,
        operation: 'GPUWardRegions',
        variant: 'finalize',
        invocationCount: 1,
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'status', view: output.status, type: 'u32', access: 'read_write'}
        ],
        declarations: `const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;
const MAXIMUM_ITERATIONS: u32 = ${props.maximumIterations}u;`,
        body: `let remaining = state[stateOffset];
  let completed = status[statusOffset];
  status[statusOffset + 1u] = select(0u, 1u, remaining == TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u);
  status[statusOffset + 2u] = select(0u, 1u, remaining > TARGET_REGION_COUNT && completed == MAXIMUM_ITERATIONS && status[statusOffset + 3u] == 0u);`
      })
    );
    nodes.push(...this.getIncompleteAdjacencySuppressionNodes(graph));
    return nodes;
  }

  /** Suppress partition-dependent outputs when a supplied adjacency loss flag is set. */
  private getIncompleteAdjacencySuppressionNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): GPUCommandNode<Parameters>[] {
    const {id, props, rowCount} = this;
    const overflow = props.weights.status?.overflow;
    const candidateOverflow = props.weights.status?.candidateOverflow;
    if (!overflow && !candidateOverflow) return [];
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-suppress-incomplete-adjacency`,
        operation: 'GPUWardRegions',
        variant: 'suppress-incomplete-adjacency',
        invocationCount: rowCount,
        bindings: [
          ...(overflow
            ? [{name: 'inputOverflow', view: overflow, type: 'u32', access: 'read'} as const]
            : []),
          ...(candidateOverflow
            ? [
                {
                  name: 'inputCandidateOverflow',
                  view: candidateOverflow,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          {name: 'labels', view: props.output.labels, type: 'u32', access: 'read_write'},
          {name: 'objective', view: props.output.objective, type: 'f32', access: 'read_write'},
          {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
        ],
        body: `let incomplete = ${overflow ? 'inputOverflow[inputOverflowOffset] != 0u' : 'false'} ||
    ${candidateOverflow ? 'inputCandidateOverflow[inputCandidateOverflowOffset] != 0u' : 'false'};
  if (incomplete) {
    labels[labelsOffset + index] = 0xffffffffu;
    if (index == 0u) {
      var nanBits = 0x7fc00000u;
      objective[objectiveOffset] = bitcast<f32>(nanBits);
      status[statusOffset + ${GPU_WARD_STATUS_LAYOUT.converged}u] = 0u;
      status[statusOffset + ${GPU_WARD_STATUS_LAYOUT.iterationLimitReached}u] = 0u;
    }
  }`
      })
    ];
  }

  /**
   * One round of the `'mutual-nearest'` schedule. Every region finds its cheapest adjacent region
   * with three `atomicMin` passes over rows (cost bits, pair key, region id: together the same
   * total order as the sequential candidate order), reciprocal pairs are selected within the
   * remaining merge budget, and the selected pairs merge at once. The pairs are disjoint, so no
   * pointer jumping is needed. The round index is never in the WGSL: the rounds are identical and
   * the counter lives in the `state` word.
   */
  private createMutualNearestRoundNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    round: {
      iteration: number;
      buffers: Record<
        | 'rowCost'
        | 'rowOther'
        | 'regionCost'
        | 'regionKey'
        | 'regionOther'
        | 'mergeFlag'
        | 'selectionSummary'
        | 'selectionHistogram',
        GraphDataView<'uint32'>
      >;
      adjacency: WardActiveAdjacency;
      parents: GraphDataView<'uint32'>;
      changed: GraphDataView<'uint32'>;
      regions: GraphDataView<'float32'>;
      state: GraphDataView<'uint32'>;
      gate: WGSLDispatchGate<Parameters>;
      rowWorkgroupSize: number;
      declarations: string;
      pairKeyWGSL: string;
      parametersBinding: WGSLKernelBinding;
    }
  ): GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, columnCount} = this;
    const rawFeatures = props.standardize === false;
    const regionStride = rawFeatures ? 2 * columnCount + 2 : columnCount + 1;
    const {output} = props;
    const {
      iteration,
      buffers,
      adjacency,
      parents,
      changed,
      regions,
      state,
      gate,
      rowWorkgroupSize
    } = round;
    const {pairKeyWGSL, parametersBinding} = round;
    const prefix = `${id}-round-${iteration}`;
    const rowKernel = {
      operation: 'GPUWardRegions',
      invocationCount: rowCount,
      workgroupSize: rowWorkgroupSize,
      ...gate.getGate(0)
    };
    const cooperativeKernel = {
      operation: 'GPUWardRegions',
      invocationCount: GPU_WARD_REDUCTION_WORKGROUP_SIZE,
      workgroupSize: GPU_WARD_REDUCTION_WORKGROUP_SIZE,
      guardIndex: false,
      ...gate.getGate(1)
    };
    const noneDeclaration = 'const NONE: u32 = 0xffffffffu;';
    const rowsDeclaration = `${noneDeclaration}
const ROW_COUNT: u32 = ${rowCount}u;`;
    const rowCostRead: WGSLKernelBinding = {
      name: 'rowCost',
      view: buffers.rowCost,
      type: 'u32',
      access: 'read'
    };
    const rowOtherRead: WGSLKernelBinding = {
      name: 'rowOther',
      view: buffers.rowOther,
      type: 'u32',
      access: 'read'
    };
    const regionCostRead: WGSLKernelBinding = {
      name: 'regionCost',
      view: buffers.regionCost,
      type: 'u32',
      access: 'read'
    };
    const regionKeyRead: WGSLKernelBinding = {
      name: 'regionKey',
      view: buffers.regionKey,
      type: 'u32',
      access: 'read'
    };
    const mergeFlagBinding = (access: 'read' | 'read_write'): WGSLKernelBinding => ({
      name: 'mergeFlag',
      view: buffers.mergeFlag,
      type: 'u32',
      access
    });
    const regionOtherBinding = (access: 'read' | 'read_write'): WGSLKernelBinding => ({
      name: 'regionOther',
      view: buffers.regionOther,
      type: 'u32',
      access
    });
    const hasRoundCountWord = output.status.length > GPU_WARD_ROUND_COUNT_STATUS_WORD;

    return [
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-reset-nearest`,
        variant: 'mutual-reset-nearest',
        bindings: [
          {name: 'regionCost', view: buffers.regionCost, type: 'u32', access: 'read_write'},
          {name: 'regionKey', view: buffers.regionKey, type: 'u32', access: 'read_write'},
          regionOtherBinding('read_write')
        ],
        declarations: noneDeclaration,
        body: `regionCost[regionCostOffset + index] = NONE;
  regionKey[regionKeyOffset + index] = NONE;
  regionOther[regionOtherOffset + index] = NONE;`
      }),
      // The row's cheapest adjacent region over the (increase, pair key, region id) total order.
      // Costs are non-negative, so their float32 bit patterns order like the floats and let the
      // region minima use integer atomics.
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-nearest-candidates`,
        variant: 'mutual-nearest-candidates',
        bindings: [
          {name: 'heads', view: adjacency.heads, type: 'u32', access: 'read'},
          {name: 'edges', view: adjacency.edges, type: 'u32', access: 'read'},
          {name: 'links', view: adjacency.links, type: 'u32', access: 'read'},
          {name: 'costs', view: adjacency.costs, type: 'f32', access: 'read'},
          {name: 'rowCost', view: buffers.rowCost, type: 'u32', access: 'read_write'},
          {name: 'rowOther', view: buffers.rowOther, type: 'u32', access: 'read_write'},
          parametersBinding
        ],
        declarations: `${noneDeclaration}
${pairKeyWGSL}`,
        body: `let region = index;
  var bestCost = NONE;
  var bestKey = NONE;
  var bestOther = NONE;
  var edge = heads[headsOffset + index];
  loop {
    if (edge == NONE) { break; }
    let first = edges[edgesOffset + 2u * edge];
    let second = edges[edgesOffset + 2u * edge + 1u];
    let other = select(first, second, first == region);
    let cost = bitcast<u32>(max(costs[costsOffset + edge], 0.0));
    edge = links[linksOffset + 2u * edge + select(1u, 0u, first == region)];
    let key = pairKey(first, second);
    if (cost < bestCost || (cost == bestCost &&
        (key < bestKey || (key == bestKey && other < bestOther)))) {
      bestCost = cost; bestKey = key; bestOther = other;
    }
  }
  rowCost[rowCostOffset + index] = bestCost;
  rowOther[rowOtherOffset + index] = bestOther;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-nearest-cost`,
        variant: 'mutual-nearest-cost',
        bindings: [
          rowCostRead,
          {name: 'regionCost', view: buffers.regionCost, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations: noneDeclaration,
        body: `let cost = rowCost[rowCostOffset + index];
  if (cost != NONE) { atomicMin(&regionCost[regionCostOffset + index], cost); }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-nearest-key`,
        variant: 'mutual-nearest-key',
        bindings: [
          rowCostRead,
          rowOtherRead,
          regionCostRead,
          {name: 'regionKey', view: buffers.regionKey, type: 'atomic<u32>', access: 'read_write'},
          parametersBinding
        ],
        declarations: `${noneDeclaration}
${pairKeyWGSL}`,
        body: `let cost = rowCost[rowCostOffset + index];
  let region = index;
  if (cost != NONE && cost == regionCost[regionCostOffset + region]) {
    let other = rowOther[rowOtherOffset + index];
    atomicMin(&regionKey[regionKeyOffset + region], pairKey(min(region, other), max(region, other)));
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-nearest-region`,
        variant: 'mutual-nearest-region',
        bindings: [
          rowCostRead,
          rowOtherRead,
          regionCostRead,
          regionKeyRead,
          {
            name: 'regionOther',
            view: buffers.regionOther,
            type: 'atomic<u32>',
            access: 'read_write'
          },
          parametersBinding
        ],
        declarations: `${noneDeclaration}
${pairKeyWGSL}`,
        body: `let cost = rowCost[rowCostOffset + index];
  let region = index;
  let other = rowOther[rowOtherOffset + index];
  if (cost != NONE && cost == regionCost[regionCostOffset + region] &&
      pairKey(min(region, other), max(region, other)) == regionKey[regionKeyOffset + region]) {
    atomicMin(&regionOther[regionOtherOffset + region], other);
  }`
      }),
      // Small inputs keep the cooperative path; large inputs distribute counting and radix selection.
      ...(rowCount > WARD_MUTUAL_COOPERATIVE_MAXIMUM_ROW_COUNT
        ? getWardMutualSelectionNodes(graph, {
            id: prefix,
            rowCount,
            targetRegionCount: props.targetRegionCount,
            rowWorkgroupSize,
            gate,
            regionCost: buffers.regionCost,
            regionKey: buffers.regionKey,
            regionOther: buffers.regionOther,
            mergeFlag: buffers.mergeFlag,
            summary: buffers.selectionSummary,
            histogram: buffers.selectionHistogram,
            state,
            status: output.status
          })
        : [
            createWGSLKernelNode<Parameters>(graph, {
              ...cooperativeKernel,
              id: `${prefix}-select-pairs`,
              variant: 'mutual-select-pairs',
              bindings: [
                regionCostRead,
                regionKeyRead,
                regionOtherBinding('read'),
                mergeFlagBinding('read_write'),
                {name: 'state', view: state, type: 'u32', access: 'read'},
                {name: 'status', view: output.status, type: 'u32', access: 'read'}
              ],
              declarations: `${rowsDeclaration}
const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;
const WORKGROUP_SIZE: u32 = ${GPU_WARD_REDUCTION_WORKGROUP_SIZE}u;
var<workgroup> sharedCount: atomic<u32>;
var<workgroup> uniformValue: u32;
// First region of a reciprocal pair: it and its choice name each other.
fn isMutual(region: u32) -> bool {
  let other = regionOther[regionOtherOffset + region];
  return other != NONE && other > region && other < ROW_COUNT &&
    regionOther[regionOtherOffset + other] == region;
}
fn getWord(region: u32, word: u32) -> u32 {
  if (word == 0u) { return regionCost[regionCostOffset + region]; }
  if (word == 1u) { return regionKey[regionKeyOffset + region]; }
  return region;
}
// Sums the lanes' counts through the shared atomic and returns the total to every lane.
fn reduceCount(lane: u32, laneCount: u32) -> u32 {
  if (lane == 0u) { atomicStore(&sharedCount, 0u); }
  workgroupBarrier();
  atomicAdd(&sharedCount, laneCount);
  workgroupBarrier();
  if (lane == 0u) { uniformValue = atomicLoad(&sharedCount); }
  return workgroupUniformLoad(&uniformValue);
}`,
              // Every lane reaches every barrier: all branch conditions come from workgroupUniformLoad.
              body: `let lane = localInvocationIndex;
  var laneMutual = 0u;
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    if (isMutual(region)) { laneMutual += 1u; }
  }
  let mutualCount = reduceCount(lane, laneMutual);
  // A merge is allowed only down to the target, and never on invalid input.
  let regionsLeft = state[stateOffset];
  var budget = 0u;
  if (regionsLeft > TARGET_REGION_COUNT && status[statusOffset + 3u] == 0u) {
    budget = regionsLeft - TARGET_REGION_COUNT;
  }
  if (lane == 0u) { uniformValue = budget; }
  let uniformBudget = workgroupUniformLoad(&uniformValue);
  var remaining = uniformBudget;
  var threshold0 = 0u;
  var threshold1 = 0u;
  var threshold2 = 0u;
  if (uniformBudget > 0u && mutualCount > uniformBudget) {
    for (var wordIndex = 0u; wordIndex < 3u; wordIndex++) {
      var prefix = 0u;
      for (var bit = 32u; bit > 0u; bit--) {
        let shift = bit - 1u;
        var laneZero = 0u;
        for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
          if (!isMutual(region)) { continue; }
          if (wordIndex > 0u && getWord(region, 0u) != threshold0) { continue; }
          if (wordIndex > 1u && getWord(region, 1u) != threshold1) { continue; }
          let word = getWord(region, wordIndex);
          if ((((word ^ prefix) >> shift) >> 1u) != 0u) { continue; }
          if (((word >> shift) & 1u) == 0u) { laneZero += 1u; }
        }
        let zeroCount = reduceCount(lane, laneZero);
        if (zeroCount < remaining) {
          remaining -= zeroCount;
          prefix |= 1u << shift;
        }
      }
      if (wordIndex == 0u) { threshold0 = prefix; }
      else if (wordIndex == 1u) { threshold1 = prefix; }
      else { threshold2 = prefix; }
    }
  }
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    var accepted = isMutual(region) && uniformBudget > 0u;
    if (accepted && mutualCount > uniformBudget) {
      let word0 = getWord(region, 0u);
      let word1 = getWord(region, 1u);
      accepted = word0 < threshold0 || (word0 == threshold0 &&
        (word1 < threshold1 || (word1 == threshold1 && region <= threshold2)));
    }
    mergeFlag[mergeFlagOffset + region] = select(0u, 1u, accepted);
  }`
            })
          ]),
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-merge-regions`,
        variant: 'mutual-merge-regions',
        bindings: [
          {name: 'changed', view: changed, type: 'u32', access: 'read_write'},
          {name: 'regions', view: regions, type: 'f32', access: 'read_write'},
          regionOtherBinding('read'),
          mergeFlagBinding('read')
        ],
        declarations: `const REGION_STRIDE: u32 = ${regionStride}u;
${rawFeatures ? ROUNDED_DIFFERENCE_WGSL : ''}`,
        // The accepted pairs are disjoint, so no thread writes a row another thread reads.
        body: `if (mergeFlag[mergeFlagOffset + index] == 0u) { return; }
  let firstBase = regionsOffset + index * REGION_STRIDE;
  let secondRegion = regionOther[regionOtherOffset + index];
  let secondBase = regionsOffset + secondRegion * REGION_STRIDE;
  changed[changedOffset + index] = 1u; changed[changedOffset + secondRegion] = 1u;
  ${
    rawFeatures
      ? `let secondCount = regions[secondBase];
  let runtimeZero = bitcast<u32>(regions[firstBase + REGION_STRIDE - 1u]);
  for (var column = 0u; column < ${columnCount}u; column++) {
    let originDifference = getRoundedDifference(regions[secondBase + ${columnCount + 1}u + column], regions[firstBase + ${columnCount + 1}u + column], runtimeZero);
    regions[firstBase + 1u + column] += regions[secondBase + 1u + column] + secondCount * originDifference;
  }
  regions[firstBase] += secondCount;`
      : `
  for (var word = 0u; word < REGION_STRIDE; word++) {
    regions[firstBase + word] += regions[secondBase + word];
  }`
  }`
      }),
      // Only merged roots change parents. Dense row labels are published after all rounds.
      createWGSLKernelNode<Parameters>(graph, {
        ...rowKernel,
        id: `${prefix}-relabel`,
        variant: 'mutual-relabel',
        bindings: [
          {name: 'parents', view: parents, type: 'u32', access: 'read_write'},
          {name: 'regions', view: regions, type: 'f32', access: 'read_write'},
          regionOtherBinding('read'),
          mergeFlagBinding('read')
        ],
        declarations: `${noneDeclaration}
const REGION_STRIDE: u32 = ${regionStride}u;
// First region of the pair whose second region is \`region\`, or NONE.
fn getMergedInto(region: u32) -> u32 {
  let partner = regionOther[regionOtherOffset + region];
  if (partner != NONE && partner < region && mergeFlag[mergeFlagOffset + partner] != 0u &&
      regionOther[regionOtherOffset + partner] == region) {
    return partner;
  }
  return NONE;
}`,
        body: `let rowTarget = getMergedInto(index);
  if (rowTarget != NONE) { parents[parentsOffset + index] = rowTarget; }
  if (getMergedInto(index) != NONE) {
    for (var word = 0u; word < REGION_STRIDE; word++) {
      regions[regionsOffset + index * REGION_STRIDE + word] = 0.0;
    }
  }`
      }),
      // One workgroup: the round's merge count and cost, summed in a fixed lane and tree order.
      createWGSLKernelNode<Parameters>(graph, {
        ...cooperativeKernel,
        id: `${prefix}-sum-merges`,
        variant: 'mutual-sum-merges',
        bindings: [
          regionCostRead,
          mergeFlagBinding('read'),
          {name: 'state', view: state, type: 'u32', access: 'read_write'}
        ],
        declarations: `const ROW_COUNT: u32 = ${rowCount}u;
const WORKGROUP_SIZE: u32 = ${GPU_WARD_REDUCTION_WORKGROUP_SIZE}u;
var<workgroup> sharedCost: array<f32, ${GPU_WARD_REDUCTION_WORKGROUP_SIZE}>;
var<workgroup> sharedCount: array<u32, ${GPU_WARD_REDUCTION_WORKGROUP_SIZE}>;`,
        body: `let lane = localInvocationIndex;
  var cost = 0.0;
  var count = 0u;
  for (var region = lane; region < ROW_COUNT; region += WORKGROUP_SIZE) {
    if (mergeFlag[mergeFlagOffset + region] != 0u) {
      cost += bitcast<f32>(regionCost[regionCostOffset + region]);
      count += 1u;
    }
  }
  sharedCost[lane] = cost;
  sharedCount[lane] = count;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      sharedCost[lane] += sharedCost[lane + stride];
      sharedCount[lane] += sharedCount[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    state[stateOffset + 3u] = sharedCount[0];
    state[stateOffset + 4u] = bitcast<u32>(sharedCost[0]);
  }`
      }),
      // One thread, ungated (it writes the gate): applies the round to the totals.
      createWGSLKernelNode<Parameters>(graph, {
        operation: 'GPUWardRegions',
        id: `${prefix}-finish`,
        variant: 'mutual-finish',
        invocationCount: 1,
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read_write'},
          {name: 'objective', view: output.objective, type: 'f32', access: 'read_write'},
          {name: 'status', view: output.status, type: 'u32', access: 'read_write'},
          gate.binding
        ],
        declarations: `const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;`,
        // A zero x in slot 0 means an earlier round disarmed the gate; the sums are then stale.
        body: `if (dispatch[dispatchOffset] == 0u) { return; }
  let merged = state[stateOffset + 3u];
  objective[objectiveOffset] += bitcast<f32>(state[stateOffset + 4u]);
  state[stateOffset] -= merged;
  state[stateOffset + 1u] += 1u;
  status[statusOffset] += merged;
  ${hasRoundCountWord ? `status[statusOffset + ${GPU_WARD_ROUND_COUNT_STATUS_WORD}u] = state[stateOffset + 1u];` : ''}
  // No reciprocal pair means no adjacent regions remain (the cheapest pair is always reciprocal).
  if (merged == 0u) { state[stateOffset + 2u] = 1u; }
  if (merged == 0u || state[stateOffset] <= TARGET_REGION_COUNT || status[statusOffset + 3u] != 0u) {
    ${gate.disarmWGSL}
  }`
      })
    ];
  }

  private createMutualNearestFinalizeNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    state: GraphDataView<'uint32'>
  ): GPUCommandNode<Parameters> {
    const {id, props} = this;
    return createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-finalize`,
      operation: 'GPUWardRegions',
      variant: 'mutual-finalize',
      invocationCount: 1,
      bindings: [
        {name: 'state', view: state, type: 'u32', access: 'read'},
        {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
      ],
      // The round budget is an override, not WGSL text, so builds that differ only in
      // `maximumIterations` share one shader module.
      declarations: `const TARGET_REGION_COUNT: u32 = ${props.targetRegionCount}u;
override MAXIMUM_ROUNDS: u32;`,
      constants: {MAXIMUM_ROUNDS: props.maximumIterations},
      body: `let remaining = state[stateOffset];
  let valid = status[statusOffset + 3u] == 0u;
  status[statusOffset + 1u] = select(0u, 1u, remaining == TARGET_REGION_COUNT && valid);
  status[statusOffset + 2u] = select(0u, 1u, remaining > TARGET_REGION_COUNT && valid &&
    state[stateOffset + 1u] == MAXIMUM_ROUNDS && state[stateOffset + 2u] == 0u);`
    });
  }
}
