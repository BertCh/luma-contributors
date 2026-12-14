// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {
  snapshotWeightsFields,
  snapshotWeightsPort
} from '../spatial-weights/weights-construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getGPUSpatialWeightsLossViews} from '../spatial-weights/gpu-chunked-spatial-weights';
import {validateRegionalizationWeightsCompleteness} from '../spatial-regionalization/adjacency-loss-suppression';
import {getGraphOutputViews} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {createMaskedWeakComponentNodes} from '../../analysis-core/kernels/masked-weak-components';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  validateViewLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {
  type GPUSpatialWeights,
  validateGPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {
  GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS,
  GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT,
  GPUSpatialWeightsMinimumSpanningTree
} from '../spatial-regionalization/gpu-spatial-weights-minimum-spanning-tree';

const OPERATION = 'GPUConstrainedSingleLinkageRegions';

/** Words of {@link GPUConstrainedSingleLinkageRegionsProps.parameters}. */
export const GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH = 1;

/**
 * Default `componentIterations`: label propagation with pointer shortcuts, the same bound as the
 * published connected components primitive. `output.status.converged` reports whether it was enough.
 */
export const GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_DEFAULT_COMPONENT_ITERATIONS = 32;

/**
 * Largest `componentIterations`. Each iteration adds two command nodes, so this keeps the node
 * count of the label stage well inside the shared command node budget.
 */
export const GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_MAXIMUM_COMPONENT_ITERATIONS = 256;

/** Command nodes allowed for the minimum spanning tree and the stable sort (an upper bound). */
const SPANNING_TREE_AND_SORT_NODE_ALLOWANCE = 1024;

/** Per-frame settings packed by {@link getGPUConstrainedSingleLinkageRegionsParameterValues}. */
export type GPUConstrainedSingleLinkageRegionsSettings = {
  /**
   * Target region count, at least 1. A value at or below the number of trees of the spanning
   * forest (the connected components of `weights`) cuts nothing; a value above the row count
   * cuts every edge.
   */
  regionCount: number;
};

/** Packs {@link GPUConstrainedSingleLinkageRegionsSettings} into the `uint32` words of `parameters`. */
export function getGPUConstrainedSingleLinkageRegionsParameterValues(
  settings: GPUConstrainedSingleLinkageRegionsSettings
): Uint32Array {
  validateCapacity(OPERATION, 'regionCount', settings.regionCount);
  return new Uint32Array([settings.regionCount]);
}

/**
 * Properties for {@link GPUConstrainedSingleLinkageRegions}.
 *
 * Compile-time: row count, slot capacity, `columnCount`, `standardize`, `componentIterations` and
 * which outputs exist. Per-frame: the contents of `values`, `weights` and `parameters`, so a
 * region-count slider is a buffer write.
 */
export type GPUConstrainedSingleLinkageRegionsProps = {
  /** Prefix for generated node IDs. Defaults to `'redcap-single-linkage'`. */
  id?: string;
  /** Symmetric contiguity weights, as for {@link GPUSpatialWeightsMinimumSpanningTree}. */
  weights: GPUSpatialWeights;
  /** Attribute table, row-major with `columnCount` columns (`rows * columnCount` entries). */
  values: GraphDataView<'float32'>;
  /** Number of attribute columns. Defaults to 1; at most 32. */
  columnCount?: number;
  /** Standardise each column to mean 0 and population SD 1 first. Defaults to true. */
  standardize?: boolean;
  /** Per-frame `uint32` words, see {@link getGPUConstrainedSingleLinkageRegionsParameterValues}. */
  parameters: GraphDataView<'uint32'>;
  /**
   * Iterations of the label propagation that names the regions. Defaults to
   * {@link GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_DEFAULT_COMPONENT_ITERATIONS}. A region that is a long
   * thin path may need more; check `output.status.converged`.
   */
  componentIterations?: number;
  /** Caller-owned outputs. */
  output: GPUConstrainedSingleLinkageRegionsOutput;
};

/** Caller-owned outputs of {@link GPUConstrainedSingleLinkageRegions}. */
export type GPUConstrainedSingleLinkageRegionsOutput = {
  /** Smallest row index per region once converged, or 0xffffffff throughout on weights loss. */
  labels: GraphDataView<'uint32'>;
  /** Optional one-row region count after the cuts; 0 on weights loss. */
  regionCount?: GraphDataView<'uint32'>;
  /**
   * Optional status scalars (one uint32 row each): `converged` is 1 when the label propagation
   * finished within `componentIterations` and the supplied weights are complete.
   * `iterationLimitReached` is 1 when the component budget was insufficient; both flags are 0
   * after weights overflow/candidateOverflow or a terminal offset beyond the slot capacity.
   * `iterationCount` is the executed label-propagation rounds (always `componentIterations`;
   * every round executes even after labels stabilize). It excludes the spanning-tree rounds.
   * `invalidCount` counts non-finite attribute entries as `GPUSpatialWeightsMinimumSpanningTree`.
   */
  status?: GPUIterationStatusPort & {invalidCount?: GraphDataView<'uint32'>};
};

/**
 * Cuts the heaviest edges of the contiguity-constrained single-linkage tree to form regions.
 * The requested region count `k` is a per-frame parameter.
 *
 * The minimum spanning tree of the contiguity graph under attribute dissimilarity
 * ({@link GPUSpatialWeightsMinimumSpanningTree}, squared Euclidean distance of the standardised
 * attributes) holds every single-linkage merge of the constrained agglomeration. Cutting its
 * `k - c` heaviest edges (`c` trees in the forest) leaves `k` contiguous regions. A stable
 * radix sort orders tree edges by `(cost, edge slot)`. The contributor masks the cut edges
 * and labels the weak components that remain. Every step is parallel. The regions for `k`
 * refine those for `k - 1`. Accepts 1–32 attribute columns and 1–256 component rounds. The
 * estimated graph is limited to 32,768 command nodes. The attribute, row, neighbor and edge
 * scratch allocations must each fit one storage binding (33,554,432 32-bit entries at 128 MiB).
 *
 * First-order single-linkage REDCAP (Guo 2008) uses the same tree and chooses cuts by the
 * reduction in within-region sum of squared deviations (SSD). For that partition, compose
 * {@link GPUSpatialWeightsMinimumSpanningTree} with {@link GPUSkaterRegions}. On a six-row path
 * with values `[0, 1, 2.1, 3.3, 4.6, 6.0]` and `k = 2`, the heaviest-edge cut yields
 * `{0..4}, {5}` (SSD 13.26). The SSD-based cut yields `{0, 1, 2}, {3, 4, 5}` (5.85).
 * Single linkage tends to peel off outlying rows.
 *
 * Weights must be symmetric. The contributor has no minimum region size constraint.
 *
 * **Reference.** The constrained single-linkage definition is evaluated by SciPy as a
 * minimum spanning tree plus a cut in
 * binary64. On a connected graph with distinct edge costs it has the same partition as
 * `sklearn.cluster.AgglomerativeClustering(linkage='single', connectivity=W)` on the same
 * preprocessed attribute table only when preprocessing and numerical distance handling preserve
 * the same edge order. Scikit-learn 1.6.1 temporarily replaces zero distances by machine epsilon
 * in its single-linkage MST: on the connected cycle 0--1--2--3--0, values [0,0,1e-18,3e-18],
 * standardize:false and k=3, its labels canonicalized to each cluster's smallest row are
 * [0,1,1,3], while this class retains the true zero-cost edge
 * and yields [0,0,2,3]. Scikit-learn also completes disconnected connectivity before
 * clustering; this class never adds links, so its region count cannot fall below the original
 * component count. The disconnected case is not equivalent. Connected and disconnected
 * eight-row examples were checked with scikit-learn 1.6.1 in `redcap-audit-b.oracle.py`.
 * Edge costs that tie make several partitions valid; compare on distinct costs.
 *
 * **float32 limits.** Costs are float32 squared distances, so two edges whose true costs differ
 * by less than about one part in `1e7` of the larger can swap order.
 */
export class GPUConstrainedSingleLinkageRegions implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUConstrainedSingleLinkageRegionsProps;
  /** Upper bound of the command nodes returned by `getCommandNodes`. */
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUConstrainedSingleLinkageRegionsProps) {
    const captured = snapshotWeightsFields(props, [
      'id',
      'weights',
      'values',
      'columnCount',
      'standardize',
      'parameters',
      'componentIterations',
      'output'
    ]);
    const output = snapshotWeightsFields(captured.output, ['labels', 'regionCount', 'status']);
    props = Object.freeze({
      ...captured,
      weights: snapshotWeightsPort(captured.weights),
      output: Object.freeze({
        ...output,
        status: output.status
          ? snapshotWeightsFields(output.status, [
              'converged',
              'iterationLimitReached',
              'iterationCount',
              'invalidCount'
            ])
          : undefined
      })
    });
    const id = props.id ?? 'redcap-single-linkage';
    this.id = id;
    this.props = props;
    const rows = validateGPUSpatialWeights(id, props.weights);
    validateRegionalizationWeightsCompleteness(id, props.weights);
    const columnCount = props.columnCount ?? 1;
    validateCapacity(id, 'columnCount', columnCount, 1, GPU_MINIMUM_SPANNING_TREE_MAXIMUM_COLUMNS);
    validateSinglePackedView(props.values, ['float32'], `${id} values`);
    validateRequirement(
      id,
      props.values.length === rows * columnCount,
      'values length must equal rows * columnCount'
    );
    validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
    validateRequirement(
      id,
      props.parameters.length >= GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH,
      `parameters must hold ${GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_PARAMETER_LENGTH} word`
    );
    validateCapacity(
      id,
      'componentIterations',
      props.componentIterations ??
        GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_DEFAULT_COMPONENT_ITERATIONS,
      1,
      GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_MAXIMUM_COMPONENT_ITERATIONS
    );
    validateSinglePackedView(props.output.labels, ['uint32'], `${id} output.labels`);
    validateRequirement(
      id,
      props.output.labels.length === rows,
      'output.labels length must equal the weights row count'
    );
    for (const [name, view] of [
      ['output.regionCount', props.output.regionCount],
      ['output.status.converged', props.output.status?.converged],
      ['output.status.iterationLimitReached', props.output.status?.iterationLimitReached]
    ] as const) {
      if (view) {
        validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
        validateCapacity(id, `${name} length`, view.length, 1);
      }
    }
    if (props.output.status?.iterationCount) {
      validateSinglePackedView(
        props.output.status.iterationCount,
        ['uint32'],
        `${id} output.status.iterationCount`
      );
      validateViewLength(id, 'output.status.iterationCount', props.output.status.iterationCount, 1);
    }
    if (props.output.status?.invalidCount) {
      validateSinglePackedView(
        props.output.status.invalidCount,
        ['uint32'],
        `${id} output.status.invalidCount`
      );
      validateCapacity(
        id,
        'output.status.invalidCount length',
        props.output.status.invalidCount.length,
        1
      );
    }
    this.estimatedCommandNodeCount =
      SPANNING_TREE_AND_SORT_NODE_ALLOWANCE +
      9 +
      2 *
        (props.componentIterations ??
          GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_DEFAULT_COMPONENT_ITERATIONS) +
      (props.output.status?.iterationCount ? 1 : 0) +
      (props.output.status?.invalidCount ? 1 : 0) +
      Number(Boolean(props.output.regionCount)) +
      Number(Boolean(props.output.status?.converged)) +
      Number(Boolean(props.output.status?.iterationLimitReached));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateSpatialOutputViews(
      this.id,
      Object.fromEntries(
        getGraphOutputViews({
          ...props.output,
          status: {
            converged: props.output.status?.converged,
            iterationCount: props.output.status?.iterationCount,
            iterationLimitReached: props.output.status?.iterationLimitReached,
            invalidCount: props.output.status?.invalidCount
          }
        }).map((view, index) => [`output[${index}]`, view])
      ),
      [
        {
          read: [props.output.status?.converged],
          write: [props.output.status?.iterationLimitReached]
        }
      ]
    );
    validateGraphOutputsDisjointFromInputs(
      id,
      [props.output.labels, props.output.regionCount, ...Object.values(props.output.status ?? {})],
      [
        props.values,
        props.parameters,
        props.weights.offsets,
        props.weights.neighbors,
        props.weights.weights,
        ...getGPUSpatialWeightsLossViews(props.weights)
      ]
    );
  }

  /** Returns the spanning tree, edge sort, masked-weights and component nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {weights, output} = props;
    const lossFlags = getGPUSpatialWeightsLossViews(weights);
    validateGraphViewsBelongToGraph(id, graph, [
      props.values,
      props.parameters,
      weights.offsets,
      weights.neighbors,
      ...lossFlags,
      output.labels,
      output.regionCount,
      ...Object.values(output.status ?? {})
    ]);
    const rows = weights.offsets.length - 1;
    const slots = weights.neighbors.length;
    const edgeCapacity = Math.max(rows - 1, 1);
    validateGraphChunkBindingRanges(graph, id, {
      values: props.values,
      parameters: props.parameters,
      offsets: weights.offsets,
      neighbors: weights.neighbors,
      ...Object.fromEntries(lossFlags.map((view, index) => [`loss${index}`, view])),
      ...Object.fromEntries(
        getGraphOutputViews({
          ...output,
          status: {
            converged: output.status?.converged,
            iterationCount: output.status?.iterationCount,
            iterationLimitReached: output.status?.iterationLimitReached,
            invalidCount: output.status?.invalidCount
          }
        }).map((view, index) => [`output[${index}]`, view])
      )
    });
    for (const [name, byteLength] of [
      ['standardized table', rows * (props.columnCount ?? 1) * 4],
      ['row scratch', rows * 4],
      ['neighbor scratch', Math.max(1, slots) * 4],
      // GPUSort's radix histogram is smaller than the edge plane; small sorts stay local.
      ['edge scratch', edgeCapacity * 4]
    ] as const)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'reduce row or neighbor slot counts'
      );
    const iterations =
      props.componentIterations ??
      GPU_CONSTRAINED_SINGLE_LINKAGE_REGIONS_DEFAULT_COMPONENT_ITERATIONS;
    const guardedOffsets = createTransientView(graph, `${id}-guarded-offsets`, 'uint32', rows + 1);
    const treeEdgeFlags = createTransientView(graph, `${id}-tree-edge-flags`, 'uint32', slots);
    const treeLabels = createTransientView(graph, `${id}-tree-labels`, 'uint32', rows);
    const treeStatus = output.status?.invalidCount
      ? createTransientView(
          graph,
          `${id}-tree-status`,
          'uint32',
          GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.length
        )
      : undefined;
    const edgeIds = createTransientView(graph, `${id}-edge-ids`, 'uint32', edgeCapacity);
    const edgeCount = createTransientView(graph, `${id}-edge-count`, 'uint32', 1);
    const edgeOverflow = createTransientView(graph, `${id}-edge-overflow`, 'uint32', 1);
    const edgeCosts = createTransientView(graph, `${id}-edge-costs`, 'float32', edgeCapacity);
    const sortKeys = createTransientView(graph, `${id}-sort-keys`, 'uint32', edgeCapacity);
    const sortSlots = createTransientView(graph, `${id}-sort-slots`, 'uint32', edgeCapacity);
    const sortedKeys = createTransientView(graph, `${id}-sorted-keys`, 'uint32', edgeCapacity);
    const sortedSlots = createTransientView(graph, `${id}-sorted-slots`, 'uint32', edgeCapacity);
    const keptNeighbors = createTransientView(graph, `${id}-kept-neighbors`, 'uint32', slots);
    const converged =
      output.status?.converged ??
      (output.status?.iterationLimitReached
        ? createTransientView(graph, `${id}-converged`, 'uint32', 1)
        : undefined);
    const declarations = `const ROWS: u32 = ${rows}u;
const EDGE_CAPACITY: u32 = ${edgeCapacity}u;`;
    const csrOverflow = `offsets[offsetsOffset + ${rows}u] > ${slots}u`;
    // The target region count minus the trees of the forest, clamped to the tree edges.
    const cutCountWGSL = `fn getCutCount(edgeTotal: u32, regionCount: u32) -> u32 {
  let trees = ROWS - edgeTotal;
  return min(select(0u, regionCount - trees, regionCount > trees), edgeTotal);
}`;
    const nodes: GPUCommandNode<Parameters>[] = [
      // An empty CSR prevents the spanning tree from traversing missing slots. The caller's
      // offsets remain available to distinguish a truncated CSR from an edgeless graph.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-guard-offsets`,
        operation: OPERATION,
        variant: 'guard-offsets',
        bindings: [
          {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
          {name: 'guardedOffsets', view: guardedOffsets, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows + 1,
        body: `guardedOffsets[guardedOffsetsOffset + index] = select(offsets[offsetsOffset + index], 0u, ${csrOverflow});`
      }),
      ...new GPUSpatialWeightsMinimumSpanningTree({
        id: `${id}-tree`,
        weights: {...weights, offsets: guardedOffsets},
        values: props.values,
        columnCount: props.columnCount,
        standardize: props.standardize,
        output: {
          treeEdgeFlags,
          componentLabels: treeLabels,
          status: treeStatus,
          edges: {ids: edgeIds, status: {count: edgeCount, overflow: edgeOverflow}},
          edgeDissimilarities: edgeCosts
        }
      }).getCommandNodes(graph),
      // Non-negative float32 bit patterns order like the values; padding sorts last.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sort-keys`,
        operation: OPERATION,
        variant: 'sort-keys',
        bindings: [
          {name: 'edgeIds', view: edgeIds, type: 'u32', access: 'read'},
          {name: 'edgeCount', view: edgeCount, type: 'u32', access: 'read'},
          {name: 'edgeCosts', view: edgeCosts, type: 'f32', access: 'read'},
          {name: 'sortKeys', view: sortKeys, type: 'u32', access: 'read_write'},
          {name: 'sortSlots', view: sortSlots, type: 'u32', access: 'read_write'}
        ],
        invocationCount: edgeCapacity,
        declarations,
        body: `let isEdge = index < edgeCount[edgeCountOffset];
  sortKeys[sortKeysOffset + index] = select(0xffffffffu, bitcast<u32>(edgeCosts[edgeCostsOffset + index]), isEdge);
  sortSlots[sortSlotsOffset + index] = edgeIds[edgeIdsOffset + index];`
      }),
      ...new GPUSort({
        id: `${id}-sort`,
        keys: sortKeys,
        values: sortSlots,
        outputKeys: sortedKeys,
        outputValues: sortedSlots,
        keyBits: 32
      }).getCommandNodes(graph),
      createFillNode<Parameters>(graph, {
        id: `${id}-clear-kept`,
        operation: OPERATION,
        view: keptNeighbors,
        type: 'u32',
        value: '0xffffffffu'
      }),
      // The first `edgeCount - cutCount` sorted edges survive.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-keep-edges`,
        operation: OPERATION,
        variant: 'keep-edges',
        bindings: [
          {name: 'sortedSlots', view: sortedSlots, type: 'u32', access: 'read'},
          {name: 'edgeCount', view: edgeCount, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
          {name: 'keptNeighbors', view: keptNeighbors, type: 'u32', access: 'read_write'}
        ],
        invocationCount: edgeCapacity,
        declarations: `${declarations}
${cutCountWGSL}`,
        body: `let edgeTotal = edgeCount[edgeCountOffset];
  let cutCount = getCutCount(edgeTotal, parameters[parametersOffset]);
  if (index < edgeTotal - cutCount) {
    let slot = sortedSlots[sortedSlotsOffset + index];
    keptNeighbors[keptNeighborsOffset + slot] = neighbors[neighborsOffset + slot];
  }`
      }),
      ...createMaskedWeakComponentNodes<Parameters>(graph, {
        id: `${id}-regions`,
        operation: OPERATION,
        nodeCount: rows,
        offsets: guardedOffsets,
        neighbors: keptNeighbors,
        labels: output.labels,
        converged,
        iterations
      }),
      ...(output.status?.iterationCount
        ? [
            createFillNode<Parameters>(graph, {
              id: `${id}-iteration-count`,
              operation: OPERATION,
              view: output.status.iterationCount,
              type: 'u32',
              value: `${iterations}u`
            })
          ]
        : []),
      ...(output.status?.iterationLimitReached && converged
        ? [
            createWGSLKernelNode<Parameters>(graph, {
              id: `${id}-iteration-limit`,
              operation: OPERATION,
              variant: 'iteration-limit',
              bindings: [
                {name: 'converged', view: converged, type: 'u32', access: 'read'},
                {
                  name: 'iterationLimitReached',
                  view: output.status.iterationLimitReached,
                  type: 'u32',
                  access: 'read_write'
                }
              ],
              invocationCount: 1,
              body: 'iterationLimitReached[iterationLimitReachedOffset] = 1u - min(converged[convergedOffset], 1u);'
            })
          ]
        : []),
      ...(output.regionCount
        ? [
            createWGSLKernelNode<Parameters>(graph, {
              id: `${id}-region-count`,
              operation: OPERATION,
              variant: 'region-count',
              bindings: [
                {name: 'edgeCount', view: edgeCount, type: 'u32', access: 'read'},
                {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
                {name: 'regionCount', view: output.regionCount, type: 'u32', access: 'read_write'}
              ],
              invocationCount: 1,
              declarations: `${declarations}
${cutCountWGSL}`,
              body: `let edgeTotal = edgeCount[edgeCountOffset];
  regionCount[regionCountOffset] = ROWS - edgeTotal + getCutCount(edgeTotal, parameters[parametersOffset]);`
            })
          ]
        : [])
    ];
    if (treeStatus && output.status?.invalidCount)
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-invalid-count`,
          operation: OPERATION,
          invocationCount: 1,
          bindings: [
            {name: 'treeStatus', view: treeStatus, type: 'u32', access: 'read'},
            {
              name: 'invalidCount',
              view: output.status.invalidCount,
              type: 'u32',
              access: 'read_write'
            }
          ],
          body: `invalidCount[invalidCountOffset] = treeStatus[treeStatusOffset + ${GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.invalidCount}u];`
        })
      );
    for (const [name, view, value] of [
      ['labels', output.labels, '0xffffffffu'],
      ['regionCount', output.regionCount, '0u'],
      ['converged', output.status?.converged, '0u'],
      ['iterationLimitReached', output.status?.iterationLimitReached, '0u']
    ] as const) {
      if (!view) continue;
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-suppress-${name}`,
          operation: OPERATION,
          variant: 'incomplete-input',
          bindings: [
            {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
            ...lossFlags.map((flag, index) => ({
              name: `loss${index}`,
              view: flag,
              type: 'u32' as const,
              access: 'read' as const
            })),
            {name: 'result', view, type: 'u32', access: 'read_write'}
          ],
          invocationCount: name === 'labels' ? rows : 1,
          body: `if (${[csrOverflow, ...lossFlags.map((_, index) => `loss${index}[loss${index}Offset] != 0u`)].join(' || ')}) {
  result[resultOffset + index] = ${value};
}`
        })
      );
    }
    return nodes;
  }
}
