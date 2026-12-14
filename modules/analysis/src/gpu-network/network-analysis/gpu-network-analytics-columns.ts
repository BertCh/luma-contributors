// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateNetworkViewBindings, getNetworkPhysicalBuffer} from '../network-view-utils';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createMaskedWeakComponentNodes} from '../../analysis-core/kernels/masked-weak-components';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateGPUNetworkTopology,
  type GPUNetworkAdjacency
} from '../../analysis-core/contracts/network-topology';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/index';

/** Published GPUReduction emits one extent partial per 256 input rows. */
const NETWORK_ANALYTICS_REDUCTION_WORKGROUP_SIZE = 256;

/**
 * One node-aligned analytics column and its optional normalized and extent companions.
 *
 * @typeParam Format Element format of the raw column.
 */
export type GPUNetworkAnalyticsColumn<Format extends 'uint32' | 'float32'> = {
  /** Caller-owned raw column with one packed row per node. Any graph view, including transients. */
  output: GraphDataView<Format>;
  /**
   * Optional caller-owned column holding `(value - min) / (max - min)`, or 0 when
   * `max <= min`. For large uint32 values, differences are computed before float32 conversion.
   * Adding it schedules a GPU min/max reduction. Any graph view of one packed
   * `float32` row per node.
   */
  normalized?: GraphDataView<'float32'>;
  /**
   * Optional two-row `[min, max]` of the raw column. Graph-owned scratch when omitted but
   * `normalized` is given.
   */
  extent?: GraphDataView<Format>;
};

/**
 * Properties for {@link GPUNetworkAnalyticsColumns}.
 *
 * Compile-time: node count, which metrics and optional views exist, and `maximumIterations`,
 * which is baked into the command graph.
 * Per-frame: the contents of the CSR, so closing a road in a live buffer changes every column on
 * the next encoding without recompiling.
 */
export type GPUNetworkAnalyticsColumnsProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'network-analytics-columns'`. */
  id?: string;
  /**
   * Forward network connectivity; edge weights are ignored. `offsets` has `nodeCount + 1` rows and
   * `neighbors` indices `>= nodeCount` are ignored. Any graph view, so a CSR built in the same
   * graph by `GPUCOOToCSR` works as well as an imported buffer.
   *
   * Without `reverseTopology` the graph is treated as UNDIRECTED, so the forward CSR must be
   * symmetric: every two-way road is listed in both directions (the same convention as
   * `GPUNetworkReachability`). With `reverseTopology` the graph is directed.
   */
  topology: GPUNetworkAdjacency;
  /** Optional reverse CSR with the same node count. Its presence makes the graph directed. */
  reverseTopology?: Pick<GPUNetworkAdjacency, 'offsets' | 'neighbors'>;
  /**
   * Outgoing degree (incident degree when undirected): the number of live slots of the node's row,
   * those whose neighbor is `< nodeCount`. A self-loop slot counts once, as in luma.gl's
   * `GPUGraphAlgorithmsDegree`. `GPUNetworkStatistics` counts an undirected self-loop twice (the
   * modularity volume rule), so its degrees differ from this column on nodes with self-loops.
   */
  degree?: GPUNetworkAnalyticsColumn<'uint32'>;
  /** Incoming degree: the live slots of the node's row in the reverse CSR. Requires the reverse CSR. */
  inDegree?: GPUNetworkAnalyticsColumn<'uint32'>;
  /**
   * Weak connected component label, the lowest node index of each component once converged.
   * `maximumIterations` (default 32) is compile-time. Offsets beyond neighbor capacity are
   * clamped to the stored slots.
   */
  components?: {
    output: GraphDataView<'uint32'>;
    maximumIterations?: number;
    /** Caller-owned one-row status words. */
    status?: Pick<GPUIterationStatusPort, 'converged'>;
  };
};

function snapshotNetworkAnalyticsColumnsProps(originalProps: GPUNetworkAnalyticsColumnsProps) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'topology',
    'reverseTopology',
    'degree',
    'inDegree',
    'components'
  ]);
  const {topology, reverseTopology, degree, inDegree} = props;
  const components =
    props.components &&
    captureConstructionFields(props.components, ['output', 'maximumIterations', 'status']);
  const status =
    components?.status &&
    captureWritableStatusFields(
      props.id ?? 'network-analytics-columns',
      components.status,
      ['converged'],
      'components.status'
    );
  const columnFields = ['output', 'normalized', 'extent'] as const;
  return Object.freeze({
    ...props,
    topology:
      topology &&
      captureConstructionFields(topology, ['offsets', 'neighbors', 'weights', 'nodePositions']),
    ...(reverseTopology && {
      reverseTopology: captureConstructionFields(reverseTopology, ['offsets', 'neighbors'])
    }),
    ...(degree && {degree: captureConstructionFields(degree, columnFields)}),
    ...(inDegree && {inDegree: captureConstructionFields(inDegree, columnFields)}),
    ...(components && {
      components: status ? Object.freeze({...components, status}) : components
    })
  });
}

type AnalyticsAlgorithm = {
  getNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[];
};

type AnalyticsMetric = {
  /** Node ID suffix, for example `page-rank`. */
  step: string;
  algorithm: AnalyticsAlgorithm;
  format?: 'uint32' | 'float32';
  raw?: GraphDataView<'uint32' | 'float32'>;
  normalized?: GraphDataView<'float32'>;
  extent?: GraphDataView<'uint32' | 'float32'>;
};

/**
 * Publishes node-aligned `float32` and `uint32` analytics columns for a CSR road network, ready
 * for deck.gl styling: degree, in-degree and weak component labels, optionally normalized to
 * [0, 1] with a GPU min/max.
 *
 * It runs analysis-owned kernels directly on the caller's CSR views, so nothing is rebuilt or
 * copied and transient CSRs (for example from `GPUCOOToCSR`) work. Published luma.gl graph
 * algorithms (PageRank, k-core, label propagation) only accept physical topology, so those
 * metrics are not offered. Every encoding recomputes every column.
 *
 * Without a reverse CSR the graph is undirected and the forward CSR must be symmetric. Reverse
 * CSRs can be built with `GPUCOOToCSR`.
 *
 * Degree rules: a slot whose neighbor is `>= nodeCount` is not an edge and is not counted, and a
 * self-loop slot counts once (as luma.gl `GPUGraphAlgorithmsDegree` counts it).
 * `GPUNetworkStatistics` follows the modularity volume rule instead, where an undirected self-loop
 * adds 2.
 *
 * Non-goals: weighted metrics (edge weights are ignored), betweenness or closeness centrality,
 * modularity-optimizing communities, and CPU readback of any column.
 */
export class GPUNetworkAnalyticsColumns implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated construction snapshot. */
  readonly props: ReturnType<typeof snapshotNetworkAnalyticsColumnsProps>;
  /** Number of nodes, `topology.offsets.length - 1`. */
  readonly nodeCount: number;
  private readonly metrics: readonly AnalyticsMetric[];

  constructor(originalProps: GPUNetworkAnalyticsColumnsProps) {
    const props = snapshotNetworkAnalyticsColumnsProps(originalProps);
    this.id = props.id ?? 'network-analytics-columns';
    this.props = props;
    const {id} = this;
    this.nodeCount = validateGPUNetworkTopology(id, props.topology).nodeCount;
    const {nodeCount} = this;
    if (props.reverseTopology) {
      validateSinglePackedView(
        props.reverseTopology.offsets,
        ['uint32'],
        `${id} reverseTopology.offsets`
      );
      validateSinglePackedView(
        props.reverseTopology.neighbors,
        ['uint32'],
        `${id} reverseTopology.neighbors`
      );
      if (props.reverseTopology.offsets.length !== nodeCount + 1) {
        throw new Error(
          `${id} reverseTopology.offsets must contain the same number of rows as topology.offsets`
        );
      }
    }
    if (!props.degree && !props.inDegree && !props.components) {
      throw new Error(`${id} requires at least one metric`);
    }
    validateCapacity(
      id,
      'components.maximumIterations (label propagation iterations)',
      props.components?.maximumIterations ?? 32,
      1,
      1024
    );
    if (props.inDegree && !props.reverseTopology) {
      throw new Error(`${id} inDegree requires reverseTopology`);
    }
    const nodeColumns: [string, GraphDataView, 'uint32' | 'float32'][] = [];
    const scalars: [string, GraphDataView | undefined, 'uint32' | 'float32'][] = [];
    const companions: [string, GraphDataView<'float32'> | GraphDataView | undefined, number][] = [];
    for (const [name, metric, format] of [
      ['degree', props.degree, 'uint32'],
      ['inDegree', props.inDegree, 'uint32']
    ] as const) {
      if (!metric) {
        continue;
      }
      nodeColumns.push([`${name}.output`, metric.output, format]);
      if (metric.normalized) {
        companions.push([`${name}.normalized`, metric.normalized, nodeCount]);
        validateSinglePackedView(metric.normalized, ['float32'], `${id} ${name}.normalized`);
      }
      if (metric.extent) {
        companions.push([`${name}.extent`, metric.extent, 2]);
        validateSinglePackedView(metric.extent, [format], `${id} ${name}.extent`);
      }
    }
    if (props.components) {
      nodeColumns.push(['components.output', props.components.output, 'uint32']);
    }
    scalars.push(['components.status.converged', props.components?.status?.converged, 'uint32']);
    for (const [name, view, format] of nodeColumns) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (view.length !== nodeCount) {
        throw new Error(`${id} ${name} length must equal the node count`);
      }
    }
    for (const [name, view, format] of scalars) {
      if (!view) {
        continue;
      }
      validateSinglePackedView(view, [format], `${id} ${name}`);
      if (view.length !== 1) {
        throw new Error(`${id} ${name} must contain exactly one row`);
      }
    }
    for (const [name, view, length] of companions) {
      if (view && view.length !== length) {
        throw new Error(
          `${id} ${name} must contain ${length === 2 ? 'exactly two rows' : 'one row per node'}`
        );
      }
    }
    const inputBuffers = [
      props.topology.offsets,
      props.topology.neighbors,
      props.reverseTopology?.offsets,
      props.reverseTopology?.neighbors
    ]
      .filter(view => view !== undefined)
      .map(getNetworkPhysicalBuffer);
    const outputBuffers = [
      ...nodeColumns.map(([, view]) => view),
      ...scalars.map(([, view]) => view),
      ...companions.map(([, view]) => view)
    ]
      .filter(view => view !== undefined)
      .map(getNetworkPhysicalBuffer);
    if (
      new Set(outputBuffers).size !== outputBuffers.length ||
      outputBuffers.some(buffer => inputBuffers.includes(buffer))
    ) {
      throw new Error(`${id} outputs must use separate buffers from each other and from inputs`);
    }

    this.metrics = this.createMetrics();
  }

  /** Returns each requested gpu-graph algorithm followed by the optional normalization nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, nodeCount} = this;
    validateNetworkViewBindings(id, graph, getViews(props), {
      componentChanged: props.components ? 4 : 0,
      // Extent reduction has two words per partial row; later levels only shrink.
      extent: this.metrics.some(metric => metric.extent || metric.normalized) ? 8 : 0,
      extentPartials: this.metrics.some(metric => metric.extent || metric.normalized)
        ? Math.ceil(nodeCount / NETWORK_ANALYTICS_REDUCTION_WORKGROUP_SIZE) * 8
        : 0
    });
    const nodes: GPUCommandNode<Parameters>[] = [];
    for (const metric of this.metrics) {
      nodes.push(...metric.algorithm.getNodes(graph));
    }
    for (const metric of this.metrics) {
      if ((!metric.extent && !metric.normalized) || !metric.raw || !metric.format) {
        continue;
      }
      const extent =
        metric.extent ??
        createTransientView(graph, `${id}-${metric.step}-extent-scratch`, metric.format, 2);
      nodes.push(
        ...new GPUReduction({
          id: `${id}-${metric.step}-extent`,
          input: metric.raw,
          output: extent,
          operation: 'extent'
        }).getCommandNodes(graph)
      );
      if (!metric.normalized) continue;
      const elementType = metric.format === 'uint32' ? 'u32' : 'f32';
      // Up to 2^24, all endpoints and their differences are exactly representable in float32.
      const largeIntegerNormalization =
        elementType === 'u32'
          ? `if (highest > 16777216u) {
    if (highest > lowest) {
      scaled = f32(raw[rawOffset + index] - lowest) / f32(highest - lowest);
    }
  } else `
          : '';
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-${metric.step}-normalize`,
          operation: 'GPUNetworkAnalyticsColumns',
          variant: 'normalize',
          bindings: [
            {name: 'raw', view: metric.raw, type: elementType, access: 'read'},
            {name: 'extent', view: extent, type: elementType, access: 'read'},
            {name: 'normalized', view: metric.normalized, type: 'f32', access: 'read_write'}
          ],
          invocationCount: nodeCount,
          body: `let lowest = extent[extentOffset];
  let highest = extent[extentOffset + 1u];
  var scaled = 0.0;
  ${largeIntegerNormalization}{
    let lowestFloat = f32(lowest);
    let range = f32(highest) - lowestFloat;
    if (range > 0.0) {
      scaled = (f32(raw[rawOffset + index]) - lowestFloat) / range;
    }
  }
  normalized[normalizedOffset + index] = scaled;`
        })
      );
    }
    return nodes;
  }

  private createMetrics(): AnalyticsMetric[] {
    const {id, props, nodeCount} = this;
    const metrics: AnalyticsMetric[] = [];
    // Live slots of the row: a slot whose neighbor is >= nodeCount is not an edge (the documented
    // rule, and the one the component labels follow), so the offset difference would overcount
    // (review network-paths-06). A self-loop slot counts once.
    const createDegreeAlgorithm = (
      step: string,
      adjacency: Pick<GPUNetworkAdjacency, 'offsets' | 'neighbors'>,
      output: GraphDataView<'uint32'>
    ): AnalyticsAlgorithm => ({
      getNodes: <Parameters>(graph: GPUCommandGraph<Parameters>) => [
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-${step}`,
          operation: 'GPUNetworkAnalyticsColumns',
          variant: step,
          bindings: [
            {name: 'offsets', view: adjacency.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: adjacency.neighbors, type: 'u32', access: 'read'},
            {name: 'degrees', view: output, type: 'u32', access: 'read_write'}
          ],
          invocationCount: nodeCount,
          declarations: `const NODE_COUNT: u32 = ${nodeCount}u;
const SLOT_CAPACITY: u32 = ${adjacency.neighbors.length}u;`,
          body: `let firstSlot = min(offsets[offsetsOffset + index], SLOT_CAPACITY);
  let endSlot = min(offsets[offsetsOffset + index + 1u], SLOT_CAPACITY);
  var liveCount = 0u;
  for (var slot = firstSlot; slot < endSlot; slot++) {
    liveCount += select(0u, 1u, neighbors[neighborsOffset + slot] < NODE_COUNT);
  }
  degrees[degreesOffset + index] = liveCount;`
        })
      ]
    });
    if (props.degree) {
      metrics.push({
        step: 'degree',
        algorithm: createDegreeAlgorithm('degree', props.topology, props.degree.output),
        format: 'uint32',
        raw: props.degree.output,
        normalized: props.degree.normalized,
        extent: props.degree.extent
      });
    }
    if (props.inDegree && props.reverseTopology) {
      metrics.push({
        step: 'in-degree',
        algorithm: createDegreeAlgorithm('in-degree', props.reverseTopology, props.inDegree.output),
        format: 'uint32',
        raw: props.inDegree.output,
        normalized: props.inDegree.normalized,
        extent: props.inDegree.extent
      });
    }
    if (props.components) {
      const {components} = props;
      metrics.push({
        step: 'components',
        algorithm: {
          getNodes: <Parameters>(graph: GPUCommandGraph<Parameters>) =>
            createMaskedWeakComponentNodes<Parameters>(graph, {
              id: `${id}-components`,
              operation: 'GPUNetworkAnalyticsColumns',
              nodeCount,
              offsets: props.topology.offsets,
              neighbors: props.topology.neighbors,
              labels: components.output,
              converged: components.status?.converged,
              iterations: components.maximumIterations ?? 32
            })
        }
      });
    }
    return metrics;
  }
}

/** Returns every graph view referenced by the props. */
function getViews(
  props: ReturnType<typeof snapshotNetworkAnalyticsColumnsProps>
): (GraphDataView | undefined)[] {
  return [
    props.topology.offsets,
    props.topology.neighbors,
    props.reverseTopology?.offsets,
    props.reverseTopology?.neighbors,
    ...[props.degree, props.inDegree].flatMap(metric => [
      metric?.output,
      metric?.normalized,
      metric?.extent
    ]),
    props.components?.output,
    props.components?.status?.converged
  ];
}
