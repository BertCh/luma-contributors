// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '../../analysis-core/contracts/network-topology';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUMapMatchedEdgeVolumes} from '../flow-aggregation/gpu-map-matched-edge-volumes';
import {getNetworkPhysicalBuffer} from '../network-view-utils';
import {
  ROAD_SCENE_DEGREE_BODY_WGSL,
  ROAD_SCENE_EDGES_BODY_WGSL,
  ROAD_SCENE_EDGES_WGSL,
  ROAD_SCENE_NEIGHBORS_WGSL,
  ROAD_SCENE_OBSERVATIONS_BODY_WGSL,
  ROAD_SCENE_OBSERVATIONS_WGSL,
  ROAD_SCENE_PARAMETER_WGSL,
  ROAD_SCENE_WALK_BODY_WGSL,
  ROAD_SCENE_WALK_WGSL
} from './synthetic-road-scene-kernels';
import {
  getGPUSyntheticRoadSceneShape,
  GPU_SYNTHETIC_ROAD_SCENE_LIMITS,
  GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH,
  SYNTHETIC_ROAD_SCENE_ID,
  type GPUSyntheticRoadSceneShape
} from './synthetic-road-scene-parameters';

const OPERATION = 'GPUSyntheticRoadScene';
const STATUS_FIELDS = ['complete'] as const;
// Five local nodes, three volume nodes, up to five scan passes and two optional demand nodes.
const MAXIMUM_COMMAND_NODE_COUNT = 15;
// The walk and observation kernels are the widest stages.
const MINIMUM_STORAGE_BUFFERS_PER_SHADER_STAGE = 8;

/** Caller-owned, exactly sized and packed scene destinations. Each port uses distinct storage. */
export type GPUSyntheticRoadSceneOutput = {
  /** Row-major nodes and directed CSR edges, with ascending neighbor rows per node. */
  topology: Required<GPUNetworkTopology>;
  /** float32x2 observations in track and time order, two observations for each traversal. */
  positions: GraphDataView<'float32x2'>;
  /** float32x2 positions at 1/4 and 3/4 along each directed edge before noise. */
  cleanPositions: GraphDataView<'float32x2'>;
  /** float32 seconds from time zero, restarting at zero on each track. */
  timestamps: GraphDataView<'float32'>;
  /** uint32 offsets, including the terminal offset, into the observation columns. */
  trackOffsets: GraphDataView<'uint32'>;
  /** uint32x2 (origin node row, destination node row), one ordered pair per input track. */
  odPairs: GraphDataView<'uint32x2'>;
  /** Optional unit flow per track, ready to bind as GPUTrafficAssignment demand columns. */
  demand?: {
    originNodes: GraphDataView<'uint32'>;
    origins: GraphDataView<'uint32'>;
    destinations: GraphDataView<'uint32'>;
    flows: GraphDataView<'float32'>;
  };
  traversedEdges: {
    /** uint32 directed CSR edge row per traversal. Observation row p refers to traversal floor(p/2). */
    edges: GraphDataView<'uint32'>;
    /** uint32 traversal count per track, always stepsPerTrack. */
    counts: GraphDataView<'uint32'>;
  };
  /** uint32 traversal count per directed CSR edge row, including repeated passages. */
  edgeVolumes: GraphDataView<'uint32'>;
  /** One iff the topology, tracks, counts and all spatial and temporal columns are usable. */
  status: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
};

export type GPUSyntheticRoadSceneProps = {
  /** Prefix for generated graph node and resource IDs. */
  id?: string;
  /** Number of nodes along the x axis. */
  columns: number;
  /** Number of nodes along the y axis. */
  rows: number;
  /** Exactly this many directed edges per track. */
  stepsPerTrack: number;
  /** Packed uint32 stable track identities. Repeated IDs create identical tracks and each counts. */
  trackIds: GraphDataView<'uint32'>;
  /** Packed uint32 words from getGPUSyntheticRoadSceneParameterValues. */
  parameters: GraphDataView<'uint32'>;
  /** Native planar coordinates. Omitted means unitless planar coordinates. */
  spatialContext?: GPUSpatialContext;
  output: GPUSyntheticRoadSceneOutput;
};

/**
 * Generates a rectangular planar street grid with one seeded bidirectional diagonal per block.
 * Each track starts at a seeded node and walks without immediate reversals. The start, turns, and
 * observation noise depend on the stable track ID, independently of track order.
 *
 * Compile-time: id, columns, rows, stepsPerTrack, spatialContext, and all view layouts.
 * Per-frame: contents of trackIds and parameters. Each execution overwrites every output row.
 * Invalid float settings still regenerate the integer topology, routes and volumes for that
 * submission. They fill every float destination with NaN and clear status.complete.
 */
export class GPUSyntheticRoadScene implements GPUCommandNodeProducer {
  static readonly limits = GPU_SYNTHETIC_ROAD_SCENE_LIMITS;
  readonly id: string;
  readonly shape: GPUSyntheticRoadSceneShape;
  readonly spatialContext: GPUSpatialContext;
  readonly temporalContext: GPUTemporalContext;
  readonly output: Readonly<GPUSyntheticRoadSceneOutput>;
  readonly estimatedCommandNodeCount = MAXIMUM_COMMAND_NODE_COUNT;

  private readonly columns: number;
  private readonly rows: number;
  private readonly stepsPerTrack: number;
  private readonly trackIds: GraphDataView<'uint32'>;
  private readonly parameters: GraphDataView<'uint32'>;
  private readonly boundViews: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUSyntheticRoadSceneProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'columns',
      'rows',
      'stepsPerTrack',
      'trackIds',
      'parameters',
      'spatialContext',
      'output'
    ]);
    const id = props.id ?? SYNTHETIC_ROAD_SCENE_ID;
    this.id = id;
    this.columns = props.columns;
    this.rows = props.rows;
    this.stepsPerTrack = props.stepsPerTrack;
    this.trackIds = props.trackIds;
    this.parameters = props.parameters;
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    this.temporalContext = Object.freeze(
      resolveGPUTemporalContext(id, {
        unit: 'second',
        epoch: 0n,
        encoding: 'float32-relative',
        axis: Object.freeze({kind: 'irregular'})
      })
    );
    const identity = {id, contributor: OPERATION};
    validateSinglePackedView(this.trackIds, ['uint32'], identity, 'trackIds');
    const shape = getGPUSyntheticRoadSceneShape(
      this.columns,
      this.rows,
      this.trackIds.length,
      this.stepsPerTrack,
      id
    );
    this.shape = shape;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateRequirement(
      id,
      typeof props.output === 'object' && props.output !== null,
      'output must provide all scene destinations'
    );
    const outputFields = captureConstructionFields(props.output, [
      'topology',
      'positions',
      'cleanPositions',
      'timestamps',
      'trackOffsets',
      'odPairs',
      'demand',
      'traversedEdges',
      'edgeVolumes',
      'status'
    ]);
    validateRequirement(
      id,
      typeof outputFields.topology === 'object' && outputFields.topology !== null,
      'output.topology must provide CSR views'
    );
    validateRequirement(
      id,
      typeof outputFields.traversedEdges === 'object' && outputFields.traversedEdges !== null,
      'output.traversedEdges must provide edges and counts'
    );
    validateRequirement(
      id,
      typeof outputFields.status === 'object' && outputFields.status !== null,
      'output.status must provide the one-row complete view'
    );
    const output = Object.freeze({
      ...outputFields,
      topology: captureConstructionFields(outputFields.topology, [
        'offsets',
        'neighbors',
        'weights',
        'nodePositions'
      ]),
      demand:
        outputFields.demand &&
        captureConstructionFields(outputFields.demand, [
          'originNodes',
          'origins',
          'destinations',
          'flows'
        ]),
      traversedEdges: captureConstructionFields(outputFields.traversedEdges, ['edges', 'counts']),
      status: captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS)
    });
    this.output = output;
    const {nodeCount, edgeCount, trackCount, traversedEdgeCount, pointCount} = shape;
    const expectedViews = [
      ['parameters', this.parameters, 'uint32', GPU_SYNTHETIC_ROAD_SCENE_PARAMETER_LENGTH],
      ['output.topology.offsets', output.topology.offsets, 'uint32', nodeCount + 1],
      ['output.topology.neighbors', output.topology.neighbors, 'uint32', edgeCount],
      ['output.topology.weights', output.topology.weights, 'float32', edgeCount],
      ['output.topology.nodePositions', output.topology.nodePositions, 'float32x2', nodeCount],
      ['output.positions', output.positions, 'float32x2', pointCount],
      ['output.cleanPositions', output.cleanPositions, 'float32x2', pointCount],
      ['output.timestamps', output.timestamps, 'float32', pointCount],
      ['output.trackOffsets', output.trackOffsets, 'uint32', trackCount + 1],
      ['output.odPairs', output.odPairs, 'uint32x2', trackCount],
      ...(output.demand
        ? ([
            ['output.demand.originNodes', output.demand.originNodes, 'uint32', nodeCount],
            ['output.demand.origins', output.demand.origins, 'uint32', trackCount],
            ['output.demand.destinations', output.demand.destinations, 'uint32', trackCount],
            ['output.demand.flows', output.demand.flows, 'float32', trackCount]
          ] as const)
        : []),
      ['output.traversedEdges.edges', output.traversedEdges.edges, 'uint32', traversedEdgeCount],
      ['output.traversedEdges.counts', output.traversedEdges.counts, 'uint32', trackCount],
      ['output.edgeVolumes', output.edgeVolumes, 'uint32', edgeCount],
      ['output.status.complete', output.status.complete, 'uint32', 1]
    ] as const;
    const boundViews: Record<string, GraphDataView> = {trackIds: this.trackIds};
    const backingStorage = new Map([[getNetworkPhysicalBuffer(this.trackIds), 'trackIds']]);
    for (const [name, view, format, length] of expectedViews) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(identity, name, view, length);
      const buffer = getNetworkPhysicalBuffer(view);
      const previous = backingStorage.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use storage distinct from ${previous}`
      );
      backingStorage.set(buffer, name);
      boundViews[name] = view;
    }
    this.boundViews = Object.freeze(boundViews);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output, parameters, trackIds, stepsPerTrack, shape} = this;
    const {nodeCount, edgeCount, trackCount, pointCount} = shape;
    const {topology, traversedEdges, demand} = output;
    const {offsets, neighbors, weights, nodePositions} = topology;
    const storageBufferLimit = graph.device.limits.maxStorageBuffersPerShaderStage;
    validateRequirement(
      id,
      storageBufferLimit >= MINIMUM_STORAGE_BUFFERS_PER_SHADER_STAGE,
      `device.limits.maxStorageBuffersPerShaderStage must be at least ${MINIMUM_STORAGE_BUFFERS_PER_SHADER_STAGE}; received ${storageBufferLimit}`
    );
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'node degree scratch',
      (nodeCount + 1) * Uint32Array.BYTES_PER_ELEMENT,
      'reduce columns or rows'
    );
    const degrees = createContributorTransientView(
      graph,
      `${id}-internal-degrees`,
      'uint32',
      nodeCount + 1
    );
    const volumeLoss = createContributorTransientView(
      graph,
      `${id}-internal-volume-loss`,
      'uint32',
      1
    );
    const scan = new GPUScan({
      id: `${id}-internal-scan`,
      input: degrees,
      output: offsets,
      mode: 'exclusive'
    });
    const volumes = new GPUMapMatchedEdgeVolumes({
      id: `${id}-internal-volumes`,
      trackCount,
      traversedEdgeCapacity: stepsPerTrack,
      edgeCount,
      traversedEdges: {...traversedEdges, completeness: 'known-complete'},
      output: {edgeVolumes: output.edgeVolumes, status: {candidateOverflow: volumeLoss}}
    });
    const kernel = (
      variant: string,
      invocationCount: number,
      declarations: string,
      body: string,
      bindings: readonly WGSLKernelBinding[],
      constants?: Readonly<Record<string, number>>
    ) =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${variant}`,
        operation: OPERATION,
        variant,
        invocationCount,
        declarations,
        body,
        bindings,
        constants
      });
    const read = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view);
    const write = (name: string, view: GraphDataView) =>
      getWGSLKernelBinding(name, view, 'read_write');
    const gridConstants = {COLUMN_COUNT: this.columns, ROW_COUNT: this.rows};
    return [
      kernel(
        'degrees',
        nodeCount + 1,
        ROAD_SCENE_NEIGHBORS_WGSL + '\noverride NODE_COUNT: u32;\n',
        ROAD_SCENE_DEGREE_BODY_WGSL,
        [read('parameters', parameters), write('degrees', degrees)],
        {...gridConstants, NODE_COUNT: nodeCount}
      ),
      ...scan.getCommandNodes(graph),
      kernel(
        'edges',
        nodeCount,
        ROAD_SCENE_EDGES_WGSL,
        ROAD_SCENE_EDGES_BODY_WGSL,
        [
          read('parameters', parameters),
          read('offsets', offsets),
          write('neighbors', neighbors),
          write('weights', weights),
          write('nodePositions', nodePositions)
        ],
        gridConstants
      ),
      kernel(
        'walks',
        trackCount,
        ROAD_SCENE_WALK_WGSL,
        ROAD_SCENE_WALK_BODY_WGSL,
        [
          read('parameters', parameters),
          read('trackIds', trackIds),
          read('offsets', offsets),
          read('neighbors', neighbors),
          write('edgeRows', traversedEdges.edges),
          write('counts', traversedEdges.counts),
          write('odPairs', output.odPairs),
          write('trackOffsets', output.trackOffsets)
        ],
        {TRACK_COUNT: trackCount, NODE_COUNT: nodeCount, STEPS_PER_TRACK: stepsPerTrack}
      ),
      kernel(
        'observations',
        pointCount,
        ROAD_SCENE_OBSERVATIONS_WGSL,
        ROAD_SCENE_OBSERVATIONS_BODY_WGSL,
        [
          read('parameters', parameters),
          read('trackIds', trackIds),
          read('neighbors', neighbors),
          read('edgeRows', traversedEdges.edges),
          read('odPairs', output.odPairs),
          write('positions', output.positions),
          write('cleanPositions', output.cleanPositions),
          write('timestamps', output.timestamps)
        ],
        {COLUMN_COUNT: this.columns, STEPS_PER_TRACK: stepsPerTrack}
      ),
      ...(demand
        ? [
            kernel(
              'assignment-origin-nodes',
              nodeCount,
              '',
              'originNodes[originNodesOffset + index] = index;',
              [write('originNodes', demand.originNodes)]
            ),
            kernel(
              'assignment-demand',
              trackCount,
              '',
              `origins[originsOffset + index] = odPairs[odPairsOffset + 2u * index];
destinations[destinationsOffset + index] = odPairs[odPairsOffset + 2u * index + 1u];
flows[flowsOffset + index] = 1.0;`,
              [
                read('odPairs', output.odPairs),
                write('origins', demand.origins),
                write('destinations', demand.destinations),
                write('flows', demand.flows)
              ]
            )
          ]
        : []),
      ...volumes.getCommandNodes(graph),
      kernel(
        'complete',
        1,
        ROAD_SCENE_PARAMETER_WGSL,
        `complete[completeOffset] = u32(
          hasValidRoadParameters() && isFiniteValue(timestamps[timestampsOffset]) &&
          volumeLoss[volumeLossOffset] == 0u
        );`,
        [
          read('parameters', parameters),
          read('timestamps', output.timestamps),
          read('volumeLoss', volumeLoss),
          write('complete', output.status.complete)
        ]
      )
    ];
  }
}
