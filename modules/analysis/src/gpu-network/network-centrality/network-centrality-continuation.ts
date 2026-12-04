// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPUCommandGraph,
  GPUIterationBatch,
  setGPUComputeDispatchWorkgroups,
  type GPUCommandNode,
  type GPUIterationBatchProps,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPUParameterBuffer,
  importGraphBuffer,
  validateCapacity,
  validateRequirement,
  validateGPUStorageBindingByteLength,
  validateCommandNodeBudget
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getCoreDefaultBuffer} from '../../analysis-core/contracts/network-topology';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createReachabilityInitializeNode,
  createReachabilitySeedNode,
  createReachabilityRelaxNode
} from '../network-reachability/network-reachability-passes';
import {
  getFrontierPhaseLayout,
  FRONTIER_CONTROL_PARAMETER_0,
  FRONTIER_DISPATCH_SLOT_WORDS,
  FRONTIER_PHASE_HEADER_WORDS,
  FRONTIER_SLOT_ROUND,
  FRONTIER_WORKGROUP_SIZE,
  getFrontierDispatchSlotByteOffset,
  type FrontierState,
  type FrontierPhase
} from '../network-reachability/network-frontier';
import {
  createCentralityPackNode,
  createCentralityExpandSeedsNode,
  createCentralityResetNode,
  createCentralitySigmaInitializeNode,
  createCentralitySigmaRoundNode,
  createCentralityDeltaInitializeNode,
  createCentralityDeltaRoundNode,
  createCentralityAccumulateNode,
  createCentralityEdgeAccumulateNode,
  createCentralityClosenessNode,
  getCentralityAdjacencyLayout
} from './network-centrality-passes';
import {
  createNetworkCentralityForComposition,
  validateNetworkCentralityBindings,
  type GPUNetworkCentralityProps
} from './gpu-network-centrality';

/** Reserve a boundary round while retaining the existing 1024-round per-window validation envelope. */
const CENTRALITY_CONTINUATION_MAXIMUM_ROUNDS_PER_STEP = 1023;
/** Total phase rounds use uint32 host metadata; window-local stamps are cleared on every carry. */
const CENTRALITY_CONTINUATION_MAXIMUM_ITERATIONS = 0xfffffffe;
/** Small reusable graphs amortize readbacks without a graph proportional to the hop diameter. */
const CENTRALITY_CONTINUATION_DEFAULT_ROUNDS_PER_STEP = 64;

export type NetworkCentralityContinuationProps = GPUNetworkCentralityProps & {
  /** Rounds per submitted window, 1..1023 (default 64). Independent of total maximumIterations. */
  roundsPerStep?: number;
  /** Requests the iteration pilot. The public runner uses conditioned windows with luma.gl 10.0.0. */
  iterationBatch?: boolean;
};

type CentralityContinuationPhase = 'search' | 'sigma' | 'delta';
type CentralityOwnedResource = {destroy(): void};

function destroyCentralityResources(resources: CentralityOwnedResource[]): unknown[] {
  const failures: unknown[] = [];
  const pending: CentralityOwnedResource[] = [];
  for (const resource of resources.splice(0)) {
    try {
      resource.destroy();
    } catch (error) {
      failures.push(error);
      pending.push(resource);
    }
  }
  resources.push(...pending);
  return failures;
}

function failCentralityConstruction(
  error: unknown,
  resources: CentralityOwnedResource[],
  message: string
): never {
  const failures = destroyCentralityResources(resources);
  if (!failures.length) throw error;
  throw Object.assign(new AggregateError([error, ...failures], message, {cause: error}), {
    retryCleanup() {
      const remainingFailures = destroyCentralityResources(resources);
      if (remainingFailures.length)
        throw new AggregateError(remainingFailures, `${message} (cleanup retry)`);
    }
  });
}

const CENTRALITY_TOPOLOGY_FIELDS = ['offsets', 'neighbors', 'weights', 'nodePositions'] as const;
const CENTRALITY_STATUS_FIELDS = [
  'converged',
  'zeroWeightCycle',
  'iterationLimitReached',
  'approximation'
] as const;

function captureCentralityContinuationProps(input: NetworkCentralityContinuationProps) {
  const props = captureConstructionFields(input, [
    'id',
    'topology',
    'reverseTopology',
    'pivotNodes',
    'costLimit',
    'laneCount',
    'maximumIterations',
    'localIterations',
    'betweennessScale',
    'sampling',
    'output',
    'roundsPerStep',
    'iterationBatch'
  ]);
  const id = props.id ?? 'network-centrality-continuation';
  const output = captureConstructionFields(props.output, [
    'betweenness',
    'edgeBetweenness',
    'closeness',
    'harmonicCloseness',
    'reachedCounts',
    'status'
  ]);
  const status =
    output.status && captureWritableStatusFields(id, output.status, CENTRALITY_STATUS_FIELDS);
  const topology = captureConstructionFields(props.topology, CENTRALITY_TOPOLOGY_FIELDS);
  return {
    ...props,
    id,
    topology,
    reverseTopology:
      props.reverseTopology === props.topology
        ? topology
        : props.reverseTopology &&
          captureConstructionFields(props.reverseTopology, CENTRALITY_TOPOLOGY_FIELDS),
    output: {
      ...output,
      status
    }
  };
}

/** Host round loop shared by the real runner and the long-path CPU oracle spec. @internal */
export async function runCentralityContinuationPhases(props: {
  maximumIterations: number;
  roundsPerStep: number;
  hasBetweenness: boolean;
  initialize: (phase: CentralityContinuationPhase) => void;
  execute: (
    phase: CentralityContinuationPhase,
    roundCount: number,
    carry: boolean
  ) => Promise<number>;
}): Promise<readonly boolean[]> {
  const completed: boolean[] = [];
  for (const phase of ['search', 'sigma', 'delta'] as const) {
    if (phase !== 'search' && !props.hasBetweenness) {
      completed.push(true);
      continue;
    }
    props.initialize(phase);
    let done = false;
    for (let round = 0; round < props.maximumIterations; round += props.roundsPerStep) {
      const count = await props.execute(
        phase,
        Math.min(props.roundsPerStep, props.maximumIterations - round),
        round !== 0
      );
      if (count === 0) {
        done = true;
        break;
      }
    }
    completed.push(done);
  }
  return completed;
}

/**
 * Builds bounded graphs and persistent frontier storage. Kept separate for recording-device
 * tests; hosts use createNetworkCentralityContinuation. No graph or buffer is declared until
 * the complete external-view and derived-binding preflight succeeds. @internal
 */
export function createCentralityContinuationGraphs(
  originalGraph: GPUCommandGraph,
  inputProps: NetworkCentralityContinuationProps,
  enableIterationPilot = false
) {
  const captured = captureCentralityContinuationProps(inputProps);
  const {id} = captured;
  const roundsPerStep = captured.roundsPerStep ?? CENTRALITY_CONTINUATION_DEFAULT_ROUNDS_PER_STEP;
  validateCapacity(
    id,
    'roundsPerStep',
    roundsPerStep,
    1,
    CENTRALITY_CONTINUATION_MAXIMUM_ROUNDS_PER_STEP
  );
  const nodeCount = captured.topology.offsets.length - 1;
  const maximumIterations = captured.maximumIterations ?? nodeCount;
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    1,
    CENTRALITY_CONTINUATION_MAXIMUM_ITERATIONS
  );
  validateRequirement(
    id,
    captured.laneCount === undefined || captured.laneCount === captured.pivotNodes.length,
    'laneCount must equal pivotNodes.length (one persistent batch)'
  );
  const laneCount = captured.pivotNodes.length;
  const expandedNodeCount = nodeCount * laneCount;
  const phase: FrontierPhase = {
    maximumIterations: roundsPerStep + 1,
    stampBase: 0,
    controlWordOffset: 0,
    dispatchSlotOffset: 0
  };
  const phaseLayout = getFrontierPhaseLayout(phase.maximumIterations);
  const device = originalGraph.device;
  const hasBetweenness = Boolean(captured.output.betweenness || captured.output.edgeBetweenness);
  validateRequirement(
    id,
    captured.iterationBatch === undefined || typeof captured.iterationBatch === 'boolean',
    'iterationBatch must be a boolean'
  );
  const batchDependencies =
    enableIterationPilot &&
    captured.iterationBatch === true &&
    hasBetweenness &&
    expandedNodeCount <= FRONTIER_WORKGROUP_SIZE;
  const validator = createNetworkCentralityForComposition({
    ...captured,
    laneCount,
    maximumIterations: phase.maximumIterations
  });
  validateNetworkCentralityBindings(originalGraph, validator);
  const props = validator.props;
  const externalViews = [
    props.pivotNodes,
    props.costLimit,
    props.topology.offsets,
    props.topology.neighbors,
    props.topology.weights,
    props.reverseTopology!.offsets,
    props.reverseTopology!.neighbors,
    props.reverseTopology!.weights,
    props.output.betweenness,
    props.output.edgeBetweenness,
    props.output.closeness,
    props.output.harmonicCloseness,
    props.output.reachedCounts,
    ...Object.values(props.output.status ?? {})
  ];
  for (const view of externalViews)
    if (view)
      validateRequirement(
        id,
        Boolean(view.buffer.defaultBuffer),
        'continuation inputs and outputs must use caller-owned imported buffers'
      );
  const externalPortNames = [
    'pivotNodes',
    'costLimit',
    'topology.offsets',
    'topology.neighbors',
    'topology.weights',
    'reverseTopology.offsets',
    'reverseTopology.neighbors',
    'reverseTopology.weights',
    'output.betweenness',
    'output.edgeBetweenness',
    'output.closeness',
    'output.harmonicCloseness',
    'output.reachedCounts',
    ...Object.keys(props.output.status ?? {}).map(name => `output.status.${name}`)
  ];
  const logicalCapacities = new Map<
    NonNullable<GraphDataView['buffer']['defaultBuffer']>,
    number
  >();
  for (const view of externalViews)
    if (view?.buffer.defaultBuffer) {
      const identity = view.buffer.defaultBuffer;
      logicalCapacities.set(
        identity,
        Math.max(logicalCapacities.get(identity) ?? 0, view.buffer.byteLength)
      );
    }
  const physicalImports = new Map<Buffer, NonNullable<GraphDataView['buffer']['defaultBuffer']>>();
  for (const [port, view] of externalViews.entries())
    if (view?.buffer.defaultBuffer) {
      const imported = view.buffer.defaultBuffer;
      const physical = getCoreDefaultBuffer(imported);
      const prior = physicalImports.get(physical);
      validateRequirement(
        id,
        !prior || prior === imported,
        `external port ${externalPortNames[port]} aliases a different imported wrapper; rebuild using the same buffer identity for all aliased ports`
      );
      physicalImports.set(physical, imported);
    }
  const adjacencyLayout = getCentralityAdjacencyLayout(
    nodeCount,
    props.topology.neighbors.length,
    props.reverseTopology!.neighbors.length
  );
  const lengths = {
    queues: 2 * expandedNodeCount,
    queuedRound: expandedNodeCount,
    control: phaseLayout.controlWordCount,
    dispatchEven: phaseLayout.dispatchSlotCount * FRONTIER_DISPATCH_SLOT_WORDS,
    dispatchOdd: phaseLayout.dispatchSlotCount * FRONTIER_DISPATCH_SLOT_WORDS,
    costs: expandedNodeCount,
    seeds: laneCount,
    adjacency: hasBetweenness ? adjacencyLayout.wordCount : 1,
    scratch: hasBetweenness ? 3 * expandedNodeCount : 1,
    exponents: hasBetweenness ? expandedNodeCount : 1,
    signal: 3,
    batchInfo: 1,
    partialNodes: props.output.betweenness ? nodeCount : 1,
    partialEdges: props.output.edgeBetweenness ? props.topology.neighbors.length : 1
  };
  for (const [name, count] of Object.entries(lengths))
    validateGPUStorageBindingByteLength(
      device,
      id,
      name,
      Math.max(count, 1) * 4,
      'reduce laneCount, edges or roundsPerStep'
    );
  // A conditioned window has a guard and round per slot plus a boundary snapshot.
  // GPUIterationBatch wraps each direct round and acknowledgement in a gate and adds two copies.
  // Own both exact sizes for each phase so even the short window uses upstream's cached graph.
  const conditionedWindowNodes = 2 * roundsPerStep + 1;
  const remainder = maximumIterations % roundsPerStep;
  const iterationWindowLengths = [
    ...(maximumIterations >= roundsPerStep ? [roundsPerStep] : []),
    ...(remainder ? [remainder] : [])
  ];
  const dependencyWindowNodes = batchDependencies
    ? iterationWindowLengths.reduce((count, length) => count + 4 * length + 2, 0)
    : conditionedWindowNodes;
  const betweennessOutputCount =
    Number(Boolean(props.output.betweenness)) + Number(Boolean(props.output.edgeBetweenness));
  const hasCloseness = Boolean(
    props.output.closeness || props.output.harmonicCloseness || props.output.reachedCounts
  );
  const estimatedCommandNodeCount =
    conditionedWindowNodes +
    2 * Number(hasBetweenness) * dependencyWindowNodes +
    3 +
    Number(hasBetweenness) +
    4 * Number(hasBetweenness) +
    2 * Number(batchDependencies) +
    2 +
    2 * Number(hasCloseness) +
    3 * betweennessOutputCount +
    Object.values(props.output.status ?? {}).filter(view => view !== undefined).length;
  validateCommandNodeBudget(id, estimatedCommandNodeCount);
  validateGPUStorageBindingByteLength(
    device,
    id,
    'parameters',
    5 * Uint32Array.BYTES_PER_ELEMENT,
    'use a device supporting five parameter words'
  );
  // Keep the most recently allocated resource first in the cleanup order.
  const resources: CentralityOwnedResource[] = [];
  try {
    const buffers = {} as Record<keyof typeof lengths, Buffer>;
    for (const [name, count] of Object.entries(lengths)) {
      const buffer = device.createBuffer({
        id: `${id}-${name}`,
        byteLength: Math.max(count, 1) * 4,
        usage:
          Buffer.STORAGE |
          Buffer.COPY_SRC |
          Buffer.COPY_DST |
          (name === 'dispatchEven' || name === 'dispatchOdd' ? Buffer.INDIRECT : 0)
      });
      resources.unshift(buffer);
      buffers[name as keyof typeof lengths] = buffer;
    }
    // [window rounds, search complete, sigma complete, delta complete, reset totals]
    const parameters = new GPUParameterBuffer(device, {
      id: `${id}-parameters`,
      format: 'uint32',
      length: 5
    });
    resources.unshift(parameters);
    const continuation = batchDependencies
      ? device.createBuffer({
          id: `${id}-iteration-active`,
          byteLength: Uint32Array.BYTES_PER_ELEMENT,
          usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
        })
      : undefined;
    if (continuation) resources.unshift(continuation);
    const iterationBatches: Partial<
      Record<CentralityContinuationPhase, ReadonlyMap<number, GPUIterationBatch>>
    > = {};
    const graphs: Record<string, GPUCommandGraph> = {};
    const buildGraph = (
      name: string,
      build: (
        graph: GPUCommandGraph,
        views: ReturnType<typeof createViews>
      ) => readonly GPUCommandNode[]
    ) => {
      const graph = new GPUCommandGraph(device, {id: `${id}-${name}`});
      const views = createViews(graph);
      for (const node of build(graph, views)) graph.add(node);
      graphs[name] = graph;
    };
    function createViews(graph: GPUCommandGraph) {
      // Distinct caller handles may describe disjoint fields of one packed physical buffer.
      // Import that buffer once so luma.gl can track hazards across every rebound field.
      const imported = new Map<
        NonNullable<GraphDataView['buffer']['defaultBuffer']>,
        GraphDataView['buffer']
      >();
      const rebind = <Format extends 'uint32' | 'float32'>(
        view: GraphDataView<Format>
      ): GraphDataView<Format> => {
        const buffer = view.buffer.defaultBuffer!;
        let handle = imported.get(buffer);
        if (!handle) {
          handle = graph.importBuffer(
            {
              id: `${id}-external-${imported.size}`,
              byteLength: logicalCapacities.get(buffer)!,
              usage: getCoreDefaultBuffer(buffer).usage
            },
            buffer
          );
          imported.set(buffer, handle);
        }
        return graph.createDataView(handle, {
          format: view.format,
          length: view.length,
          byteOffset: view.byteOffset
        });
      };
      const word = (name: keyof typeof lengths) =>
        importGraphBuffer(graph, `${id}-${name}`, buffers[name], 'uint32', lengths[name]);
      const float = (name: keyof typeof lengths) =>
        importGraphBuffer(graph, `${id}-${name}`, buffers[name], 'float32', lengths[name]);
      const state: FrontierState = {
        nodeCount: expandedNodeCount,
        queues: word('queues'),
        queuedRound: word('queuedRound'),
        control: word('control'),
        dispatchEven: word('dispatchEven'),
        dispatchOdd: word('dispatchOdd')
      };
      const costs = float('costs');
      return {
        state,
        costs,
        parameters: parameters.importToGraph(graph),
        signal: word('signal'),
        seeds: word('seeds'),
        adjacency: word('adjacency'),
        scratch: word('scratch'),
        exponents: word('exponents'),
        batchInfo: word('batchInfo'),
        partialNodes: float('partialNodes'),
        partialEdges: float('partialEdges'),
        pivots: rebind(props.pivotNodes),
        costLimit: props.costLimit ? rebind(props.costLimit) : undefined,
        topology: {
          offsets: rebind(props.topology.offsets),
          neighbors: rebind(props.topology.neighbors),
          weights: rebind(props.topology.weights!)
        },
        reverseTopology: {
          offsets: rebind(props.reverseTopology!.offsets),
          neighbors: rebind(props.reverseTopology!.neighbors),
          weights: rebind(props.reverseTopology!.weights!)
        },
        output: {
          betweenness: props.output.betweenness ? rebind(props.output.betweenness) : undefined,
          edgeBetweenness: props.output.edgeBetweenness
            ? rebind(props.output.edgeBetweenness)
            : undefined,
          closeness: props.output.closeness ? rebind(props.output.closeness) : undefined,
          harmonicCloseness: props.output.harmonicCloseness
            ? rebind(props.output.harmonicCloseness)
            : undefined,
          reachedCounts: props.output.reachedCounts
            ? rebind(props.output.reachedCounts)
            : undefined,
          status: Object.fromEntries(
            Object.entries(props.output.status ?? {})
              .filter((entry): entry is [string, GraphDataView<'uint32'>] => entry[1] !== undefined)
              .map(([name, view]) => [name, rebind(view)])
          )
        }
      };
    }
    const phaseProps = (views: ReturnType<typeof createViews>) => ({
      layout: adjacencyLayout,
      expandedNodeCount,
      state: views.state,
      phase,
      adjacency: views.adjacency,
      costs: views.costs,
      scratch: views.scratch,
      exponents: views.exponents
    });
    const reset = (graph: GPUCommandGraph, views: ReturnType<typeof createViews>) =>
      createCentralityResetNode(graph, {
        id: `${id}-reset-frontier`,
        state: views.state,
        sigmaPhase: phase,
        deltaPhase: phase
      });
    const getDispatchSlot = (graph: GPUCommandGraph, state: FrontierState, round: number) => {
      const dispatch = round % 2 === 0 ? state.dispatchEven : state.dispatchOdd;
      return graph.createDataView(dispatch.buffer, {
        format: 'uint32',
        length: FRONTIER_DISPATCH_SLOT_WORDS,
        byteOffset: getFrontierDispatchSlotByteOffset(phase, round)
      });
    };
    const acknowledgeIteration = (
      graph: GPUCommandGraph,
      views: ReturnType<typeof createViews>,
      continuationWord: GraphDataView<'uint32'>,
      boundary: number
    ) =>
      setGPUComputeDispatchWorkgroups(
        createWGSLKernelNode(graph, {
          id: `${id}-acknowledge-${boundary}`,
          operation: 'NetworkCentralityContinuation',
          variant: 'acknowledge-iteration',
          invocationCount: 1,
          bindings: [
            {name: 'control', view: views.state.control, type: 'u32', access: 'read'},
            {
              name: 'boundarySlot',
              view: getDispatchSlot(graph, views.state, boundary),
              type: 'u32',
              access: 'read'
            },
            {name: 'signal', view: views.signal, type: 'u32', access: 'read_write'},
            {name: 'continuationWord', view: continuationWord, type: 'u32', access: 'read_write'}
          ],
          body: `let boundary = boundarySlot[boundarySlotOffset + ${FRONTIER_SLOT_ROUND}u];
  let count = control[controlOffset + ${FRONTIER_PHASE_HEADER_WORDS}u + boundary];
  signal[signalOffset] = count;
  signal[signalOffset + 1u] = control[controlOffset + ${FRONTIER_CONTROL_PARAMETER_0}u];
  signal[signalOffset + 2u] = boundary & 1u;
  continuationWord[continuationWordOffset] = count;`
        }),
        [1, 1, 1]
      );
    buildGraph('initialize-search', (graph, views) => [
      ...(hasBetweenness
        ? [
            createCentralityPackNode(graph, {
              id: `${id}-pack`,
              layout: adjacencyLayout,
              forward: views.topology,
              reverse: views.reverseTopology,
              adjacency: views.adjacency
            })
          ]
        : []),
      createCentralityExpandSeedsNode(graph, {
        id: `${id}-seeds`,
        nodeCount,
        laneCount,
        batchCount: 1,
        seedStride: laneCount,
        pivotNodes: views.pivots,
        expandedSeeds: views.seeds
      }),
      createReachabilityInitializeNode(graph, {
        id: `${id}-initialize`,
        nodeCount: expandedNodeCount,
        state: views.state,
        phase,
        costs: views.costs,
        costLimit: views.costLimit
      }),
      createReachabilitySeedNode(graph, {
        id: `${id}-seed-frontier`,
        nodeCount: expandedNodeCount,
        state: views.state,
        phase,
        costs: views.costs,
        sources: views.seeds,
        hasCostLimit: Boolean(props.costLimit)
      })
    ]);
    if (hasBetweenness) {
      for (const name of ['sigma', 'delta'] as const) {
        buildGraph(`initialize-${name}`, (graph, views) => {
          const initialize =
            name === 'sigma'
              ? createCentralitySigmaInitializeNode
              : createCentralityDeltaInitializeNode;
          const nodes = [
            reset(graph, views),
            initialize(graph, {id: `${id}-${name}-initialize`, ...phaseProps(views)})
          ];
          if (continuation) {
            const continuationWord = importGraphBuffer(
              graph,
              `${id}-iteration-active`,
              continuation,
              'uint32'
            );
            nodes.push(acknowledgeIteration(graph, views, continuationWord, 0));
          }
          return nodes;
        });
      }
    }
    for (const name of [
      'search',
      ...(hasBetweenness ? (['sigma', 'delta'] as const) : [])
    ] as CentralityContinuationPhase[]) {
      if (continuation && name !== 'search') {
        const createRound =
          name === 'sigma' ? createCentralitySigmaRoundNode : createCentralityDeltaRoundNode;
        const viewsByGraph = new WeakMap<GPUCommandGraph, ReturnType<typeof createViews>>();
        const createIteration: GPUIterationBatchProps['createIteration'] = ({
          graph,
          active: continuationWord,
          index: round
        }) => {
          let views = viewsByGraph.get(graph);
          if (!views) {
            views = createViews(graph);
            viewsByGraph.set(graph, views);
          }
          const frontierRound = createRound(graph, {
            id: `${id}-${name}-${round}`,
            ...phaseProps(views),
            round,
            localIterations: 1
          });
          // A stamped queue contains at most one entry per expanded node. On this route its
          // nonempty dispatch is exactly (1, 1, 1); the batch scalar supplies the empty case.
          // Keep the same kernel, CSR and queue writes, including the slot for the next round.
          const directRound = setGPUComputeDispatchWorkgroups(
            {
              ...frontierRound,
              condition: undefined,
              resources: frontierRound.resources?.filter(resource => resource.usage !== 'indirect')
            },
            [1, 1, 1]
          );
          return [directRound, acknowledgeIteration(graph, views, continuationWord, round + 1)];
        };
        const windows = new Map<number, GPUIterationBatch>();
        for (const length of iterationWindowLengths) {
          const batch = new GPUIterationBatch<void>(device, {
            id: `${id}-${name}-iteration-${length}`,
            active: continuation,
            iterationsPerBatch: length,
            createIteration
          });
          windows.set(length, batch);
          resources.unshift(batch);
        }
        iterationBatches[name] = windows;
        continue;
      }
      buildGraph(name, (graph, views) => {
        const nodes: GPUCommandNode[] = [];
        for (let round = 0; round < roundsPerStep; round++) {
          const slot = getDispatchSlot(graph, views.state, round);
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-guard-${round}`,
              operation: 'NetworkCentralityContinuation',
              variant: 'guard',
              invocationCount: 1,
              bindings: [
                {name: 'dispatchSlot', view: slot, type: 'u32', access: 'read_write'},
                {name: 'parameters', view: views.parameters, type: 'u32', access: 'read'}
              ],
              body: 'if (dispatchSlot[dispatchSlotOffset + 3u] >= parameters[parametersOffset]) { dispatchSlot[dispatchSlotOffset] = 0u; }'
            })
          );
          nodes.push(
            name === 'search'
              ? createReachabilityRelaxNode(graph, {
                  id: `${id}-search-${round}`,
                  nodeCount: expandedNodeCount,
                  state: views.state,
                  phase,
                  round,
                  localIterations: validator.localIterations,
                  csr: views.topology,
                  hasCostLimit: Boolean(props.costLimit),
                  costs: views.costs,
                  laneNodeCount: nodeCount
                })
              : (name === 'sigma'
                  ? createCentralitySigmaRoundNode
                  : createCentralityDeltaRoundNode)(graph, {
                  id: `${id}-${name}-${round}`,
                  ...phaseProps(views),
                  round,
                  localIterations: 1
                })
          );
        }
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-snapshot`,
            operation: 'NetworkCentralityContinuation',
            variant: 'snapshot',
            invocationCount: 1,
            bindings: [
              {name: 'control', view: views.state.control, type: 'u32', access: 'read'},
              {name: 'parameters', view: views.parameters, type: 'u32', access: 'read'},
              {name: 'signal', view: views.signal, type: 'u32', access: 'read_write'}
            ],
            body: `let boundary = parameters[parametersOffset];
  signal[signalOffset] = control[controlOffset + 4u + boundary];
  signal[signalOffset + 1u] = control[controlOffset + 2u];
  signal[signalOffset + 2u] = boundary & 1u;`
          })
        );
        return nodes;
      });
    }
    buildGraph('carry', (graph, views) => [
      reset(graph, views),
      createWGSLKernelNode(graph, {
        id: `${id}-carry`,
        operation: 'NetworkCentralityContinuation',
        variant: 'carry',
        invocationCount: expandedNodeCount,
        bindings: [
          {name: 'queues', view: views.state.queues, type: 'u32', access: 'read_write'},
          {name: 'control', view: views.state.control, type: 'u32', access: 'read_write'},
          {name: 'dispatchEven', view: views.state.dispatchEven, type: 'u32', access: 'read_write'},
          {name: 'signal', view: views.signal, type: 'u32', access: 'read'}
        ],
        declarations: `const NODE_COUNT: u32 = ${expandedNodeCount}u;`,
        body: `let count = signal[signalOffset];
  if (index < count && signal[signalOffset + 2u] != 0u) { queues[queuesOffset + index] = queues[queuesOffset + NODE_COUNT + index]; }
  if (index == 0u) {
    control[controlOffset + 4u] = count;
    control[controlOffset + 2u] = signal[signalOffset + 1u];
    dispatchEven[dispatchEvenOffset] = min((count + 255u) / 256u, ${device.limits.maxComputeWorkgroupsPerDimension}u);
  }`
      })
    ]);
    buildGraph('publish', (graph, views) => {
      const nodes: GPUCommandNode[] = [];
      if (props.output.closeness || props.output.harmonicCloseness || props.output.reachedCounts)
        nodes.push(
          createFillNode(graph, {
            id: `${id}-batch-info`,
            operation: 'NetworkCentralityContinuation',
            view: views.batchInfo,
            type: 'u32',
            value: '0u'
          }),
          createCentralityClosenessNode(graph, {
            id: `${id}-closeness`,
            nodeCount,
            laneCount,
            rowCount: laneCount,
            costs: views.costs,
            batchInfo: views.batchInfo,
            closeness: views.output.closeness,
            harmonicCloseness: views.output.harmonicCloseness,
            reachedCounts: views.output.reachedCounts
          })
        );
      for (const [name, destination, partial] of [
        ['nodes', views.output.betweenness, views.partialNodes],
        ['edges', views.output.edgeBetweenness, views.partialEdges]
      ] as const)
        if (destination) {
          nodes.push(
            createFillNode(graph, {
              id: `${id}-zero-${name}`,
              operation: 'NetworkCentralityContinuation',
              view: partial,
              type: 'f32',
              value: '0.0'
            })
          );
          nodes.push(
            name === 'nodes'
              ? createCentralityAccumulateNode(graph, {
                  id: `${id}-accumulate-nodes`,
                  nodeCount,
                  laneCount,
                  expandedNodeCount,
                  betweennessScale: validator.betweennessScale,
                  scratch: views.scratch,
                  seeds: views.seeds,
                  betweenness: partial
                })
              : createCentralityEdgeAccumulateNode(graph, {
                  id: `${id}-accumulate-edges`,
                  layout: adjacencyLayout,
                  expandedNodeCount,
                  laneCount,
                  betweennessScale: validator.betweennessScale,
                  adjacency: views.adjacency,
                  scratch: views.scratch,
                  exponents: views.exponents,
                  costs: views.costs,
                  edgeBetweenness: partial
                })
          );
          nodes.push(
            createWGSLKernelNode(graph, {
              id: `${id}-merge-${name}`,
              operation: 'NetworkCentralityContinuation',
              variant: 'sum',
              invocationCount: destination.length,
              bindings: [
                {name: 'partialValues', view: partial, type: 'f32', access: 'read'},
                {name: 'totals', view: destination, type: 'f32', access: 'read_write'},
                {name: 'parameters', view: views.parameters, type: 'u32', access: 'read'}
              ],
              body: `var previous = 0.0;
  if (parameters[parametersOffset + 4u] == 0u) { previous = totals[totalsOffset + index]; }
  totals[totalsOffset + index] = previous + partialValues[partialValuesOffset + index];`
            })
          );
        }
      for (const [name, destination] of Object.entries(views.output.status)) {
        const value =
          name === 'approximation'
            ? props.sampling === 'sampled'
              ? '1u'
              : '0u'
            : name === 'zeroWeightCycle'
              ? 'cycle'
              : name === 'converged'
                ? 'complete * (1u - cycle)'
                : '1u - complete';
        const operation = name === 'converged' ? 'min' : 'max';
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-${name}`,
            operation: 'NetworkCentralityContinuation',
            variant: `status-${name}`,
            invocationCount: 1,
            bindings: [
              {name: 'control', view: views.state.control, type: 'u32', access: 'read'},
              {name: 'parameters', view: views.parameters, type: 'u32', access: 'read'},
              {name: 'result', view: destination, type: 'u32', access: 'read_write'}
            ],
            body: `let complete = parameters[parametersOffset + 1u] * parameters[parametersOffset + 2u] * parameters[parametersOffset + 3u];
  let cycle = ${hasBetweenness ? 'select(0u, 1u, control[controlOffset + 2u] != 0u && parameters[parametersOffset + 2u] != 0u)' : '0u'};
  var previous = ${name === 'converged' ? '1u' : '0u'};
  if (parameters[parametersOffset + 4u] == 0u) { previous = result[resultOffset]; }
  result[resultOffset] = ${operation}(previous, ${value});`
          })
        );
      }
      return nodes;
    });
    return {
      id,
      graphs,
      iterationBatches,
      parameters,
      signal: buffers.signal,
      maximumIterations,
      roundsPerStep,
      hasBetweenness,
      estimatedCommandNodeCount,
      destroy() {
        const failures = destroyCentralityResources(resources);
        if (failures.length) throw new AggregateError(failures, `${id}: schedule cleanup failed`);
      }
    };
  } catch (error) {
    failCentralityConstruction(error, resources, `${id}: schedule construction failed`);
  }
}

/**
 * Creates a host-driven runner for one fixed-capacity pivot batch. All views must be backed by
 * caller-owned imported buffers. Compile once, update pivot contents between completed runBatch
 * calls, and combine with planNetworkCentralitySchedule for arbitrarily many batches. Pad unused
 * lanes with 0xffffffff. Outputs and CSR slots retain GPUNetworkCentrality's layouts/tolerances.
 *
 * maximumIterations bounds each phase per pivot batch across ALL windows (1..4294967294,
 * default nodeCount). roundsPerStep bounds rounds per submitted window (1..1023, default 64),
 * independently of that total. Distances, sigma/exponents, counters, dependencies and frontier
 * queues persist on the GPU. Each window reads one uint32 boundary-queue count. Completed phases
 * stop, and exhausted phases publish incumbent values with iterationLimitReached=1. Zero cycles
 * remain a separate failure. With luma.gl 10.0.0, the public runner uses conditioned windows even
 * when iterationBatch is requested, so it owns the encoder through synchronous encoding failures.
 * reset=true or 1 starts a new run (the default); reset=false or 0 adds totals
 * and merges status: iterationLimitReached stays set through later successful batches until
 * reset. A planner descriptor can be passed directly to runBatch. Per-pivot
 * outputs are overwritten by each batch. Changing topology/pivots mid-batch is unsupported.
 * The runner explicitly submits to the device queue; it is a host scheduler, not a contributor.
 * If construction and cleanup both fail, the thrown AggregateError provides `retryCleanup()`
 * to retry only the failed disposals.
 */
export function createNetworkCentralityContinuation(
  graph: GPUCommandGraph,
  props: NetworkCentralityContinuationProps
) {
  // GPUIterationBatch 10.0.0 does not release the encoder when graph encoding throws before finish.
  return createContinuationRunner(graph, props, false);
}

/** Qualifies upstream dependency batches before the encoder lifetime fix. @internal */
export function createNetworkCentralityIterationBatchPilot(
  graph: GPUCommandGraph,
  props: NetworkCentralityContinuationProps
) {
  return createContinuationRunner(graph, props, true);
}

function createContinuationRunner(
  graph: GPUCommandGraph,
  props: NetworkCentralityContinuationProps,
  enableIterationPilot: boolean
) {
  const schedule = createCentralityContinuationGraphs(graph, props, enableIterationPilot);
  const {id} = schedule;
  const device = graph.device;
  const compiled = new Map<string, ReturnType<GPUCommandGraph['compile']>>();
  try {
    for (const [name, commandGraph] of Object.entries(schedule.graphs))
      compiled.set(name, commandGraph.compile());
  } catch (error) {
    failCentralityConstruction(
      error,
      [...compiled.values(), schedule],
      `${id}: graph compilation failed`
    );
  }
  const resources: CentralityOwnedResource[] = [...compiled.values(), schedule];
  let state: 'idle' | 'running' | 'destroying' | 'destroyed' = 'idle';
  const submit = (name: string) => {
    const encoder = device.createCommandEncoder();
    try {
      compiled.get(name)!.encode(encoder, {parameters: undefined});
      device.submit(encoder.finish());
    } finally {
      encoder.destroy();
    }
  };
  return {
    estimatedCommandNodeCount: schedule.estimatedCommandNodeCount,
    async runBatch(options: {reset?: boolean | 0 | 1} = {}) {
      validateRequirement(id, state === 'idle', 'runner must be idle and not destroyed');
      state = 'running';
      try {
        const reset = Number(Boolean(options.reset ?? true));
        const completed = await runCentralityContinuationPhases({
          ...schedule,
          initialize: phase => submit(`initialize-${phase}`),
          execute: async (phase, roundCount, carry) => {
            const batch = schedule.iterationBatches[phase]?.get(roundCount);
            if (batch) {
              if (carry) submit('carry');
              // Pass one window so carry can rebase its queue and stamps between submissions.
              const {converged} = await batch.run({
                maximumIterations: roundCount,
                parameters: undefined
              });
              return converged ? 0 : 1;
            }
            schedule.parameters.write(Uint32Array.of(roundCount), 0);
            if (carry) submit('carry');
            submit(phase);
            const bytes = await schedule.signal.readAsync(0, 4);
            return new Uint32Array(bytes.buffer, bytes.byteOffset, 1)[0];
          }
        });
        schedule.parameters.write(Uint32Array.of(...completed.map(Number), reset), 1);
        submit('publish');
      } finally {
        state = 'idle';
      }
    },
    destroy() {
      validateRequirement(id, state !== 'running', 'runner must be idle before destroy');
      if (state === 'destroying') return;
      state = 'destroying';
      compiled.clear();
      try {
        const failures = destroyCentralityResources(resources);
        if (failures.length) throw new AggregateError(failures, `${id}: runner cleanup failed`);
      } finally {
        state = 'destroyed';
      }
    }
  };
}
