// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphCompileContext,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphComputeNode as GPUComputeCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  registerCompiledWGSLKernelNodeRecord,
  registerWGSLKernelNodeRecord,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNetworkFlow, GPU_NETWORK_FLOW_WORD} from '../gpu-network-flow';
import {
  getAcceptTransportBody,
  getDualRoundBody,
  getUnsplitSeedBody,
  PACK_TRANSPORT_BODY,
  PUBLISH_BODY,
  PUBLISH_STATUS_BODY,
  PUBLISH_UNSPLIT_BODY,
  SITE_RELAXATION_BODY
} from './capacitated-p-median-kernels';
import {
  CAPACITATED_P_MEDIAN_STATE_WORD_COUNT,
  getCapacitatedPMedianDeclarations
} from './capacitated-p-median-parameters';
import {
  getUnsplitSearchBody,
  getUnsplitSearchDeclarations,
  getUnsplitSearchWordCount,
  NEXT_FACILITY_MASK_WGSL,
  PUBLISH_UNSPLIT_SEARCH_BODY,
  PUBLISH_UNSPLIT_SEARCH_STATUS_BODY,
  UNSPLIT_FEASIBILITY_WGSL
} from './capacitated-p-median-unsplit';
import type {GPUCapacitatedPMedianProps} from './gpu-capacitated-p-median';

const OPERATION = 'GPUCapacitatedPMedian';
const SCALAR_WORKGROUP_SIZE = 2;
const MATRIX_WORKGROUP_SIZE = 32;
const TRANSPORT_DISPATCH_SLOT_COUNT = 3;
const DISPATCH_WORD_COUNT = 3;
const TRANSPORT_DISPATCH_WORDS_PER_ROUND = TRANSPORT_DISPATCH_SLOT_COUNT * DISPATCH_WORD_COUNT;

export function getCapacitatedPMedianScratchLengths(
  demandCount: number,
  facilityCount: number,
  roundCount: number
) {
  const pairCount = demandCount * facilityCount;
  const edgeCount = demandCount + pairCount + facilityCount;
  return {
    state: CAPACITATED_P_MEDIAN_STATE_WORD_COUNT,
    prices: demandCount,
    siteSolutions: facilityCount * (demandCount + 1),
    bestAllocation: pairCount,
    dispatch: 2 * DISPATCH_WORD_COUNT,
    transportDispatch: roundCount * TRANSPORT_DISPATCH_WORDS_PER_ROUND,
    edgePairs: 2 * edgeCount,
    edgeCapacities: edgeCount,
    edgeCosts: edgeCount,
    flowParameters: 3,
    flowAmounts: edgeCount,
    flowCut: demandCount + facilityCount + 2,
    flowSummary: Object.keys(GPU_NETWORK_FLOW_WORD).length,
    exactCost: 2
  };
}

export function createCapacitatedPMedianNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUCapacitatedPMedianProps,
  roundCount: number,
  transportIterationLimit: number,
  unsplitIterationLimit: number | undefined,
  lengths: ReturnType<typeof getCapacitatedPMedianScratchLengths>
): GPUCommandNode<Parameters>[] {
  const {costs, demand, capacities, costsComplete, costLimit, fixedFacilities, output} = props;
  const facilityCount = capacities.length;
  const pairCount = costs.length;
  const fixed = Boolean(fixedFacilities) || props.selectCount === facilityCount;
  const declarations = getCapacitatedPMedianDeclarations(
    demand.length,
    facilityCount,
    props.selectCount
  );

  const state = createTransientView(graph, `${id}-state`, 'uint32', lengths.state);
  const prices = createTransientView(graph, `${id}-prices`, 'uint32', lengths.prices);
  const siteSolutions = createTransientView(
    graph,
    `${id}-site-solutions`,
    'uint32',
    lengths.siteSolutions
  );
  const bestAllocation = createTransientView(
    graph,
    `${id}-best-allocation`,
    'uint32',
    lengths.bestAllocation
  );
  const edgePairs = createTransientView(
    graph,
    `${id}-edge-pairs`,
    'uint32x2',
    lengths.edgePairs / 2
  );
  const edgeCapacities = createTransientView(
    graph,
    `${id}-edge-capacities`,
    'uint32',
    lengths.edgeCapacities
  );
  const edgeCosts = createTransientView(graph, `${id}-edge-costs`, 'uint32', lengths.edgeCosts);
  const flowParameters = createTransientView(
    graph,
    `${id}-flow-parameters`,
    'uint32',
    lengths.flowParameters
  );
  const flowAmounts = createTransientView(
    graph,
    `${id}-flow-amounts`,
    'uint32',
    lengths.flowAmounts
  );
  const flowCut = createTransientView(graph, `${id}-flow-cut`, 'uint32', lengths.flowCut);
  const flowSummary = createTransientView(
    graph,
    `${id}-flow-summary`,
    'uint32',
    lengths.flowSummary
  );
  const exactCost = createTransientView(
    graph,
    `${id}-flow-exact-cost`,
    'uint32x2',
    lengths.exactCost / 2
  );

  const roundGate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation: OPERATION,
    shapes: [
      [facilityCount, MATRIX_WORKGROUP_SIZE],
      [1, SCALAR_WORKGROUP_SIZE]
    ]
  });
  // Each triplet of slots is used once per encoding. Dual arms that round's pack, flow and
  // acceptance slots. Acceptance can disarm later dual rounds because it reads a different buffer.
  const transportShapes = [
    [lengths.edgeCapacities, MATRIX_WORKGROUP_SIZE],
    [1, SCALAR_WORKGROUP_SIZE],
    [1, SCALAR_WORKGROUP_SIZE]
  ] as const;
  const transportGate = createWGSLDispatchGate(graph, {
    id: `${id}-transport-dispatch`,
    operation: OPERATION,
    shapes: Array.from({length: roundCount}, () => transportShapes).flat()
  });
  // The gate initializes all y/z dimensions. Recompute only the x dimension restored by dual.
  const transportPackDispatchX = Math.min(
    Math.ceil(lengths.edgeCapacities / MATRIX_WORKGROUP_SIZE),
    Math.floor(graph.device.limits.maxComputeWorkgroupsPerDimension)
  );
  // The reference transportation solver emits one compute node with a [1, 2] invocation shape.
  const transportProps = {
    solver: 'reference' as const,
    nodeCount: lengths.flowCut,
    edges: edgePairs,
    capacities: edgeCapacities,
    costs: edgeCosts,
    parameters: flowParameters,
    maximumAugmentations: transportIterationLimit,
    output: {flow: flowAmounts, cut: flowCut, summary: flowSummary, exactCost}
  };
  const bindings = {costs, demand, capacities};
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-initialize`,
      operation: OPERATION,
      variant: 'initialize',
      // contract-allow: single-invocation -- reference startup validates at most 64 demand rows, 16 facilities, and the dense matrix subject to the 1024 transport-edge bound.
      invocationCount: 1,
      workgroupSize: SCALAR_WORKGROUP_SIZE,
      bindings: [
        ...readBindings({
          costs,
          demand,
          ...(fixedFacilities && {fixedFacilities}),
          ...(costsComplete && {costsComplete}),
          ...(costLimit && {costLimit})
        }),
        ...writeBindings({state, prices}),
        roundGate.binding
      ],
      declarations,
      body: /* wgsl */ `
${roundGate.armWGSL}
${roundGate.disarmWGSL}
for (var word = 0u; word < STATE_WORD_COUNT; word++) { state[stateOffset + word] = 0u; }
state[stateOffset + BEST_OBJECTIVE] = MISSING;
state[stateOffset + UNSPLIT_OBJECTIVE] = MISSING;
if (${[
        costsComplete ? 'costsComplete[costsCompleteOffset] == 0u' : 'false',
        costLimit ? 'costLimit[costLimitOffset] != 0x7f800000u' : 'false'
      ].join(' || ')}) {
  state[stateOffset + INPUT_INCOMPLETE] = 1u;
  return;
}
${
  fixedFacilities
    ? /* wgsl */ `
var fixedMask = 0u;
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  let flag = fixedFacilities[fixedFacilitiesOffset + facility];
  if (flag > 1u) { return; }
  fixedMask |= flag << facility;
}
if (countOneBits(fixedMask) != SELECT_COUNT) { return; }
`
    : /* wgsl */ `
let fixedMask = (1u << FACILITY_COUNT) - 1u;
`
}
var totalDemand = 0u;
var maximumCost = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let amount = demand[demandOffset + row];
  if (amount > MAXIMUM_TOTAL_DEMAND - totalDemand) { return; }
  totalDemand += amount;
  var minimumCost = MISSING;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
    if (cost == MISSING) { continue; }
    if (cost > MAXIMUM_UNIT_COST) { return; }
    if ((fixedMask & (1u << facility)) != 0u) { minimumCost = min(minimumCost, cost); }
    maximumCost = max(maximumCost, cost);
  }
  prices[pricesOffset + row] = select(minimumCost, 0u, minimumCost == MISSING || amount == 0u);
}
state[stateOffset + CURRENT_MASK] = fixedMask;
state[stateOffset + TOTAL_DEMAND] = totalDemand;
state[stateOffset + INITIAL_STEP] = min(MAXIMUM_STEP, maximumCost + 1u);
state[stateOffset + VALID] = 1u;
${roundGate.armWGSL}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-transport-dispatch`,
      operation: OPERATION,
      variant: 'initialize-transport-dispatch',
      invocationCount: 1,
      workgroupSize: SCALAR_WORKGROUP_SIZE,
      bindings: [transportGate.binding],
      // Initialize the bounded y/z dimensions and disarm all x dimensions before any round.
      body: `${transportGate.armWGSL}\n${transportGate.disarmWGSL}`
    })
  ];
  if (props.unsplitAssignments) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-seed-unsplit`,
        operation: OPERATION,
        variant: 'seed-unsplit',
        // contract-allow: single-invocation -- reference incumbent validation checks at most 64 assignments, 16 facility loads and 1024 transportation arcs.
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        declarations: `${declarations}\n${UNSPLIT_FEASIBILITY_WGSL}`,
        bindings: [
          ...readBindings({...bindings, unsplitAssignments: props.unsplitAssignments}),
          ...writeBindings({state, bestAllocation})
        ],
        body: getUnsplitSeedBody(fixed)
      })
    );
  }

  for (let iteration = 0; iteration < roundCount; iteration++) {
    const firstSlot = iteration * TRANSPORT_DISPATCH_SLOT_COUNT;
    const transport = new GPUNetworkFlow({
      ...transportProps,
      id: `${id}-transportation-${iteration}`
    });
    const transportNodes = transport.getCommandNodes(graph);
    const [transportNode] = transportNodes;
    validateRequirement(
      id,
      transportNodes.length === 1 && transportNode?.type === 'compute',
      'transportation solver must produce one reference compute node'
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-site-relaxation-${iteration}`,
        operation: OPERATION,
        variant: 'site-relaxation',
        invocationCount: facilityCount,
        workgroupSize: MATRIX_WORKGROUP_SIZE,
        ...roundGate.getGate(0),
        bindings: [
          ...readBindings({...bindings, state, prices}),
          ...writeBindings({siteSolutions})
        ],
        declarations,
        body: SITE_RELAXATION_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-dual-round-${iteration}`,
        operation: OPERATION,
        variant: fixed ? 'fixed-dual-round' : 'joint-dual-round',
        // contract-allow: single-invocation -- bounded by 16 facilities, 64 demand rows and 1024 transport arcs.
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        ...roundGate.getGate(1),
        bindings: [
          ...readBindings({demand, capacities, siteSolutions}),
          ...writeBindings({state, prices, bestAllocation, transportDispatch: transportGate.view})
        ],
        declarations: `${declarations}
const TRANSPORT_DISPATCH_WORDS_PER_ROUND: u32 = ${TRANSPORT_DISPATCH_WORDS_PER_ROUND}u;
const TRANSPORT_PACK_DISPATCH_X: u32 = ${transportPackDispatchX}u;`,
        body: getDualRoundBody(fixed)
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-pack-transport-${iteration}`,
        operation: OPERATION,
        variant: 'pack-transport',
        invocationCount: lengths.edgeCapacities,
        workgroupSize: MATRIX_WORKGROUP_SIZE,
        ...transportGate.getGate(firstSlot),
        bindings: [
          ...readBindings({...bindings, state}),
          ...writeBindings({edgePairs, edgeCapacities, edgeCosts, flowParameters})
        ],
        declarations,
        body: PACK_TRANSPORT_BODY
      }),
      gateReferenceTransport(graph, transportNode, transportGate.getGate(firstSlot + 1)),
      createWGSLKernelNode(graph, {
        id: `${id}-accept-transport-${iteration}`,
        operation: OPERATION,
        variant: fixed ? 'accept-fixed-transport' : 'accept-joint-transport',
        // contract-allow: single-invocation -- reference incumbent publication copies at most 1024 transport arcs and updates the gate once.
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        ...transportGate.getGate(firstSlot + 2),
        bindings: [
          ...readBindings({flowSummary, exactCost, flowAmounts}),
          ...writeBindings({state, bestAllocation}),
          roundGate.binding
        ],
        declarations,
        body: getAcceptTransportBody(fixed, iteration + 1 === roundCount, roundGate.disarmWGSL)
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: OPERATION,
      variant: 'publish',
      invocationCount: pairCount,
      workgroupSize: MATRIX_WORKGROUP_SIZE,
      declarations,
      bindings: [
        ...readBindings({state, bestAllocation}),
        ...writeBindings({
          allocation: output.allocation,
          selectedFacilities: output.selectedFacilities,
          objective: output.objective,
          lowerBound: output.lowerBound,
          optimalityGap: output.optimalityGap
        })
      ],
      body: PUBLISH_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-status`,
      operation: OPERATION,
      variant: 'named-status',
      invocationCount: 1,
      workgroupSize: SCALAR_WORKGROUP_SIZE,
      declarations,
      bindings: [...readBindings({state}), ...writeBindings(output.status)],
      body: PUBLISH_STATUS_BODY
    })
  );
  if (output.unsplit?.search && unsplitIterationLimit !== undefined) {
    const {search} = output.unsplit;
    const searchResult = createTransientView(
      graph,
      `${id}-unsplit-search-result`,
      'uint32',
      getUnsplitSearchWordCount(demand.length)
    );
    const searchDeclarations = `${declarations}\n${getUnsplitSearchDeclarations(unsplitIterationLimit)}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-unsplit-search`,
        operation: OPERATION,
        variant: fixed ? 'fixed-unsplit-search' : 'joint-unsplit-search',
        // contract-allow: single-invocation -- reference DFS is capped at 16,384 steps over at most 64 demand rows and 16 facilities.
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        declarations: `${searchDeclarations}\n${UNSPLIT_FEASIBILITY_WGSL}\n${fixed ? '' : NEXT_FACILITY_MASK_WGSL}`,
        bindings: [
          ...readBindings({
            ...bindings,
            state,
            ...(props.unsplitAssignments && {unsplitAssignments: props.unsplitAssignments})
          }),
          ...writeBindings({searchResult})
        ],
        body: getUnsplitSearchBody(fixed, Boolean(props.unsplitAssignments))
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-unsplit-search`,
        operation: OPERATION,
        variant: 'publish-unsplit-search',
        invocationCount: Math.max(demand.length, facilityCount),
        workgroupSize: MATRIX_WORKGROUP_SIZE,
        declarations: searchDeclarations,
        bindings: [
          ...readBindings({state, searchResult}),
          ...writeBindings({
            assignments: search.assignments,
            selectedFacilities: search.selectedFacilities,
            unsplitObjective: output.unsplit.objective,
            unsplitGap: output.unsplit.optimalityGap
          })
        ],
        body: PUBLISH_UNSPLIT_SEARCH_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-unsplit-search-status`,
        operation: OPERATION,
        variant: 'unsplit-search-status',
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        declarations: searchDeclarations,
        bindings: [...readBindings({state, searchResult}), ...writeBindings(search.status)],
        body: PUBLISH_UNSPLIT_SEARCH_STATUS_BODY
      })
    );
  } else if (output.unsplit) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-unsplit-certificate`,
        operation: OPERATION,
        variant: 'unsplit-certificate',
        invocationCount: 1,
        workgroupSize: SCALAR_WORKGROUP_SIZE,
        declarations,
        bindings: [
          ...readBindings({state}),
          ...writeBindings({
            unsplitObjective: output.unsplit.objective,
            unsplitGap: output.unsplit.optimalityGap
          })
        ],
        body: PUBLISH_UNSPLIT_BODY
      })
    );
  }
  return nodes;
}

/** Attach indirect dispatch to the reference kernel and preserve its selected recording facts. */
function gateReferenceTransport<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  node: GPUComputeCommandNode<Parameters>,
  gate: ReturnType<WGSLDispatchGate<Parameters>['getGate']>
): GPUComputeCommandNode<Parameters> {
  const gated = {
    ...node,
    condition: gate.condition,
    resources: [...(node.resources ?? []), ...gate.extraResources]
  };
  const record = getWGSLKernelNodeRecord(graph, node.id);
  if (!record) return gated;

  const indirectRecord = {...record, indirect: true};
  registerWGSLKernelNodeRecord(graph, indirectRecord);
  const compile = node.compile;
  function compileRecordedTransport(context: GPUCommandGraphCompileContext) {
    const executable = compile(context);
    registerCompiledWGSLKernelNodeRecord(graph, indirectRecord, compileRecordedTransport);
    return executable;
  }
  return {...gated, compile: compileRecordedTransport};
}

// All bindings work in raw unsigned words, including the +Infinity costLimit witness.
function readBindings(views: Record<string, GraphDataView>): WGSLKernelBinding[] {
  return Object.entries(views).map(([name, view]) => ({name, view, type: 'u32', access: 'read'}));
}

function writeBindings(views: Record<string, GraphDataView>): WGSLKernelBinding[] {
  return Object.entries(views).map(([name, view]) => ({
    name,
    view,
    type: 'u32',
    access: 'read_write'
  }));
}
