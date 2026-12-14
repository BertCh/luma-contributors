// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  preflightWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNetworkFlowProps} from './gpu-network-flow';
import type {NetworkFlowPathDecompositionSchedule} from './network-flow-path-decomposition-parameters';
import type {GPUNetworkFlowPathOutput} from './network-flow-paths';

const STATE_WORD_COUNT = 8;
const ANCESTOR_WORD_COUNT = 3;
const DISPATCH_WORD_COUNT = 3;
const SEARCH_DISPATCH_COUNT = 3;
const OPERATION = 'GPUNetworkFlow';

const DECLARATIONS = `
const NONE = 0xffffffffu;
const SOURCE = 0u;
const SINK = 1u;
const REMAINING_VALUE = 2u;
const EXTRACTED_COUNT = 3u;
const FRONTIER_DEPTH = 4u;
const FRONTIER_FLAGS = 5u;
// 0 continues, 1 exhausted the hop budget, 2 found no path despite positive net flow.
const STOP_REASON = 6u;
const PATH_VOLUME = 7u;
const ANCESTOR_WORD_COUNT = ${ANCESTOR_WORD_COUNT}u;
`;

/** Preflight scratch before either the solver or decomposer declares commands. @internal */
export function validateNetworkFlowPathDecompositionBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  nodeCount: number,
  edgeCount: number,
  schedule: NetworkFlowPathDecompositionSchedule
): void {
  const dispatch = getDispatchSlotCounts(schedule);
  for (const [name, byteLength] of [
    ['pathDecomposition residual', edgeCount * 4],
    ['pathDecomposition predecessors', nodeCount * 4],
    ['pathDecomposition depths', nodeCount * 4],
    ['pathDecomposition ancestors', nodeCount * ANCESTOR_WORD_COUNT * 4],
    [
      'pathDecomposition indirect arguments',
      Math.max(dispatch.iteration, dispatch.even, dispatch.odd) * DISPATCH_WORD_COUNT * 4
    ]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      byteLength,
      'reduce nodeCount, edges rows or pathDecomposition budgets, or request a larger binding limit'
    );
  }
}

function getDispatchSlotCounts(schedule: NetworkFlowPathDecompositionSchedule) {
  const {maximumIterations, maximumSearchDepth} = schedule;
  const evenPerSearch = Math.ceil(maximumSearchDepth / 2) * SEARCH_DISPATCH_COUNT;
  const oddPerSearch = Math.floor(maximumSearchDepth / 2) * SEARCH_DISPATCH_COUNT;
  const evenSearch = maximumIterations * evenPerSearch;
  const oddSearch = maximumIterations * oddPerSearch;
  return {
    evenPerSearch,
    oddPerSearch,
    evenSearch,
    oddSearch,
    iteration: maximumIterations + 1,
    even: evenSearch + 2 * maximumIterations,
    odd: oddSearch + maximumIterations
  };
}

/** Fresh slots per hop and extraction only need one clear per encoding. Even/odd search banks
 * keep each control's indirect arguments in a different GPU buffer from the next hop it arms. */
function createPathDispatchTables<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  schedule: NetworkFlowPathDecompositionSchedule,
  edgeCount: number,
  nodeCount: number
) {
  const slots = getDispatchSlotCounts(schedule);
  const createBank = (name: string, count: number) => {
    const bufferId = `${id}-path-${name}`;
    const view = createTransientView(
      graph,
      bufferId,
      'uint32',
      count * DISPATCH_WORD_COUNT,
      Buffer.STORAGE | Buffer.INDIRECT
    );
    return {
      binding: getWGSLKernelBinding(name, view, 'read_write'),
      view,
      gate(slot: number): ReturnType<WGSLDispatchGate<Parameters>['getGate']> {
        return {
          condition: {
            id: `${bufferId}-${slot}`,
            source: 'gpu',
            mode: 'indirect',
            buffer: view.buffer,
            byteOffset: view.byteOffset + slot * DISPATCH_WORD_COUNT * 4
          },
          extraResources: [{buffer: view, usage: 'indirect'}]
        };
      }
    };
  };
  const iteration = createBank('iterationDispatch', slots.iteration);
  const even = createBank('evenDispatch', slots.even);
  const odd = createBank('oddDispatch', slots.odd);
  const banks = [iteration, even, odd];
  const layout = (invocationCount: number) =>
    preflightWGSLKernelNode(graph, {id, operation: OPERATION, bindings: [], invocationCount})
      .layout;
  const edgeLayout = layout(edgeCount);
  const vertexLayout = layout(nodeCount);
  const scalarLayout = layout(1);
  const arm = (bank: typeof even, slot: string, dimensions: typeof edgeLayout) => {
    const {name} = bank.binding;
    const word = `${name}Offset + ${DISPATCH_WORD_COUNT}u * (${slot})`;
    return `${name}[${word}] = ${dimensions.x}u;
${name}[${word} + 1u] = ${dimensions.y}u;
${name}[${word} + 2u] = ${dimensions.z}u;`;
  };
  const armSearch = (bank: typeof even, firstSlot: string) => `
let searchSlot = ${firstSlot};
${arm(bank, 'searchSlot', edgeLayout)}
${arm(bank, 'searchSlot + 1u', vertexLayout)}
${arm(bank, 'searchSlot + 2u', scalarLayout)}`;
  return {
    slots,
    iteration,
    even,
    odd,
    banks,
    arm,
    armSearch,
    edgeLayout,
    vertexLayout,
    scalarLayout
  };
}

/**
 * Finds a shortest positive-flow path per iteration. Each edge proposes to the next frontier;
 * a separate dispatch commits the winning original edge row per destination. Pointer doubling
 * computes the bottleneck and marks the sink ancestry without a serial backtrack. @internal
 */
export function createParallelNetworkFlowPathNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Pick<GPUNetworkFlowProps, 'nodeCount' | 'edges' | 'parameters'> & {
    output: Pick<GPUNetworkFlowProps['output'], 'flow' | 'summary'>;
  },
  paths: GPUNetworkFlowPathOutput,
  schedule: NetworkFlowPathDecompositionSchedule
): GPUCommandNode<Parameters>[] {
  const {nodeCount, edges, parameters, output} = props;
  const edgeCount = edges.length;
  const pathCapacity = paths.volumes.length;
  const pathStride = nodeCount - 1;
  const word = (name: string, count: number) =>
    createTransientView(graph, `${id}-path-${name}`, 'uint32', count);
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const atomic = (name: string, view: GraphDataView) => getWGSLKernelBinding(name, view, 'atomic');
  const read = getWGSLKernelBinding;
  const node = (
    name: string,
    invocationCount: number,
    bindings: readonly WGSLKernelBinding[],
    body: string,
    gate?: ReturnType<WGSLDispatchGate<Parameters>['getGate']>
  ) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-path-${name}`,
      operation: OPERATION,
      variant: `parallel-path-${name.replace(/-\d+/g, '')}`,
      invocationCount,
      bindings,
      declarations: DECLARATIONS,
      body,
      ...gate
    });
  const state = word('state', STATE_WORD_COUNT);
  const dispatch =
    schedule.maximumIterations > 0
      ? createPathDispatchTables(graph, id, schedule, edgeCount, nodeCount)
      : undefined;
  const publishStatus = () =>
    node(
      'parallel-status',
      1,
      [
        read('state', state),
        read('summary', output.summary),
        write('count', paths.status.count),
        write('requiredCount', paths.status.requiredCount),
        write('overflow', paths.status.overflow),
        write('invalidCount', paths.status.invalidCount),
        write('converged', paths.status.converged),
        write('iterationLimitReached', paths.status.iterationLimitReached)
      ],
      `
let extracted = state[stateOffset + EXTRACTED_COUNT];
let valid = summary[summaryOffset] != 0u && state[stateOffset + STOP_REASON] != 2u;
let completed = state[stateOffset + REMAINING_VALUE] == 0u && summary[summaryOffset + 1u] != 0u;
count[countOffset] = min(extracted, ${pathCapacity}u);
requiredCount[requiredCountOffset] = extracted;
overflow[overflowOffset] = select(0u, 1u, extracted > ${pathCapacity}u);
invalidCount[invalidCountOffset] = select(1u, 0u, valid);
converged[convergedOffset] = select(0u, 1u, valid && completed);
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, valid && !completed);`
    );
  const nodes = [
    node(
      'clear-output',
      Math.max(paths.edgeRows.length, ...(dispatch?.banks.map(bank => bank.view.length) ?? [])),
      [
        write('edgeRows', paths.edgeRows),
        write('lengths', paths.lengths),
        write('volumes', paths.volumes),
        ...(dispatch?.banks.map(bank => bank.binding) ?? [])
      ],
      `
if (index < ${paths.edgeRows.length}u) { edgeRows[edgeRowsOffset + index] = NONE; }
if (index < ${pathCapacity}u) {
  lengths[lengthsOffset + index] = 0u;
  volumes[volumesOffset + index] = 0u;
}
${
  dispatch?.banks
    .map(
      ({binding, view}) => `
if (index < ${view.length}u) { ${binding.name}[${binding.name}Offset + index] = 0u; }`
    )
    .join('') ?? ''
}`
    ),
    node(
      'initialize-state',
      1,
      [
        read('parameters', parameters),
        read('summary', output.summary),
        write('state', state),
        ...(dispatch ? [dispatch.iteration.binding] : [])
      ],
      `
state[stateOffset + SOURCE] = parameters[parametersOffset];
state[stateOffset + SINK] = parameters[parametersOffset + 1u];
state[stateOffset + REMAINING_VALUE] = select(0u, summary[summaryOffset + 2u], summary[summaryOffset] != 0u);
state[stateOffset + EXTRACTED_COUNT] = 0u;
state[stateOffset + STOP_REASON] = 0u;
${
  dispatch
    ? `
if (state[stateOffset + REMAINING_VALUE] != 0u) {
  ${dispatch.arm(dispatch.iteration, '0u', dispatch.scalarLayout)}
  ${dispatch.arm(dispatch.iteration, `${schedule.maximumIterations}u`, dispatch.edgeLayout)}
}`
    : ''
}`
    )
  ];
  if (!dispatch) return [...nodes, publishStatus()];

  const {
    slots,
    even,
    odd,
    iteration: iterationDispatch,
    arm,
    armSearch,
    scalarLayout,
    vertexLayout
  } = dispatch;
  const residual = word('residual', edgeCount);
  const depths = word('depths', nodeCount);
  const predecessors = word('predecessors', nodeCount);
  const ancestors = [
    word('ancestors-first', nodeCount * ANCESTOR_WORD_COUNT),
    word('ancestors-second', nodeCount * ANCESTOR_WORD_COUNT)
  ];
  nodes.push(
    node(
      'copy-flow',
      edgeCount,
      [read('flow', output.flow), write('residual', residual)],
      'residual[residualOffset + index] = flow[flowOffset + index];',
      iterationDispatch.gate(schedule.maximumIterations)
    )
  );
  for (let iteration = 0; iteration < schedule.maximumIterations; iteration++) {
    const prefix = `extract-${iteration}`;
    const vertexExtraction = even.gate(slots.evenSearch + 2 * iteration);
    const scalarExtraction = even.gate(slots.evenSearch + 2 * iteration + 1);
    nodes.push(
      node(
        `${prefix}-start`,
        1,
        [write('state', state), even.binding, odd.binding],
        `
state[stateOffset + FRONTIER_DEPTH] = 0u;
state[stateOffset + FRONTIER_FLAGS] = 0u;
let iterationRow = state[stateOffset + EXTRACTED_COUNT];
${armSearch(even, `${slots.evenPerSearch}u * iterationRow`)}
${arm(odd, `${slots.oddSearch}u + iterationRow`, scalarLayout)}`,
        iterationDispatch.gate(iteration)
      ),
      node(
        `${prefix}-seed`,
        nodeCount,
        [read('state', state), write('depths', depths), write('predecessors', predecessors)],
        `
depths[depthsOffset + index] = select(NONE, 0u, index == state[stateOffset + SOURCE]);
predecessors[predecessorsOffset + index] = NONE;`,
        even.gate(slots.evenPerSearch * iteration + 1)
      )
    );
    for (let depth = 0; depth < schedule.maximumSearchDepth; depth++) {
      const level = `${prefix}-level-${depth}`;
      const isEven = depth % 2 === 0;
      const current = isEven ? even : odd;
      const next = isEven ? odd : even;
      const firstSlot =
        (isEven ? slots.evenPerSearch : slots.oddPerSearch) * iteration +
        Math.floor(depth / 2) * SEARCH_DISPATCH_COUNT;
      nodes.push(
        node(
          `${level}-propose`,
          edgeCount,
          [
            read('state', state),
            read('edges', edges),
            read('residual', residual),
            read('depths', depths),
            atomic('predecessors', predecessors)
          ],
          `
if (residual[residualOffset + index] == 0u) { return; }
let origin = edges[edgesOffset + 2u * index];
let destination = edges[edgesOffset + 2u * index + 1u];
if (depths[depthsOffset + origin] == state[stateOffset + FRONTIER_DEPTH] &&
    depths[depthsOffset + destination] == NONE) {
  // Settling makes the destination ineligible for later proposals, retaining its predecessor.
  atomicMin(&predecessors[predecessorsOffset + destination], index);
}`,
          current.gate(firstSlot)
        ),
        node(
          `${level}-settle`,
          nodeCount,
          [atomic('state', state), write('depths', depths), atomic('predecessors', predecessors)],
          `
if (depths[depthsOffset + index] != NONE ||
    atomicLoad(&predecessors[predecessorsOffset + index]) == NONE) { return; }
depths[depthsOffset + index] = atomicLoad(&state[stateOffset + FRONTIER_DEPTH]) + 1u;
let sink = atomicLoad(&state[stateOffset + SINK]);
atomicOr(&state[stateOffset + FRONTIER_FLAGS], select(1u, 3u, index == sink));`,
          current.gate(firstSlot + 1)
        )
      );
      // The final settlement leaves its evidence directly for finish-search.
      if (depth + 1 < schedule.maximumSearchDepth) {
        nodes.push(
          node(
            `${level}-control`,
            1,
            [write('state', state), next.binding],
            `
if (state[stateOffset + FRONTIER_FLAGS] != 1u) { return; }
let nextDepth = state[stateOffset + FRONTIER_DEPTH] + 1u;
state[stateOffset + FRONTIER_DEPTH] = nextDepth;
state[stateOffset + FRONTIER_FLAGS] = 0u;
let iterationRow = state[stateOffset + EXTRACTED_COUNT];
${armSearch(next, `${isEven ? slots.oddPerSearch : slots.evenPerSearch}u * iterationRow + (nextDepth / 2u) * ${SEARCH_DISPATCH_COUNT}u`)}`,
            current.gate(firstSlot + 2)
          )
        );
      }
    }
    nodes.push(
      node(
        `${prefix}-finish-search`,
        1,
        [write('state', state), even.binding],
        `
let frontierFlags = state[stateOffset + FRONTIER_FLAGS];
if ((frontierFlags & 2u) == 0u) {
  state[stateOffset + STOP_REASON] = select(2u, 1u, frontierFlags != 0u);
  return;
}
let extractionSlot = ${slots.evenSearch}u + 2u * state[stateOffset + EXTRACTED_COUNT];
${arm(even, 'extractionSlot', vertexLayout)}
${arm(even, 'extractionSlot + 1u', scalarLayout)}`,
        odd.gate(slots.oddSearch + iteration)
      ),
      node(
        `${prefix}-seed-ancestors`,
        nodeCount,
        [
          read('state', state),
          read('edges', edges),
          read('predecessors', predecessors),
          read('residual', residual),
          write('ancestors', ancestors[0])
        ],
        `
let edge = predecessors[predecessorsOffset + index];
var ancestor = index;
var bottleneck = NONE;
if (edge != NONE) {
  ancestor = edges[edgesOffset + 2u * edge];
  bottleneck = residual[residualOffset + edge];
}
let record = ancestorsOffset + ANCESTOR_WORD_COUNT * index;
ancestors[record] = ancestor;
ancestors[record + 1u] = bottleneck;
ancestors[record + 2u] = select(0u, 1u, index == state[stateOffset + SINK]);`,
        vertexExtraction
      )
    );
    // The seed record represents one hop. Round r joins two 2^r-hop segments and
    // extends the marked sink suffix by 2^r vertices. The source is its own ancestor.
    for (let round = 0; round < schedule.doublingRounds; round++) {
      const input = ancestors[round % 2];
      const next = ancestors[1 - (round % 2)];
      nodes.push(
        node(
          `${prefix}-double-${round}`,
          nodeCount,
          [read('previous', input), write('next', next)],
          `
let currentRecord = previousOffset + ANCESTOR_WORD_COUNT * index;
let ancestorRecord = previousOffset + ANCESTOR_WORD_COUNT * previous[currentRecord];
let nextRecord = nextOffset + ANCESTOR_WORD_COUNT * index;
next[nextRecord] = previous[ancestorRecord];
next[nextRecord + 1u] = min(previous[currentRecord + 1u], previous[ancestorRecord + 1u]);
next[nextRecord + 2u] = previous[currentRecord + 2u];`,
          vertexExtraction
        ),
        node(
          `${prefix}-mark-${round}`,
          nodeCount,
          [read('previous', input), atomic('next', next)],
          `
let currentRecord = previousOffset + ANCESTOR_WORD_COUNT * index;
if (previous[currentRecord + 2u] != 0u) {
  let ancestorRecord = nextOffset + ANCESTOR_WORD_COUNT * previous[currentRecord];
  atomicOr(&next[ancestorRecord + 2u], 1u);
}`,
          vertexExtraction
        )
      );
    }
    const finalAncestors = ancestors[schedule.doublingRounds % 2];
    nodes.push(
      node(
        `${prefix}-commit-volume`,
        1,
        [
          read('ancestors', finalAncestors),
          read('depths', depths),
          write('state', state),
          write('lengths', paths.lengths),
          write('volumes', paths.volumes),
          iterationDispatch.binding
        ],
        `
let sink = state[stateOffset + SINK];
let row = state[stateOffset + EXTRACTED_COUNT];
let bottleneck = ancestors[ancestorsOffset + ANCESTOR_WORD_COUNT * sink + 1u];
let volume = min(bottleneck, state[stateOffset + REMAINING_VALUE]);
state[stateOffset + PATH_VOLUME] = volume;
state[stateOffset + REMAINING_VALUE] -= volume;
let nextRow = row + 1u;
state[stateOffset + EXTRACTED_COUNT] = nextRow;
if (row < ${pathCapacity}u) {
  lengths[lengthsOffset + row] = depths[depthsOffset + sink];
  volumes[volumesOffset + row] = volume;
}
if (state[stateOffset + REMAINING_VALUE] != 0u && nextRow < ${schedule.maximumIterations}u) {
  ${arm(iterationDispatch, 'nextRow', scalarLayout)}
}`,
        scalarExtraction
      ),
      node(
        `${prefix}-commit-edges`,
        nodeCount,
        [
          read('ancestors', finalAncestors),
          read('predecessors', predecessors),
          read('depths', depths),
          read('state', state),
          write('residual', residual),
          write('edgeRows', paths.edgeRows)
        ],
        `
let edge = predecessors[predecessorsOffset + index];
if (edge == NONE || ancestors[ancestorsOffset + ANCESTOR_WORD_COUNT * index + 2u] == 0u) { return; }
// Each selected edge has one destination, giving this invocation exclusive access to its row.
residual[residualOffset + edge] -= state[stateOffset + PATH_VOLUME];
let row = state[stateOffset + EXTRACTED_COUNT] - 1u;
if (row < ${pathCapacity}u) {
  let slot = depths[depthsOffset + index] - 1u;
  edgeRows[edgeRowsOffset + row * ${pathStride}u + slot] = edge;
}`,
        vertexExtraction
      )
    );
  }
  nodes.push(publishStatus());
  return nodes;
}
