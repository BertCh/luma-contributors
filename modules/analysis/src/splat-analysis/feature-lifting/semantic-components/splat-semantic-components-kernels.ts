// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUReduction,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED
} from '../../../analysis-core/contracts/neighborhoods';
import {createSpatialStatisticsParameterNodes} from '../../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  getWeakComponentForestNodeCount,
  getWeakComponentForestNodes
} from '../../../analysis-core/kernels/weak-component-forest';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatNeighborsPort} from '../../operations/splat-neighbors-port';
import type {GPUSplatSemanticComponentsOutput} from './gpu-splat-semantic-components';
import {GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID} from './splat-semantic-components-parameters';

const OPERATION = 'GPUSplatSemanticComponents';
const MISSING_COMPONENT_WGSL =
  `const MISSING_COMPONENT: u32 = ${GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID}u;`;
const NEIGHBOR_LOSS_FLAGS =
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT | GPU_NEIGHBORHOOD_STATUS_TRUNCATED;
// Same packed reduction allowance as splat clustering for up to 524288 uint32 rows.
const MAXIMUM_REDUCTION_NODES = 4;
// Inspect storage words before any floating-point operation can flush a subnormal to zero.
const SCORE_RANGE_WGSL = /* wgsl */ `
fn isSemanticScore(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude <= 0x3f800000u);
}`;

type WordView = GraphDataView<'uint32'>;
type ParameterView = GraphDataView<'float32'> | undefined;

export type SplatSemanticComponentPlan = {
  id: string;
  mode: 'labels' | 'scores';
  rowCount: number;
  semanticValues: GraphDataView<'uint32' | 'float32'>;
  validity?: WordView;
  inputComplete?: WordView;
  inputLoss: readonly WordView[];
  neighbors: Readonly<GPUSplatNeighborsPort>;
  mask?: WordView;
  settings?: ParameterView | Float32Array;
  maximumIterations: number;
  output: GPUSplatSemanticComponentsOutput;
};

export function getSplatSemanticComponentNodeBudget(
  rowCount: number,
  maximumIterations: number
): number {
  if (rowCount === 0) return 4;
  const forestNodes = maximumIterations > 0
    ? getWeakComponentForestNodeCount(rowCount, maximumIterations)
    : 1;
  // Settings upload, input status, three topology passes, three row passes, final status.
  return 9 + 2 * MAXIMUM_REDUCTION_NODES + forestNodes;
}

export function getSplatSemanticComponentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatSemanticComponentPlan,
  solverWorkgroupCount: number
): GPUCommandNode<Parameters>[] {
  const {id, rowCount, neighbors, settings, output} = plan;
  const {status} = output;
  const parameterNodes = settings
    ? createSpatialStatisticsParameterNodes(graph, `${id}-settings`, settings)
    : undefined;
  const parameters = parameterNodes?.parameters;
  const nodes: GPUCommandNode<Parameters>[] = parameterNodes?.nodes ?? [];
  nodes.push(createInputStatusNode(graph, plan));

  if (rowCount === 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-empty-counts`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('componentCount', status.componentCount, 'read_write'),
          getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write'),
          getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write')
        ],
        body: /* wgsl */ `
  componentCount[componentCountOffset] = 0u;
  candidateOverflow[candidateOverflowOffset] = 0u;
  iterationCount[iterationCountOffset] = 0u;`
      }),
      createStatusNode(graph, plan, parameters)
    );
    return nodes;
  }

  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const membership = words('membership', rowCount);
  const lossFlags = words('neighbor-loss', rowCount);
  const offsets = words('offsets', rowCount + 1);
  const filteredNeighbors = words('filtered-neighbors', rowCount * neighbors.capacity);
  const parents = words('parents', rowCount);
  const stable = plan.maximumIterations > 0 ? words('stable', 1) : undefined;

  nodes.push(
    createMembershipNode(graph, plan, membership, lossFlags, parameters),
    createWGSLKernelNode(graph, {
      id: `${id}-offsets`,
      operation: OPERATION,
      invocationCount: rowCount + 1,
      bindings: [getWGSLKernelBinding('rowOffsets', offsets, 'read_write')],
      body: `rowOffsets[rowOffsetsOffset + index] = index * ${neighbors.capacity}u;`
    }),
    createFilteredNeighborsNode(graph, plan, membership, lossFlags, filteredNeighbors),
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      operation: 'max',
      input: lossFlags,
      output: status.candidateOverflow
    }).getCommandNodes(graph)
  );
  if (stable) {
    nodes.push(
      ...getWeakComponentForestNodes(graph, {
        id,
        operation: OPERATION,
        offsets,
        neighbors: filteredNeighbors,
        vertexMask: membership,
        parents,
        converged: stable,
        iterationCount: status.iterationCount,
        maximumIterations: plan.maximumIterations,
        solverWorkgroupCount
      })
    );
  } else {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-singletons`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          getWGSLKernelBinding('membership', membership),
          getWGSLKernelBinding('parents', parents, 'read_write'),
          getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write')
        ],
        declarations: MISSING_COMPONENT_WGSL,
        body: /* wgsl */ `
  let included = membership[membershipOffset + index] != 0u;
  parents[parentsOffset + index] = select(MISSING_COMPONENT, index, included);
  if (index == 0u) { iterationCount[iterationCountOffset] = 0u; }`
      })
    );
  }
  nodes.push(
    ...getPublicationNodes(graph, plan, parents),
    createStatusNode(graph, plan, parameters, stable)
  );
  return nodes;
}

function createMembershipNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatSemanticComponentPlan,
  membership: WordView,
  lossFlags: WordView,
  parameters: ParameterView
): GPUCommandNode<Parameters> {
  const {id, rowCount, semanticValues, validity, mask, neighbors} = plan;
  const {counts, capacity, status: neighborStatus} = neighbors;
  const rowSelection = [
    parameters
      ? `isSemanticScore(settings[settingsOffset]) && isSemanticScore(value) &&
    bitcast<f32>(value) >= bitcast<f32>(settings[settingsOffset])`
      : 'value != MISSING_COMPONENT',
    ...(validity ? ['inputValidity[inputValidityOffset + index] != 0u'] : []),
    ...(mask ? ['sceneMask[sceneMaskOffset + index] != 0u'] : [])
  ].join(' && ');
  const producerLoss = neighborStatus
    ? ` || (producerStatus[producerStatusOffset + index] & ${NEIGHBOR_LOSS_FLAGS}u) != 0u`
    : '';
  return createWGSLKernelNode(graph, {
    id: `${id}-membership`,
    operation: OPERATION,
    invocationCount: rowCount,
    bindings: [
      {...getWGSLKernelBinding('semanticValues', semanticValues), type: 'u32'},
      ...(validity ? [getWGSLKernelBinding('inputValidity', validity)] : []),
      ...(mask ? [getWGSLKernelBinding('sceneMask', mask)] : []),
      ...(parameters ? [{...getWGSLKernelBinding('settings', parameters), type: 'u32' as const}] : []),
      getWGSLKernelBinding('neighborCounts', counts),
      ...(neighborStatus ? [getWGSLKernelBinding('producerStatus', neighborStatus)] : []),
      getWGSLKernelBinding('membership', membership, 'read_write'),
      getWGSLKernelBinding('lossFlags', lossFlags, 'read_write')
    ],
    declarations: parameters ? SCORE_RANGE_WGSL : MISSING_COMPONENT_WGSL,
    body: /* wgsl */ `
  let value = semanticValues[semanticValuesOffset + index];
  membership[membershipOffset + index] = u32(${rowSelection});
  lossFlags[lossFlagsOffset + index] = u32(neighborCounts[neighborCountsOffset + index] > ${capacity}u${producerLoss});`
  });
}

function createFilteredNeighborsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatSemanticComponentPlan,
  membership: WordView,
  lossFlags: WordView,
  filteredNeighbors: WordView
): GPUCommandNode<Parameters> {
  const {id, rowCount, semanticValues, neighbors, mode} = plan;
  const {counts, indices, capacity} = neighbors;
  return createWGSLKernelNode(graph, {
    id: `${id}-semantic-edges`,
    operation: OPERATION,
    invocationCount: rowCount * capacity,
    bindings: [
      getWGSLKernelBinding('neighborCounts', counts),
      getWGSLKernelBinding('neighborRows', indices),
      getWGSLKernelBinding('membership', membership),
      ...(mode === 'labels' ? [getWGSLKernelBinding('semanticValues', semanticValues)] : []),
      getWGSLKernelBinding('filteredNeighbors', filteredNeighbors, 'read_write'),
      getWGSLKernelBinding('lossFlags', lossFlags, 'atomic')
    ],
    declarations: MISSING_COMPONENT_WGSL,
    body: /* wgsl */ `
  let row = index / ${capacity}u;
  let slot = index % ${capacity}u;
  filteredNeighbors[filteredNeighborsOffset + index] = MISSING_COMPONENT;
  if (slot >= neighborCounts[neighborCountsOffset + row]) { return; }
  let other = neighborRows[neighborRowsOffset + index];
  if (other >= ${rowCount}u) {
    atomicOr(&lossFlags[lossFlagsOffset + row], 1u);
    return;
  }
  if (row == other || membership[membershipOffset + row] == 0u ||
      membership[membershipOffset + other] == 0u) { return; }
  ${mode === 'labels' ? `if (semanticValues[semanticValuesOffset + row] !=
      semanticValues[semanticValuesOffset + other]) { return; }` : ''}
  filteredNeighbors[filteredNeighborsOffset + index] = other;`
  });
}

function getPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rowCount, output}: SplatSemanticComponentPlan,
  parents: WordView
): GPUCommandNode<Parameters>[] {
  const populations = createTransientView(graph, `${id}-populations`, 'uint32', rowCount);
  const rootFlags = createTransientView(graph, `${id}-root-flags`, 'uint32', rowCount);
  return [
    createFillNode(graph, {
      id: `${id}-clear-populations`,
      operation: OPERATION,
      view: populations,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-count-members`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('parents', parents),
        getWGSLKernelBinding('populations', populations, 'atomic')
      ],
      declarations: MISSING_COMPONENT_WGSL,
      body: /* wgsl */ `
  let parent = parents[parentsOffset + index];
  if (parent != MISSING_COMPONENT) { atomicAdd(&populations[populationsOffset + parent], 1u); }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-components`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('parents', parents),
        getWGSLKernelBinding('populations', populations),
        getWGSLKernelBinding('rootFlags', rootFlags, 'read_write'),
        getWGSLKernelBinding('componentIds', output.componentIds, 'read_write'),
        getWGSLKernelBinding('componentSizes', output.componentSizes, 'read_write')
      ],
      declarations: MISSING_COMPONENT_WGSL,
      body: /* wgsl */ `
  let parent = parents[parentsOffset + index];
  var size = 0u;
  if (parent != MISSING_COMPONENT) { size = populations[populationsOffset + parent]; }
  rootFlags[rootFlagsOffset + index] = u32(parent == index);
  componentIds[componentIdsOffset + index] = parent;
  componentSizes[componentSizesOffset + index] = size;`
    }),
    ...new GPUReduction({
      id: `${id}-component-count`,
      operation: 'sum',
      input: rootFlags,
      output: output.status.componentCount
    }).getCommandNodes(graph)
  ];
}

function createInputStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, inputComplete, inputLoss, output: {status}}: SplatSemanticComponentPlan
): GPUCommandNode<Parameters> {
  const lossBindings = inputLoss.map((view, index) => getWGSLKernelBinding(`sourceLoss${index}`, view));
  const loss = [
    ...(inputComplete ? ['sourceComplete[sourceCompleteOffset] != 1u'] : []),
    ...lossBindings.map(({name}) => `${name}[${name}Offset] != 0u`)
  ].join(' || ') || 'false';
  return createWGSLKernelNode(graph, {
    id: `${id}-input-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(inputComplete ? [getWGSLKernelBinding('sourceComplete', inputComplete)] : []),
      ...lossBindings,
      getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write')
    ],
    body: `inputIncomplete[inputIncompleteOffset] = u32(${loss});`
  });
}

function createStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rowCount, output: {status}}: SplatSemanticComponentPlan,
  parameters: ParameterView,
  stable?: WordView
): GPUCommandNode<Parameters> {
  const fixedPoint = stable ? 'stable[stableOffset]' : rowCount === 0 ? '1u' : '0u';
  const candidatesComplete = rowCount > 0 ? 'candidateOverflow[candidateOverflowOffset] == 0u' : 'true';
  const cutoffValid = parameters ? 'isSemanticScore(settings[settingsOffset])' : 'true';
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(stable ? [getWGSLKernelBinding('stable', stable)] : []),
      ...(rowCount > 0 ? [getWGSLKernelBinding('candidateOverflow', status.candidateOverflow)] : []),
      ...(parameters ? [{...getWGSLKernelBinding('settings', parameters), type: 'u32' as const}] : []),
      getWGSLKernelBinding('inputIncomplete', status.inputIncomplete),
      getWGSLKernelBinding('converged', status.converged, 'read_write'),
      getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
      getWGSLKernelBinding('complete', status.complete, 'read_write')
    ],
    declarations: parameters ? SCORE_RANGE_WGSL : '',
    body: /* wgsl */ `
  let fixedPoint = ${fixedPoint};
  let inheritedComplete = inputIncomplete[inputIncompleteOffset] == 0u;
  converged[convergedOffset] = fixedPoint;
  iterationLimitReached[iterationLimitReachedOffset] = 1u - fixedPoint;
  complete[completeOffset] = u32(fixedPoint == 1u && inheritedComplete && ${candidatesComplete} && ${cutoffValid});`
  });
}
