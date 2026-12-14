// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT,
  GPU_NEIGHBORHOOD_STATUS_TRUNCATED
} from '../../../analysis-core/contracts/neighborhoods';
import {getBinarySearchWGSL} from '../../../analysis-core/kernels/binary-search-wgsl';
import {sliceGraphChunkGroupView} from '../../../analysis-core/kernels/graph-chunk-groups';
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
const MISSING_COMPONENT_WGSL = `const MISSING_COMPONENT: u32 = ${GPU_SPLAT_SEMANTIC_COMPONENTS_MISSING_ID}u;`;
const NEIGHBOR_LOSS_FLAGS =
  GPU_NEIGHBORHOOD_STATUS_INCOMPLETE_SUPPORT | GPU_NEIGHBORHOOD_STATUS_TRUNCATED;
// Same packed reduction allowance as splat clustering for up to 524288 uint32 rows.
const MAXIMUM_REDUCTION_NODES = 4;
// A full uint32 radix sort has eight four-bit passes and a bounded scan hierarchy per pass.
const MAXIMUM_ID_SORT_NODES = 128;
// Inspect storage words before any floating-point operation can flush a subnormal to zero.
const SCORE_RANGE_WGSL = /* wgsl */ `
fn isSemanticScore(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u || (magnitude >= 0x00800000u && magnitude <= 0x3f800000u);
}`;

type WordView = GraphDataView<'uint32'>;
type ParameterView = GraphDataView<'float32'> | undefined;

export type SplatSemanticComponentPagePlan = {
  rowCount: number;
  semanticValues: GraphDataView<'uint32' | 'float32'>;
  validity?: WordView;
  inputComplete?: WordView;
  inputLoss: readonly WordView[];
  neighbors: Readonly<GPUSplatNeighborsPort>;
  mask?: WordView;
};

type PagedComponentPagePlan = SplatSemanticComponentPagePlan & {
  pageIndex: number;
  globalRowIds: WordView;
  rowBase: number;
  slotBase: number;
};

type SeamPlan = {
  leftIds: WordView;
  rightIds: WordView;
  status: {
    count?: WordView;
    requiredCount?: WordView;
    overflow?: WordView;
    candidateOverflow?: WordView;
    complete?: WordView;
  };
};

type PagedComponentPlan = {
  pages: readonly PagedComponentPagePlan[];
  seams: SeamPlan;
  localSlotCount: number;
};

export type SplatSemanticComponentPlan = {
  id: string;
  mode: 'labels' | 'scores';
  rowCount: number;
  settings?: ParameterView | Float32Array;
  maximumIterations: number;
  output: GPUSplatSemanticComponentsOutput;
} & (
  | {kind: 'single'; page: SplatSemanticComponentPagePlan}
  | {kind: 'paged'; paged: PagedComponentPlan}
);

type PageKernelPlan = SplatSemanticComponentPagePlan &
  Pick<SplatSemanticComponentPlan, 'id' | 'mode'>;

type PreparedTopology = {
  membership: WordView;
  offsets: WordView;
  filteredNeighbors: WordView;
  globalIds?: WordView;
};

/** Largest number of storage bindings in one dispatch of the selected route. @internal */
export function getSplatSemanticComponentBindingCount(plan: SplatSemanticComponentPlan): number {
  const hasRows = plan.rowCount > 0;
  const usesSettings = Number(plan.settings !== undefined);
  const usesSolver = hasRows && plan.maximumIterations > 0;
  const paged = plan.kind === 'paged' ? plan.paged : undefined;
  // Publication of progress and completeness. Empty routes have no solver or row passes.
  let count = 4 + usesSettings + Number(hasRows || paged !== undefined) + Number(usesSolver);
  if (paged) {
    const {seams} = paged;
    const seamStatusCount = Object.values(seams.status).filter(view => view !== undefined).length;
    count = Math.max(count, 2 + seamStatusCount);
    if (hasRows && seams.leftIds.length > 0) {
      // The resolver binds both endpoints, the ID index, page membership and both destinations.
      // Its seven required bindings also cover the seven-binding label page layout pass.
      count = Math.max(count, 7 + Number(seams.status.count !== undefined));
    }
  }
  if (hasRows) {
    // Local edge filtering, component publication and the published sort/forest passes.
    count = Math.max(count, 5 + Number(plan.mode === 'labels'), paged ? 6 : 5);
  }
  for (const page of plan.kind === 'paged' ? plan.paged.pages : [plan.page]) {
    count = Math.max(count, 1 + Number(page.inputComplete !== undefined) + page.inputLoss.length);
    if (page.rowCount > 0) {
      count = Math.max(
        count,
        4 +
          usesSettings +
          Number(page.validity !== undefined) +
          Number(page.mask !== undefined) +
          Number(page.neighbors.status !== undefined)
      );
    }
  }
  return count;
}

export function getSplatSemanticComponentNodeBudget(plan: SplatSemanticComponentPlan): number {
  const {rowCount, maximumIterations} = plan;
  const paged = plan.kind === 'paged' ? plan.paged : undefined;
  if (rowCount === 0) return 4 + (paged?.pages.length ?? 0);
  const vertexCount = rowCount + (paged?.seams.leftIds.length ?? 0);
  const forestNodes =
    maximumIterations > 0 ? getWeakComponentForestNodeCount(vertexCount, maximumIterations) : 1;
  // Settings upload, input status, three topology passes, three row passes, final status.
  const singlePageNodes = 9 + 2 * MAXIMUM_REDUCTION_NODES + forestNodes;
  // Per-page declaration, membership, topology and inherited status, plus seam and ID passes.
  return singlePageNodes + (paged ? 4 * paged.pages.length + MAXIMUM_ID_SORT_NODES + 8 : 0);
}

export function getSplatSemanticComponentNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatSemanticComponentPlan,
  solverWorkgroupCount: number
): GPUCommandNode<Parameters>[] {
  const {id, rowCount, settings, output} = plan;
  const {status} = output;
  const parameterNodes = settings
    ? createSpatialStatisticsParameterNodes(graph, `${id}-settings`, settings)
    : undefined;
  const parameters = parameterNodes?.parameters;
  const nodes: GPUCommandNode<Parameters>[] = parameterNodes?.nodes ?? [];
  if (plan.kind === 'single') {
    nodes.push(createInputStatusNode(graph, id, plan.page, status.inputIncomplete));
  }

  if (rowCount === 0) {
    const paged = plan.kind === 'paged' ? plan.paged : undefined;
    if (paged) {
      nodes.push(createSeamStatusNode(graph, plan, paged.seams, status.candidateOverflow));
      addPageInputStatusNodes(graph, nodes, id, paged.pages, status.inputIncomplete);
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-empty-counts`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('componentCount', status.componentCount, 'read_write'),
          ...(paged
            ? []
            : [getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write')]),
          getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write')
        ],
        body: /* wgsl */ `
  componentCount[componentCountOffset] = 0u;
  ${paged ? '' : 'candidateOverflow[candidateOverflowOffset] = 0u;'}
  iterationCount[iterationCountOffset] = 0u;`
      }),
      createStatusNode(graph, plan, parameters)
    );
    return nodes;
  }

  const {membership, offsets, filteredNeighbors, globalIds} =
    plan.kind === 'paged'
      ? addPagedTopologyNodes(graph, nodes, plan, plan.paged, parameters)
      : addSinglePageTopologyNodes(graph, nodes, plan, plan.page, parameters);
  const scratchId = plan.kind === 'paged' ? `${id}-internal` : id;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${scratchId}-${name}`, 'uint32', length);
  const parents = words('parents', plan.maximumIterations > 0 ? membership.length : rowCount);
  const stable = plan.maximumIterations > 0 ? words('stable', 1) : undefined;
  if (stable) {
    nodes.push(
      ...getWeakComponentForestNodes(graph, {
        id: scratchId,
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
    ...getPublicationNodes(graph, plan, parents, globalIds),
    createStatusNode(graph, plan, parameters, stable)
  );
  return nodes;
}

function addSinglePageTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  plan: SplatSemanticComponentPlan,
  page: SplatSemanticComponentPagePlan,
  parameters: ParameterView
): PreparedTopology {
  const {
    id,
    rowCount,
    output: {status}
  } = plan;
  const pagePlan = {...page, id, mode: plan.mode};
  const {neighbors} = page;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const membership = words('membership', rowCount);
  const lossFlags = words('neighbor-loss', rowCount);
  const offsets = words('offsets', rowCount + 1);
  const filteredNeighbors = words('filtered-neighbors', rowCount * neighbors.capacity);

  nodes.push(
    createMembershipNode(graph, pagePlan, membership, lossFlags, parameters),
    createWGSLKernelNode(graph, {
      id: `${id}-offsets`,
      operation: OPERATION,
      invocationCount: rowCount + 1,
      bindings: [getWGSLKernelBinding('rowOffsets', offsets, 'read_write')],
      body: `rowOffsets[rowOffsetsOffset + index] = index * ${neighbors.capacity}u;`
    }),
    createFilteredNeighborsNode(graph, pagePlan, membership, lossFlags, filteredNeighbors),
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      operation: 'max',
      input: lossFlags,
      output: status.candidateOverflow
    }).getCommandNodes(graph)
  );
  return {membership, offsets, filteredNeighbors};
}

function createMembershipNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: PageKernelPlan,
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
      ...(parameters
        ? [{...getWGSLKernelBinding('settings', parameters), type: 'u32' as const}]
        : []),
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
  plan: PageKernelPlan,
  membership: WordView,
  lossFlags: WordView,
  filteredNeighbors: WordView,
  rowBase = 0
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
  ${
    mode === 'labels'
      ? `if (semanticValues[semanticValuesOffset + row] !=
      semanticValues[semanticValuesOffset + other]) { return; }`
      : ''
  }
  filteredNeighbors[filteredNeighborsOffset + index] = ${rowBase ? `other + ${rowBase}u` : 'other'};`
  });
}

function getPublicationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, kind, rowCount, output}: SplatSemanticComponentPlan,
  parents: WordView,
  globalIds?: WordView
): GPUCommandNode<Parameters>[] {
  const scratchId = kind === 'paged' ? `${id}-internal` : id;
  const populations = createTransientView(graph, `${scratchId}-populations`, 'uint32', rowCount);
  const rootFlags = createTransientView(graph, `${scratchId}-root-flags`, 'uint32', rowCount);
  const minimumIds = globalIds
    ? createTransientView(graph, `${id}-internal-minimum-ids`, 'uint32', rowCount)
    : undefined;
  return [
    ...(minimumIds
      ? [
          createFillNode(graph, {
            id: `${id}-clear-minimum-ids`,
            operation: OPERATION,
            view: minimumIds,
            type: 'u32',
            value: '4294967295u'
          })
        ]
      : []),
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
        getWGSLKernelBinding('populations', populations, 'atomic'),
        ...(globalIds && minimumIds
          ? [
              getWGSLKernelBinding('globalIds', globalIds),
              getWGSLKernelBinding('minimumIds', minimumIds, 'atomic')
            ]
          : [])
      ],
      declarations: MISSING_COMPONENT_WGSL,
      body: /* wgsl */ `
  let parent = parents[parentsOffset + index];
  if (parent != MISSING_COMPONENT) {
    atomicAdd(&populations[populationsOffset + parent], 1u);
    ${minimumIds ? 'atomicMin(&minimumIds[minimumIdsOffset + parent], globalIds[globalIdsOffset + index]);' : ''}
  }`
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
        getWGSLKernelBinding('componentSizes', output.componentSizes, 'read_write'),
        ...(minimumIds ? [getWGSLKernelBinding('minimumIds', minimumIds)] : [])
      ],
      declarations: MISSING_COMPONENT_WGSL,
      body: /* wgsl */ `
  let parent = parents[parentsOffset + index];
  var size = 0u;
  if (parent != MISSING_COMPONENT) { size = populations[populationsOffset + parent]; }
  rootFlags[rootFlagsOffset + index] = u32(parent == index);
  ${
    minimumIds
      ? `var componentId = MISSING_COMPONENT;
  if (parent != MISSING_COMPONENT) { componentId = minimumIds[minimumIdsOffset + parent]; }`
      : ''
  }
  componentIds[componentIdsOffset + index] = ${minimumIds ? 'componentId' : 'parent'};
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
  id: string,
  {inputComplete, inputLoss}: SplatSemanticComponentPagePlan,
  inputIncomplete: WordView,
  accumulate = false
): GPUCommandNode<Parameters> {
  const lossBindings = inputLoss.map((view, index) =>
    getWGSLKernelBinding(`sourceLoss${index}`, view)
  );
  const loss =
    [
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
      getWGSLKernelBinding('inputIncomplete', inputIncomplete, accumulate ? 'atomic' : 'read_write')
    ],
    body: accumulate
      ? `if (${loss}) { atomicOr(&inputIncomplete[inputIncompleteOffset], 1u); }`
      : `inputIncomplete[inputIncompleteOffset] = u32(${loss});`
  });
}

function createStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, kind, rowCount, output: {status}}: SplatSemanticComponentPlan,
  parameters: ParameterView,
  stable?: WordView
): GPUCommandNode<Parameters> {
  const fixedPoint = stable ? 'stable[stableOffset]' : rowCount === 0 ? '1u' : '0u';
  const hasCandidateStatus = rowCount > 0 || kind === 'paged';
  const candidatesComplete = hasCandidateStatus
    ? 'candidateOverflow[candidateOverflowOffset] == 0u'
    : 'true';
  const cutoffValid = parameters ? 'isSemanticScore(settings[settingsOffset])' : 'true';
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(stable ? [getWGSLKernelBinding('stable', stable)] : []),
      ...(hasCandidateStatus
        ? [getWGSLKernelBinding('candidateOverflow', status.candidateOverflow)]
        : []),
      ...(parameters
        ? [{...getWGSLKernelBinding('settings', parameters), type: 'u32' as const}]
        : []),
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

function addPagedTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  plan: SplatSemanticComponentPlan,
  {pages, seams, localSlotCount}: PagedComponentPlan,
  parameters: ParameterView
): PreparedTopology {
  const {
    id,
    mode,
    rowCount,
    output: {status}
  } = plan;
  const seamCapacity = seams.leftIds.length;
  const vertexCount = rowCount + seamCapacity;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const slice = (view: WordView, start: number, length: number) =>
    sliceGraphChunkGroupView(graph, view, start, length);
  const membership = words('membership', vertexCount);
  const offsets = words('offsets', vertexCount + 1);
  const filteredNeighbors = words('filtered-neighbors', localSlotCount + 2 * seamCapacity);
  const lossFlags = words('neighbor-loss', rowCount + 1);
  const seamLoss = slice(lossFlags, rowCount, 1);
  const globalIds = words('global-ids', rowCount);
  const rowIndices = words('row-indices', rowCount);
  const rowPages = words('row-pages', rowCount);
  const labels = mode === 'labels' && seamCapacity > 0 ? words('labels', rowCount) : undefined;

  nodes.push(createSeamStatusNode(graph, plan, seams, seamLoss));
  addPageInputStatusNodes(graph, nodes, id, pages, status.inputIncomplete);
  const populatedPages = pages.filter(page => page.rowCount > 0);
  for (const page of populatedPages) {
    const {rowBase, slotBase, pageIndex, globalRowIds, semanticValues, neighbors} = page;
    const length = page.rowCount;
    const pageId = `${id}-page-${pageIndex}`;
    nodes.push(
      createMembershipNode(
        graph,
        {...page, id: pageId, mode},
        slice(membership, rowBase, length),
        slice(lossFlags, rowBase, length),
        parameters
      ),
      createWGSLKernelNode(graph, {
        id: `${pageId}-layout`,
        operation: OPERATION,
        invocationCount: length,
        bindings: [
          getWGSLKernelBinding('sourceIds', globalRowIds),
          getWGSLKernelBinding('globalIds', slice(globalIds, rowBase, length), 'read_write'),
          getWGSLKernelBinding('rowIndices', slice(rowIndices, rowBase, length), 'read_write'),
          getWGSLKernelBinding('rowPages', slice(rowPages, rowBase, length), 'read_write'),
          getWGSLKernelBinding('rowOffsets', slice(offsets, rowBase, length), 'read_write'),
          ...(labels
            ? [
                getWGSLKernelBinding('sourceLabels', semanticValues),
                getWGSLKernelBinding('labels', slice(labels, rowBase, length), 'read_write')
              ]
            : [])
        ],
        body: /* wgsl */ `
  globalIds[globalIdsOffset + index] = sourceIds[sourceIdsOffset + index];
  rowIndices[rowIndicesOffset + index] = ${rowBase}u + index;
  rowPages[rowPagesOffset + index] = ${pageIndex}u;
  rowOffsets[rowOffsetsOffset + index] = ${slotBase}u + index * ${neighbors.capacity}u;
  ${labels ? 'labels[labelsOffset + index] = sourceLabels[sourceLabelsOffset + index];' : ''}`
      })
    );
  }
  const sortedIds = words('sorted-ids', rowCount);
  const sortedRows = words('sorted-rows', rowCount);
  nodes.push(
    ...new GPUSort({
      id: `${id}-internal-sort-ids`,
      keys: globalIds,
      values: rowIndices,
      outputKeys: sortedIds,
      outputValues: sortedRows,
      algorithm: 'radix'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-validate-global-ids`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getWGSLKernelBinding('sortedIds', sortedIds),
        getWGSLKernelBinding('sortedRows', sortedRows),
        getWGSLKernelBinding('membership', membership, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'atomic')
      ],
      declarations: MISSING_COMPONENT_WGSL,
      body: /* wgsl */ `
  let globalId = sortedIds[sortedIdsOffset + index];
  let duplicateBefore = index > 0u && sortedIds[sortedIdsOffset + index - 1u] == globalId;
  let duplicateAfter = index + 1u < ${rowCount}u && sortedIds[sortedIdsOffset + index + 1u] == globalId;
  if (globalId == MISSING_COMPONENT || duplicateBefore || duplicateAfter) {
    let row = sortedRows[sortedRowsOffset + index];
    membership[membershipOffset + row] = 0u;
    atomicOr(&inputIncomplete[inputIncompleteOffset], 1u);
  }`
    })
  );
  for (const page of populatedPages) {
    const {rowBase, slotBase, rowCount: length, pageIndex, neighbors} = page;
    nodes.push(
      createFilteredNeighborsNode(
        graph,
        {...page, id: `${id}-page-${pageIndex}`, mode},
        slice(membership, rowBase, length),
        slice(lossFlags, rowBase, length),
        slice(filteredNeighbors, slotBase, length * neighbors.capacity),
        rowBase
      )
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-seam-offsets`,
      operation: OPERATION,
      invocationCount: seamCapacity + 1,
      bindings: [
        getWGSLKernelBinding('rowOffsets', slice(offsets, rowCount, seamCapacity + 1), 'read_write')
      ],
      body: `rowOffsets[rowOffsetsOffset + index] = ${localSlotCount}u + 2u * index;`
    })
  );
  if (seamCapacity > 0) {
    const seamEdges = slice(filteredNeighbors, localSlotCount, 2 * seamCapacity);
    nodes.push(
      createResolveSeamsNode(
        graph,
        id,
        seams,
        sortedIds,
        sortedRows,
        rowPages,
        seamEdges,
        seamLoss
      ),
      createWGSLKernelNode(graph, {
        id: `${id}-admit-seams`,
        operation: OPERATION,
        invocationCount: seamCapacity,
        bindings: [
          getWGSLKernelBinding('seamEdges', seamEdges, 'read_write'),
          getWGSLKernelBinding('membership', membership, 'read_write'),
          ...(labels ? [getWGSLKernelBinding('labels', labels)] : [])
        ],
        declarations: MISSING_COMPONENT_WGSL,
        body: /* wgsl */ `
  let pairOffset = seamEdgesOffset + 2u * index;
  let left = seamEdges[pairOffset];
  let right = seamEdges[pairOffset + 1u];
  var admitted = false;
  if (left != MISSING_COMPONENT && right != MISSING_COMPONENT) {
    admitted = membership[membershipOffset + left] != 0u &&
      membership[membershipOffset + right] != 0u
      ${labels ? '&& labels[labelsOffset + left] == labels[labelsOffset + right]' : ''};
  }
  membership[membershipOffset + ${rowCount}u + index] = u32(admitted);
  seamEdges[pairOffset] = select(MISSING_COMPONENT, left, admitted);
  seamEdges[pairOffset + 1u] = select(MISSING_COMPONENT, right, admitted);`
      })
    );
  }
  nodes.push(
    ...new GPUReduction({
      id: `${id}-candidate-overflow`,
      operation: 'max',
      input: lossFlags,
      output: status.candidateOverflow
    }).getCommandNodes(graph)
  );

  // Each admitted seam occupies an auxiliary vertex with two outgoing edges. Original vertex
  // degrees stay bounded by their page stride, regardless of the number of seams incident on a row.
  // Auxiliary indices are larger than all original indices and cannot be original-row parents.
  return {membership, offsets, filteredNeighbors, globalIds};
}

function addPageInputStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  pages: readonly PagedComponentPagePlan[],
  inputIncomplete: WordView
) {
  for (const page of pages) {
    if (page.inputComplete || page.inputLoss.length > 0) {
      nodes.push(
        createInputStatusNode(graph, `${id}-page-${page.pageIndex}`, page, inputIncomplete, true)
      );
    }
  }
}

function createSeamStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, rowCount, output: {status}}: SplatSemanticComponentPlan,
  seams: SeamPlan,
  seamLoss: WordView
): GPUCommandNode<Parameters> {
  const capacity = seams.leftIds.length;
  const evidence = seams.status;
  const suppliedCount = evidence.count ? 'pairCount[pairCountOffset]' : `${capacity}u`;
  const liveCount = `min(${suppliedCount}, ${capacity}u)`;
  const loss = [
    `${suppliedCount} > ${capacity}u`,
    ...(evidence.requiredCount ? [`requiredCount[requiredCountOffset] != ${liveCount}`] : []),
    ...(evidence.overflow ? ['sourceOverflow[sourceOverflowOffset] != 0u'] : []),
    ...(evidence.candidateOverflow
      ? ['sourceCandidateOverflow[sourceCandidateOverflowOffset] != 0u']
      : []),
    ...(rowCount === 0 ? [`${liveCount} != 0u`] : [])
  ].join(' || ');
  return createWGSLKernelNode(graph, {
    id: `${id}-seam-status`,
    operation: OPERATION,
    invocationCount: 1,
    bindings: [
      ...(evidence.count ? [getWGSLKernelBinding('pairCount', evidence.count)] : []),
      ...(evidence.requiredCount
        ? [getWGSLKernelBinding('requiredCount', evidence.requiredCount)]
        : []),
      ...(evidence.overflow ? [getWGSLKernelBinding('sourceOverflow', evidence.overflow)] : []),
      ...(evidence.candidateOverflow
        ? [getWGSLKernelBinding('sourceCandidateOverflow', evidence.candidateOverflow)]
        : []),
      ...(evidence.complete ? [getWGSLKernelBinding('sourceComplete', evidence.complete)] : []),
      getWGSLKernelBinding('seamLoss', seamLoss, 'read_write'),
      getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write')
    ],
    body: /* wgsl */ `
  seamLoss[seamLossOffset] = u32(${loss});
  inputIncomplete[inputIncompleteOffset] = ${
    evidence.complete ? 'u32(sourceComplete[sourceCompleteOffset] != 1u)' : '0u'
  };`
  });
}

function createResolveSeamsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {leftIds, rightIds, status: {count}}: SeamPlan,
  sortedIds: WordView,
  sortedRows: WordView,
  rowPages: WordView,
  seamEdges: WordView,
  seamLoss: WordView
): GPUCommandNode<Parameters> {
  const rowCount = sortedIds.length;
  return createWGSLKernelNode(graph, {
    id: `${id}-resolve-seams`,
    operation: OPERATION,
    invocationCount: leftIds.length,
    bindings: [
      getWGSLKernelBinding('leftIds', leftIds),
      getWGSLKernelBinding('rightIds', rightIds),
      ...(count ? [getWGSLKernelBinding('pairCount', count)] : []),
      getWGSLKernelBinding('sortedIds', sortedIds),
      getWGSLKernelBinding('sortedRows', sortedRows),
      getWGSLKernelBinding('rowPages', rowPages),
      getWGSLKernelBinding('seamEdges', seamEdges, 'read_write'),
      getWGSLKernelBinding('seamLoss', seamLoss, 'atomic')
    ],
    declarations: /* wgsl */ `
${MISSING_COMPONENT_WGSL}
${getBinarySearchWGSL('sortedIds')}
fn resolveRow(globalId: u32) -> u32 {
  if (globalId == MISSING_COMPONENT) { return MISSING_COMPONENT; }
  let first = lowerBoundSortedIds(0u, ${rowCount}u, globalId);
  if (first == ${rowCount}u || sortedIds[sortedIdsOffset + first] != globalId) {
    return MISSING_COMPONENT;
  }
  if (first + 1u < ${rowCount}u && sortedIds[sortedIdsOffset + first + 1u] == globalId) {
    return MISSING_COMPONENT;
  }
  return sortedRows[sortedRowsOffset + first];
}`,
    body: /* wgsl */ `
  let pairOffset = seamEdgesOffset + 2u * index;
  seamEdges[pairOffset] = MISSING_COMPONENT;
  seamEdges[pairOffset + 1u] = MISSING_COMPONENT;
  ${count ? 'if (index >= pairCount[pairCountOffset]) { return; }' : ''}
  let left = resolveRow(leftIds[leftIdsOffset + index]);
  let right = resolveRow(rightIds[rightIdsOffset + index]);
  if (left == MISSING_COMPONENT || right == MISSING_COMPONENT ||
      rowPages[rowPagesOffset + left] == rowPages[rowPagesOffset + right]) {
    atomicOr(&seamLoss[seamLossOffset], 1u);
    return;
  }
  seamEdges[pairOffset] = left;
  seamEdges[pairOffset + 1u] = right;`
  });
}
