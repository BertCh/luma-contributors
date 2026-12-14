// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateMaximumCount} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPULabelConflictGraphProps} from './gpu-label-conflict-graph';
import {
  CELL_ENTRIES_PER_BOX,
  COUNT_PAIRS_WGSL,
  GET_LAST_RIGHT_WGSL,
  GET_PARTIAL_ROW_DECLARATIONS_WGSL,
  GET_PARTIAL_ROW_WGSL,
  GET_RETAINED_ROWS_WGSL,
  GRID_PARAMETER_WGSL,
  MISSING_WGSL,
  PREPARE_BODY_WGSL,
  PREPARE_DECLARATIONS_WGSL,
  PUBLISH_EDGES_WGSL,
  PUBLISH_OFFSETS_WGSL,
  VISIT_COUNT_DECLARATIONS_WGSL,
  VISIT_COUNT_WGSL,
  VISIT_DECLARATIONS_WGSL,
  WRITE_EDGES_WGSL
} from './label-conflict-graph-kernels';
import {LABEL_CONFLICT_GRAPH_OPERATION} from './label-conflict-graph-parameters';

const VISIT_WORKGROUP_SIZE = 256;

type LabelConflictGraphPlan = {
  id: string;
  inputs: Pick<GPULabelConflictGraphProps, 'boxes' | 'featureIds' | 'parameters'>;
  output: GPULabelConflictGraphProps['output'];
  storedCapacity: number;
};

export function getLabelConflictGraphNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, inputs, output, storedCapacity}: LabelConflictGraphPlan
): GPUCommandNode<Parameters>[] {
  const {boxes, featureIds, parameters} = inputs;
  const {leftRows, rightRows, degrees, offsets, neighbors, status} = output;
  const rowCount = boxes.length;
  const entryCount = rowCount * CELL_ENTRIES_PER_BOX;
  const visitEntryCount = entryCount + rowCount;
  const visitConstants = {ENTRY_COUNT: entryCount, ROW_COUNT: rowCount};
  const operation = LABEL_CONFLICT_GRAPH_OPERATION;
  const retainsPairs = storedCapacity > 0;

  // Preflight the widest pass before declaring any graph-owned scratch views.
  validateMaximumCount(
    id,
    `${retainsPairs ? 'emit-directed-edges' : 'publish-status'} storage bindings (maxStorageBuffersPerShaderStage)`,
    retainsPairs ? 8 : 7,
    graph.device.limits.maxStorageBuffersPerShaderStage
  );

  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const kernel = (
    variant: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) => createWGSLKernelNode(graph, {...props, id: `${id}-${variant}`, operation, variant});
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const atomic = (name: string, view: GraphDataView<'uint32'>) =>
    ({name, view, type: 'atomic<u32>', access: 'read_write'}) as const;
  const fill = (name: string, view: GraphDataView<'uint32'>, value = '0u') =>
    createFillNode(graph, {id: `${id}-${name}`, operation, view, type: 'u32', value});
  const scan = (
    name: string,
    input: GraphDataView<'uint32'>,
    destination: GraphDataView<'uint32'>
  ) => new GPUScan({id: `${id}-${name}`, input, output: destination}).getCommandNodes(graph);

  const boxWords = {name: 'boxes', view: boxes, type: 'u32', access: 'read'} as const;
  const parameterWords = {
    name: 'parameters',
    view: parameters,
    type: 'u32',
    access: 'read'
  } as const;
  const pairOffsets = scratch('pair-offsets', rowCount + 1);
  const nodes = [fill('clear-invalid-count', status.invalidCount)];

  if (rowCount === 0) {
    return [...nodes, fill('clear-pair-offsets', pairOffsets), ...publishEmpty()];
  }

  const boxIndexStates = scratch('box-index-states', rowCount);
  const cellKeys = scratch('cell-keys', entryCount);
  const cellEntries = scratch('cell-entries', entryCount);
  const sortedCellKeys = scratch('sorted-cell-keys', entryCount);
  const sortedCellEntries = scratch('sorted-cell-entries', entryCount);
  const visitCounts = scratch('visit-counts', visitEntryCount + 1);
  const visitOffsets = scratch('visit-offsets', visitEntryCount + 1);
  const pairCounts = scratch('pair-counts', rowCount + 1);

  // Sorting is stable, so each cell lists its candidate entries in ascending row order.
  nodes.push(
    kernel('prepare-cell-entries', {
      invocationCount: rowCount,
      bindings: [
        boxWords,
        read('featureIds', featureIds),
        parameterWords,
        write('boxIndexStates', boxIndexStates),
        write('cellKeys', cellKeys),
        write('cellEntries', cellEntries),
        atomic('invalidCount', status.invalidCount)
      ],
      declarations: PREPARE_DECLARATIONS_WGSL,
      body: PREPARE_BODY_WGSL
    }),
    ...new GPUSort({
      id: `${id}-sort-cell-entries`,
      keys: cellKeys,
      values: cellEntries,
      outputKeys: sortedCellKeys,
      outputValues: sortedCellEntries,
      keyBits: 31
    }).getCommandNodes(graph),
    kernel('count-visits', {
      invocationCount: visitEntryCount + 1,
      bindings: [
        read('sortedCellKeys', sortedCellKeys),
        read('boxIndexStates', boxIndexStates),
        write('visitCounts', visitCounts)
      ],
      declarations: VISIT_COUNT_DECLARATIONS_WGSL,
      constants: visitConstants,
      body: VISIT_COUNT_WGSL
    }),
    ...scan('scan-visits', visitCounts, visitOffsets),
    fill('clear-pair-counts', pairCounts)
  );

  // The scan flattens both cell suffixes and fallback rows into one indirect dispatch.
  // Each unordered row pair has either at most 16 cell visits or at most two fallback visits.
  const maximumVisits = ((rowCount * (rowCount - 1)) / 2) * CELL_ENTRIES_PER_BOX;
  const dispatch =
    maximumVisits > 0
      ? createWGSLActiveCountDispatch(graph, {
          id: `${id}-dispatch-visits`,
          operation,
          count: visitOffsets,
          countRow: visitEntryCount,
          maximumItemCount: maximumVisits,
          workgroupSize: VISIT_WORKGROUP_SIZE
        })
      : undefined;
  const visit = {
    invocationCount: maximumVisits,
    workgroupSize: VISIT_WORKGROUP_SIZE,
    condition: dispatch?.condition,
    declarations: VISIT_DECLARATIONS_WGSL,
    constants: visitConstants
  };
  const visitBindings = [
    read('visitOffsets', visitOffsets),
    read('sortedCellEntries', sortedCellEntries),
    read('boxIndexStates', boxIndexStates),
    boxWords,
    read('featureIds', featureIds)
  ];
  if (dispatch) {
    nodes.push(
      dispatch.updateNode,
      kernel('count-pairs', {
        ...visit,
        bindings: [...visitBindings, atomic('pairCounts', pairCounts)],
        body: COUNT_PAIRS_WGSL
      })
    );
  }
  nodes.push(...scan('scan-pairs', pairCounts, pairOffsets));

  if (retainsPairs) {
    const retention = scratch('retention', 3);
    const partialFlags = scratch('partial-flags', rowCount + 1);
    const partialOffsets = scratch('partial-offsets', rowCount + 1);
    const cursors = scratch('cursors', rowCount);
    const directedKeys = scratch('directed-keys', 2 * storedCapacity);
    const rowBits = Math.max(1, Math.ceil(Math.log2(rowCount)));

    // An exclusive scan assigns each left row a deterministic interval. At most one row is
    // partially retained. Rank its right endpoints using a single parallel scan of the boxes.
    nodes.push(
      kernel('find-retained-left', {
        invocationCount: 1,
        bindings: [read('pairOffsets', pairOffsets), write('retention', retention)],
        declarations:
          MISSING_WGSL +
          getBinarySearchWGSL('pairOffsets') +
          'override ROW_COUNT: u32; override PAIR_CAPACITY: u32;',
        constants: {ROW_COUNT: rowCount, PAIR_CAPACITY: storedCapacity},
        body: GET_RETAINED_ROWS_WGSL
      }),
      kernel('rank-partial-row', {
        invocationCount: rowCount + 1,
        bindings: [
          read('retention', retention),
          read('boxIndexStates', boxIndexStates),
          boxWords,
          read('featureIds', featureIds),
          read('pairOffsets', pairOffsets),
          write('partialFlags', partialFlags),
          write('cursors', cursors)
        ],
        declarations: GET_PARTIAL_ROW_DECLARATIONS_WGSL + 'override ROW_COUNT: u32;',
        constants: {ROW_COUNT: rowCount},
        body: GET_PARTIAL_ROW_WGSL
      }),
      ...scan('scan-partial-row', partialFlags, partialOffsets),
      kernel('find-retained-right', {
        invocationCount: 1,
        bindings: [read('partialOffsets', partialOffsets), write('retention', retention)],
        declarations: getBinarySearchWGSL('partialOffsets') + 'override ROW_COUNT: u32;',
        constants: {ROW_COUNT: rowCount},
        body: GET_LAST_RIGHT_WGSL
      }),
      fill('clear-directed-keys', directedKeys, '0xffffffffu'),
      kernel('emit-directed-edges', {
        ...visit,
        bindings: [
          ...visitBindings,
          read('retention', retention),
          atomic('cursors', cursors),
          write('directedKeys', directedKeys)
        ],
        declarations: visit.declarations + 'override ROW_BITS: u32;',
        constants: {...visit.constants, ROW_BITS: rowBits},
        body: WRITE_EDGES_WGSL
      })
    );

    const sortedDirectedKeys = scratch('sorted-directed-keys', 2 * storedCapacity);
    const sortedDirectedPayload = scratch('sorted-directed-payload', 2 * storedCapacity);
    nodes.push(
      ...new GPUSort({
        id: `${id}-sort-directed-edges`,
        keys: directedKeys,
        values: directedKeys,
        outputKeys: sortedDirectedKeys,
        outputValues: sortedDirectedPayload,
        keyBits: 2 * rowBits + 1
      }).getCommandNodes(graph),
      publishStatus(),
      kernel('publish-offsets', {
        invocationCount: rowCount,
        bindings: [
          read('sortedDirectedKeys', sortedDirectedKeys),
          read('count', status.count),
          write('offsets', offsets),
          write('degrees', degrees)
        ],
        declarations: getBinarySearchWGSL('sortedDirectedKeys') + 'override ROW_BITS: u32;',
        constants: {ROW_BITS: rowBits},
        body: PUBLISH_OFFSETS_WGSL
      }),
      kernel('publish-edges', {
        invocationCount: 2 * storedCapacity,
        bindings: [
          read('sortedDirectedKeys', sortedDirectedKeys),
          read('count', status.count),
          read('pairOffsets', pairOffsets),
          read('offsets', offsets),
          write('neighbors', neighbors),
          write('leftRows', leftRows),
          write('rightRows', rightRows)
        ],
        declarations: 'override ROW_BITS: u32;',
        constants: {ROW_BITS: rowBits},
        body: PUBLISH_EDGES_WGSL
      })
    );
    return nodes;
  }
  return [...nodes, ...publishEmpty()];

  function publishEmpty() {
    return [
      publishStatus(),
      fill('publish-empty-offsets', offsets),
      fill('publish-empty-degrees', degrees)
    ];
  }

  function publishStatus() {
    return kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        read('pairOffsets', pairOffsets),
        parameterWords,
        read('invalidCount', status.invalidCount),
        write('count', status.count),
        write('requiredCount', status.requiredCount),
        write('overflow', status.overflow),
        write('complete', status.complete)
      ],
      declarations: GRID_PARAMETER_WGSL + 'override ROW_COUNT: u32; override PAIR_CAPACITY: u32;',
      constants: {ROW_COUNT: rowCount, PAIR_CAPACITY: storedCapacity},
      body: /* wgsl */ `
let required = pairOffsets[pairOffsetsOffset + ROW_COUNT];
let retained = min(required, PAIR_CAPACITY);
count[countOffset] = retained;
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = select(0u, 1u, retained < required);
complete[completeOffset] = select(0u, 1u,
  retained == required && invalidCount[invalidCountOffset] == 0u && parametersAreUsable());
`
    });
  }
}
