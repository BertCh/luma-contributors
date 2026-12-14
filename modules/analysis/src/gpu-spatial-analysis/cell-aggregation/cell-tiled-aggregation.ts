// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createCellAggregation, type GPUCellAggregationProps} from './gpu-cell-aggregation';
import {createCellLevelKernelNode} from './cell-level-kernel';
import {getTiledKeyUnionNodes} from '../../analysis-core/kernels/tiled-key-union';
import {getGraphViewChunks} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getFixedPointWGSL, ORDERED_KEY_WGSL} from '../../analysis-core/kernels/cell-key-wgsl';
import {CELL_SUM_GUARD_WGSL, type GPUCellTable, type CellTableSumAccumulator} from './cell-table';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import type {
  WGSLKernelBinding,
  WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Fixed-width local sorts followed by an exact union of all local cell keys and integer sums. */
export function getTiledCellAggregationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUCellAggregationProps,
  id: string,
  tileLength: number,
  sumScale: number,
  extraCounts: readonly GraphDataView<'uint32'>[] = []
): GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  // Keep all caller columns out of read-only working bindings: disjoint columns may share
  // one physical buffer, whose read-only and writable storage usages cannot coexist.
  const callerOutput = props.output;
  const stagedOutput: GPUCellTable = {...callerOutput};
  const columns = [
    ['cells', 'cells'],
    ['rowCount', 'counts'],
    ['fixedPointSum', 'sums'],
    ['sum', 'sumValues'],
    ['minimum', 'minimums'],
    ['maximum', 'maximums']
  ] as const;
  for (const [field, resourceName] of columns) {
    const view = callerOutput[field];
    if (view)
      Object.assign(stagedOutput, {
        [field]: createTransientView(
          graph,
          `${id}-working-${resourceName}`,
          view.format,
          view.length
        )
      });
  }
  props = {...props, output: stagedOutput};

  const read = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const kernel = (
    properties: Omit<WGSLKernelProps<Parameters>, 'operation'>,
    destinationRowBase = 0
  ) => {
    const result = createCellLevelKernelNode(
      graph,
      {...properties, operation: 'GPUCellAggregation'},
      {CAPACITY: props.output.cells.length, DESTINATION_ROW_BASE: destinationRowBase}
    );
    nodes.push(...result.uploads, result.node);
  };
  const rows = (props.positions ?? props.cells)!;
  const wantsSum = Boolean(props.output.fixedPointSum || props.output.sum);
  const tables: GPUCellTable[] = [];
  const accumulators: CellTableSumAccumulator[] = [];
  for (let tileIndex = 0; tileIndex < Math.ceil(rows.length / tileLength); tileIndex++) {
    const tileId = `${id}-tile-${tileIndex}`;
    const begin = tileIndex * tileLength;
    const end = Math.min(begin + tileLength, rows.length);
    const inputs: {
      positions?: GraphDataView<'float32x2'>;
      cells?: GraphDataView<'uint32x2'>;
      values?: GraphDataView<'float32'>;
      mask?: GraphDataView<'uint32'>;
    } = {};
    for (const [name, source] of [
      ['positions', props.positions],
      ['cells', props.cells],
      ['values', props.values],
      ['mask', props.mask]
    ] as const) {
      if (!source) continue;
      const destination = createTransientView(
        graph,
        `${tileId}-${name}`,
        source.format,
        tileLength
      );
      Object.assign(inputs, {[name]: destination});
      const components = source.rowByteLength / 4;
      kernel({
        id: `${tileId}-${name}-pad`,
        invocationCount: tileLength,
        bindings: [write('destination', destination)],
        body: Array.from(
          {length: components},
          (_, component) =>
            `destination[destinationOffset + ${components}u * index + ${component}u] = ${name === 'mask' ? '0u' : name === 'cells' ? '0xffffffffu' : '0x7fc00000u'};`
        ).join('\n')
      });
      let sourceBegin = 0;
      for (const [chunkIndex, chunk] of getGraphViewChunks(source).entries()) {
        const sourceEnd = sourceBegin + chunk.length;
        const first = Math.max(begin, sourceBegin);
        const last = Math.min(end, sourceEnd);
        if (first < last) {
          const span = graph.createDataView(chunk.buffer, {
            format: chunk.format,
            length: last - first,
            byteOffset: chunk.byteOffset + (first - sourceBegin) * chunk.rowByteLength
          });
          kernel(
            {
              id: `${tileId}-${name}-gather-${chunkIndex}`,
              invocationCount: last - first,
              bindings: [read('source', span), write('destination', destination)],
              body: Array.from(
                {length: components},
                (_, component) =>
                  `destination[destinationOffset + ${components}u * (DESTINATION_ROW_BASE + index) + ${component}u] = source[sourceOffset + ${components}u * index + ${component}u];`
              ).join('\n')
            },
            first - begin
          );
        }
        sourceBegin = sourceEnd;
      }
    }
    const table: GPUCellTable = {
      cells: createTransientView(graph, `${tileId}-cells-out`, 'uint32x2', tileLength),
      rowCount: createTransientView(graph, `${tileId}-counts-out`, 'uint32', tileLength),
      ...(wantsSum
        ? {fixedPointSum: createTransientView(graph, `${tileId}-sums-out`, 'uint32x2', tileLength)}
        : {}),
      ...(props.output.minimum
        ? {minimum: createTransientView(graph, `${tileId}-minimums-out`, 'float32', tileLength)}
        : {}),
      ...(props.output.maximum
        ? {maximum: createTransientView(graph, `${tileId}-maximums-out`, 'float32', tileLength)}
        : {}),
      status: {
        count: createTransientView(graph, `${tileId}-count`, 'uint32', 1),
        overflow: createTransientView(graph, `${tileId}-overflow`, 'uint32', 1),
        candidateOverflow: createTransientView(graph, `${tileId}-candidate-overflow`, 'uint32', 1)
      }
    };
    const sumAccumulator = wantsSum
      ? {
          guards: createTransientView(graph, `${tileId}-sum-guards`, 'uint32', tileLength),
          rowOverflow: createTransientView(graph, `${tileId}-row-overflow`, 'uint32', tileLength)
        }
      : undefined;
    if (sumAccumulator) accumulators.push(sumAccumulator);
    nodes.push(
      ...createCellAggregation({
        ...props,
        ...inputs,
        id: tileId,
        scratchTileSize: undefined,
        scratchMode: 'packed',
        output: table,
        sumAccumulator
      }).getCommandNodes(graph)
    );
    tables.push(table);
  }
  const union = getTiledKeyUnionNodes(
    graph,
    `${id}-union`,
    tables.map(table => ({keys: table.cells, counts: table.rowCount, count: table.status.count})),
    {keys: props.output.cells, counts: props.output.rowCount},
    {
      count: props.output.status.count,
      overflow: props.output.status.overflow,
      ...(props.output.status.requiredCount
        ? {requiredCount: props.output.status.requiredCount}
        : {})
    },
    extraCounts
  );
  nodes.push(...union.nodes);
  const output = props.output;
  const sums = wantsSum
    ? (output.fixedPointSum ??
      createTransientView(graph, `${id}-merged-sums`, 'uint32x2', output.cells.length))
    : undefined;
  if (sums) {
    // Guard words above the merged 64-bit sums detect a total outside the signed range.
    const guards = createTransientView(graph, `${id}-merged-sum-guards`, 'uint32', sums.length);
    const sumFlag = createTransientView(graph, `${id}-merged-sum-overflow`, 'uint32', 1);
    kernel({
      id: `${id}-sums-clear`,
      invocationCount: sums.length,
      bindings: [write('sums', sums), write('guards', guards), write('sumFlag', sumFlag)],
      body: `sums[sumsOffset + 2u * index] = 0u; sums[sumsOffset + 2u * index + 1u] = 0u;
  guards[guardsOffset + index] = 0u;
  if (index == 0u) { sumFlag[sumFlagOffset] = 0u; }`
    });
    for (const [tileIndex, table] of tables.entries()) {
      kernel({
        id: `${id}-sums-merge-${tileIndex}`,
        invocationCount: tileLength,
        bindings: [
          read('tileCounts', table.rowCount),
          read('rank', union.ranks[tileIndex]),
          read('sourceSums', table.fixedPointSum!),
          read('sourceGuards', accumulators[tileIndex].guards),
          write('sums', sums),
          write('guards', guards)
        ],
        declarations: CELL_SUM_GUARD_WGSL,
        body: `let destination = rank[rankOffset + index];
  if (tileCounts[tileCountsOffset + index] == 0u || destination >= CAPACITY) { return; }
  let previous = vec3u(guards[guardsOffset + destination], sums[sumsOffset + 2u * destination + 1u], sums[sumsOffset + 2u * destination]);
  let contribution = vec3u(sourceGuards[sourceGuardsOffset + index], sourceSums[sourceSumsOffset + 2u * index + 1u], sourceSums[sourceSumsOffset + 2u * index]);
  let combined = cellAddI96(previous, contribution);
  guards[guardsOffset + destination] = combined.x;
  sums[sumsOffset + 2u * destination] = combined.z;
  sums[sumsOffset + 2u * destination + 1u] = combined.y;`
      });
      // Only row clamps belonging to retained union keys affect the published sum status.
      kernel({
        id: `${id}-sums-flag-${tileIndex}`,
        invocationCount: tileLength,
        bindings: [
          read('rank', union.ranks[tileIndex]),
          read('tileCounts', table.rowCount),
          read('rowOverflow', accumulators[tileIndex].rowOverflow),
          {name: 'sumFlag', view: sumFlag, type: 'atomic<u32>', access: 'read_write'}
        ],
        body: `let destination = rank[rankOffset + index];
  if (destination < CAPACITY && tileCounts[tileCountsOffset + index] != 0u && rowOverflow[rowOverflowOffset + index] != 0u) {
    atomicOr(&sumFlag[sumFlagOffset], 1u);
  }`
      });
    }
    kernel({
      id: `${id}-sums-saturate`,
      invocationCount: sums.length,
      bindings: [
        read('guards', guards),
        write('sums', sums),
        {name: 'sumFlag', view: sumFlag, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: CELL_SUM_GUARD_WGSL,
      body: `let guardWord = guards[guardsOffset + index];
  if (cellIsI64Overflow(guardWord, sums[sumsOffset + 2u * index + 1u])) {
    let saturated = cellGetSaturatedI64(guardWord);
    sums[sumsOffset + 2u * index] = saturated.y;
    sums[sumsOffset + 2u * index + 1u] = saturated.x;
    atomicOr(&sumFlag[sumFlagOffset], 1u);
  }`
    });
    if (callerOutput.status.sumOverflow)
      kernel({
        id: `${id}-sum-status`,
        invocationCount: 1,
        bindings: [
          read('sumFlag', sumFlag),
          write('sumOverflowOut', callerOutput.status.sumOverflow)
        ],
        body: 'sumOverflowOut[sumOverflowOutOffset] = select(0u, 1u, sumFlag[sumFlagOffset] != 0u);'
      });
    if (output.sum)
      kernel({
        id: `${id}-sums-finish`,
        invocationCount: sums.length,
        bindings: [read('sums', sums), write('values', output.sum, 'f32')],
        declarations: `${getFixedPointWGSL(sumScale)}\n${SCALED_QUOTIENT_WGSL}`,
        // Exponent-scaled quotient: a division by SUM_SCALE may compile as a multiplication by a
        // subnormal reciprocal, flushed to zero, for scales above 2^126.
        body: 'values[valuesOffset + index] = getScaledQuotient(cellI64ToF32(vec2u(sums[sumsOffset + 2u * index + 1u], sums[sumsOffset + 2u * index])), SUM_SCALE, 1.0, 0);'
      });
  }
  for (const [field, resourceName] of [
    ['minimum', 'minimums'],
    ['maximum', 'maximums']
  ] as const) {
    const destination = output[field];
    if (!destination) continue;
    const ordered = createTransientView(
      graph,
      `${id}-${resourceName}-keys`,
      'uint32',
      destination.length
    );
    const minimum = field === 'minimum';
    kernel({
      id: `${id}-${resourceName}-clear`,
      invocationCount: destination.length,
      bindings: [write('ordered', ordered)],
      body: `ordered[orderedOffset + index] = ${minimum ? '0xffffffffu' : '0u'};`
    });
    for (const [tileIndex, table] of tables.entries())
      kernel({
        id: `${id}-${resourceName}-merge-${tileIndex}`,
        invocationCount: tileLength,
        bindings: [
          read('tileCounts', table.rowCount),
          read('rank', union.ranks[tileIndex]),
          read('sourceValues', table[field]!, 'f32'),
          write('ordered', ordered)
        ],
        declarations: ORDERED_KEY_WGSL,
        body: `let destination = rank[rankOffset + index];
  if (tileCounts[tileCountsOffset + index] != 0u && destination < CAPACITY) {
    ordered[orderedOffset + destination] = ${minimum ? 'min' : 'max'}(ordered[orderedOffset + destination], getOrderedKey(sourceValues[sourceValuesOffset + index]));
  }`
      });
    kernel({
      id: `${id}-${resourceName}-finish`,
      invocationCount: destination.length,
      bindings: [
        read('ordered', ordered),
        read('counts', output.rowCount),
        write('values', destination, 'f32')
      ],
      declarations: ORDERED_KEY_WGSL,
      body: 'values[valuesOffset + index] = select(getNaN(), decodeOrderedKey(ordered[orderedOffset + index]), counts[countsOffset + index] != 0u);'
    });
  }
  for (const [field, resourceName] of columns) {
    const source = stagedOutput[field];
    const destination = callerOutput[field];
    if (!source || !destination) continue;
    const components = source.rowByteLength / 4;
    kernel({
      id: `${id}-publish-${resourceName}`,
      invocationCount: source.length,
      bindings: [read('source', source), write('destination', destination)],
      body: Array.from(
        {length: components},
        (_, component) =>
          `destination[destinationOffset + ${components}u * index + ${component}u] = source[sourceOffset + ${components}u * index + ${component}u];`
      ).join('\n')
    });
  }
  if (callerOutput.status.sumOverflow && !sums)
    kernel({
      id: `${id}-sum-status`,
      invocationCount: 1,
      bindings: [write('sumOverflowOut', callerOutput.status.sumOverflow)],
      body: 'sumOverflowOut[sumOverflowOutOffset] = 0u;'
    });
  if (callerOutput.status.candidateOverflow)
    kernel({
      id: `${id}-candidate-status`,
      invocationCount: 1,
      bindings: [write('candidateOverflowOut', callerOutput.status.candidateOverflow)],
      body: 'candidateOverflowOut[candidateOverflowOutOffset] = 0u;'
    });
  return nodes;
}
