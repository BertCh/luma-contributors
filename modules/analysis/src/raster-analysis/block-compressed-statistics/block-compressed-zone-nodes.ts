// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  BLOCK_COMPRESSED_STATISTICS_LEAF_SIZE,
  BLOCK_COMPRESSED_STATISTICS_SUMMARY_WORDS,
  BLOCK_COMPRESSED_ZONE_LEAF_BODY,
  BLOCK_COMPRESSED_ZONE_LEAF_DECLARATIONS,
  BLOCK_COMPRESSED_ZONE_OUTPUT_BODY,
  BLOCK_COMPRESSED_ZONE_OUTPUT_DECLARATIONS,
  BLOCK_COMPRESSED_ZONE_PARENT_BODY,
  BLOCK_COMPRESSED_ZONE_PARENT_DECLARATIONS,
  BLOCK_COMPRESSED_ZONE_QUERY_BODY,
  BLOCK_COMPRESSED_ZONE_QUERY_DECLARATIONS
} from './block-compressed-statistics-kernels';
import {BLOCK_COMPRESSED_STATISTICS_OPERATION} from './block-compressed-statistics-parameters';

/** @internal One contiguous scratch range per level of the complete-pair hierarchy. */
export type BlockCompressedZoneLayout = {
  levels: {offset: number; length: number}[];
  summaryWordCount: number;
  resultWordCount: number;
};

/** @internal */
export function getBlockCompressedZoneLayout(
  membershipCount: number,
  zoneCount: number
): BlockCompressedZoneLayout {
  const levels: BlockCompressedZoneLayout['levels'] = [];
  let summaryCount = 0;
  for (
    let length = Math.floor(membershipCount / BLOCK_COMPRESSED_STATISTICS_LEAF_SIZE);
    length > 0;
    length = Math.floor(length / 2)
  ) {
    levels.push({offset: summaryCount, length});
    summaryCount += length;
  }
  return {
    levels,
    summaryWordCount: summaryCount * BLOCK_COMPRESSED_STATISTICS_SUMMARY_WORDS,
    resultWordCount: zoneCount * BLOCK_COMPRESSED_STATISTICS_SUMMARY_WORDS
  };
}

/** @internal */
export function getBlockCompressedZoneNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    layout: BlockCompressedZoneLayout;
    width: number;
    cellCount: number;
    blockColumns: number;
    zoneOffsets: GraphDataView<'uint32'>;
    cellIndices: GraphDataView<'uint32'>;
    codecBindings: readonly WGSLKernelBinding[];
    outputBindings: readonly WGSLKernelBinding[];
  }
): GPUCommandNode<Parameters>[] {
  const {id, layout, zoneOffsets, cellIndices} = props;
  const operation = BLOCK_COMPRESSED_STATISTICS_OPERATION;
  const zoneCount = zoneOffsets.length - 1;
  // A zero-leaf range pass never loads a summary. Borrow a read-only binding in that case.
  const summaries =
    layout.summaryWordCount > 0
      ? createTransientView(graph, `${id}-summaries`, 'uint32', layout.summaryWordCount)
      : zoneOffsets;
  const zoneResults = createTransientView(
    graph,
    `${id}-zone-results`,
    'uint32',
    layout.resultWordCount
  );
  const membershipBindings: WGSLKernelBinding[] = [
    ...props.codecBindings,
    // Empty membership views may end at the allocation boundary. No ranges can read a
    // membership in this case, so borrow the already-bound offsets as a readable placeholder.
    {
      name: 'cellIndices',
      view: cellIndices.length ? cellIndices : zoneOffsets,
      type: 'u32',
      access: 'read'
    }
  ];
  const writeSummaries: WGSLKernelBinding = {
    name: 'summaries',
    view: summaries,
    type: 'u32',
    access: 'read_write'
  };
  const membershipConstants = {
    RASTER_WIDTH: props.width,
    RASTER_CELL_COUNT: props.cellCount,
    BLOCK_COLUMNS: props.blockColumns
  };
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const [levelIndex, level] of layout.levels.entries()) {
    if (levelIndex === 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-leaves`,
          operation,
          variant: 'zonal-leaves',
          invocationCount: level.length,
          bindings: [...membershipBindings, writeSummaries],
          constants: membershipConstants,
          declarations: BLOCK_COMPRESSED_ZONE_LEAF_DECLARATIONS,
          body: BLOCK_COMPRESSED_ZONE_LEAF_BODY
        })
      );
    } else {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-level-${levelIndex}`,
          operation,
          variant: 'zonal-parents',
          invocationCount: level.length,
          bindings: [writeSummaries],
          constants: {
            CHILD_OFFSET: layout.levels[levelIndex - 1].offset,
            PARENT_OFFSET: level.offset
          },
          declarations: BLOCK_COMPRESSED_ZONE_PARENT_DECLARATIONS,
          body: BLOCK_COMPRESSED_ZONE_PARENT_BODY
        })
      );
    }
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-ranges`,
      operation,
      variant: 'zonal-ranges',
      invocationCount: zoneCount,
      bindings: [
        ...membershipBindings,
        {name: 'summaries', view: summaries, type: 'u32', access: 'read'},
        {name: 'zoneOffsets', view: zoneOffsets, type: 'u32', access: 'read'},
        {name: 'zoneResults', view: zoneResults, type: 'u32', access: 'read_write'}
      ],
      constants: {
        ...membershipConstants,
        MEMBERSHIP_COUNT: cellIndices.length,
        LEAF_COUNT: layout.levels[0]?.length ?? 0
      },
      declarations: BLOCK_COMPRESSED_ZONE_QUERY_DECLARATIONS,
      body: BLOCK_COMPRESSED_ZONE_QUERY_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-outputs`,
      operation,
      variant: 'zonal-outputs',
      invocationCount: zoneCount,
      bindings: [
        {name: 'summaries', view: zoneResults, type: 'u32', access: 'read'},
        ...props.outputBindings
      ],
      declarations: BLOCK_COMPRESSED_ZONE_OUTPUT_DECLARATIONS,
      body: BLOCK_COMPRESSED_ZONE_OUTPUT_BODY
    })
  );
  return nodes;
}
