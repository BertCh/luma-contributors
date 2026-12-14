// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createRankMarkovInterpolationNodes} from '../../dataframe-analysis/rank-markov/rank-markov-interpolation';
import type {GPURankMarkovProps} from './gpu-rank-markov';
import {createSortedRankNodes} from './rank-markov-sorted';

/** Ranking inputs shared by dense and sparse transitions. @internal */
export type RankMarkovRankingProps = Pick<
  GPURankMarkovProps,
  'values' | 'periodCount' | 'mask' | 'tieOrder' | 'missingPanel' | 'mode'
> & {output: Pick<GPURankMarkovProps['output'], 'ranks' | 'mobility'>};

/** Writes the rank panel and returns the class panel consumed by either transition route. @internal */
export function createRankMarkovRankNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: RankMarkovRankingProps,
  rankingMethod: 'pairwise' | 'sorted'
) {
  const rows = props.values.length / props.periodCount;
  const ranks = props.output.ranks;
  const valid = createTransientView(graph, `${id}-complete-cases`, 'uint32', rows);
  const values =
    props.missingPanel === 'interpolate'
      ? createTransientView(graph, `${id}-interpolated-values`, 'float32', props.values.length)
      : props.values;
  const classes =
    props.mode === 'geographic-rank'
      ? createTransientView(graph, `${id}-occupants`, 'uint32', ranks.length)
      : ranks;
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (props.missingPanel === 'interpolate') {
    nodes.push(
      ...createRankMarkovInterpolationNodes(
        graph,
        id,
        props.values,
        props.periodCount,
        props.mask,
        valid,
        values
      )
    );
  } else
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-complete`,
        operation: 'GPURankMarkov',
        variant: 'complete-cases',
        invocationCount: rows,
        bindings: [
          {name: 'values', view: props.values, type: 'f32', access: 'read'},
          ...(props.mask
            ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
            : []),
          {name: 'valid', view: valid, type: 'u32', access: 'read_write'}
        ],
        body: `valid[validOffset + index] = ${props.mask ? 'select(0u, 1u, mask[maskOffset + index] != 0u)' : '1u'};`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-exclude-incomplete`,
        operation: 'GPURankMarkov',
        variant: 'exclude-incomplete',
        invocationCount: ranks.length,
        bindings: [
          {name: 'values', view: props.values, type: 'f32', access: 'read'},
          {name: 'valid', view: valid, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations: IS_FINITE_BITS_WGSL,
        body: `if (!isFiniteBits(values[valuesOffset + index])) { atomicStore(&valid[validOffset + index % ${rows}u], 0u); }`
      })
    );
  if (rankingMethod === 'sorted')
    nodes.push(...createSortedRankNodes(graph, id, props, values, valid));
  else
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-rank`,
        operation: 'GPURankMarkov',
        variant: 'rank',
        invocationCount: ranks.length,
        bindings: [
          {name: 'values', view: values, type: 'f32', access: 'read'},
          {name: 'valid', view: valid, type: 'u32', access: 'read'},
          {name: 'ranks', view: ranks, type: 'u32', access: 'read_write'}
        ],
        body: `let row = index % ${rows}u; let base = index - row; var rank = 0xffffffffu;
if (valid[validOffset + row] != 0u) { rank = 0u; let value = values[valuesOffset + index];
  for (var other = 0u; other < ${rows}u; other++) { let candidate = values[valuesOffset + base + other];
    ${
      props.tieOrder === 'average'
        ? `if (valid[validOffset + other] != 0u) {
      // Twice the average of ranks [greater, greater + equal - 1].
      rank += select(0u, 2u, candidate > value) + u32(candidate == value && other != row);
    }`
        : `if (valid[validOffset + other] != 0u && (candidate > value || (candidate == value && other ${props.tieOrder === 'row-id' ? '<' : '>'} row))) { rank++; }`
    }
  }
}
ranks[ranksOffset + index] = rank;`
      })
    );
  if (props.mode === 'geographic-rank') {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-clear-occupants`,
        operation: 'GPURankMarkov',
        variant: 'clear-occupants',
        invocationCount: ranks.length,
        bindings: [{name: 'classes', view: classes, type: 'u32', access: 'read_write'}],
        body: 'classes[classesOffset + index] = 0xffffffffu;'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-occupants`,
        operation: 'GPURankMarkov',
        variant: 'occupants',
        invocationCount: ranks.length,
        bindings: [
          {name: 'ranks', view: ranks, type: 'u32', access: 'read'},
          {name: 'classes', view: classes, type: 'u32', access: 'read_write'}
        ],
        body: `let row = index % ${rows}u; let rank = ranks[ranksOffset + index];
if (rank < ${rows}u) { classes[classesOffset + index - row + rank] = row; }`
      })
    );
  }
  return {nodes, classes};
}
