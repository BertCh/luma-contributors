// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {validateGPUStorageBindingByteLength} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUVariationalHyperbolicLCSProps} from '../gpu-variational-hyperbolic-lcs';
import {VARIATIONAL_LCS_ID} from '../variational-lcs-parameters';
import {
  RANKING_PAIR_BODY,
  RANKING_PAIR_WGSL,
  RANKING_PARAMETER_WGSL,
  RANKING_PLAN_BODY,
  RANKING_PLAN_CURVE_WORDS,
  RANKING_PLAN_EMPTY_BODY,
  RANKING_PLAN_HEADER_WORDS,
  RANKING_PLAN_WGSL,
  RANKING_PUBLISH_LINES_BODY,
  RANKING_PUBLISH_VERTICES_BODY,
  RANKING_SCORE_BODY,
  RANKING_SCORE_WGSL,
  RANKING_TRACE_WGSL
} from './variational-lcs-ranking-kernels';
import {
  RANKING_CARDINALITY_FIELDS,
  RANKING_DIAGNOSTIC_FIELDS,
  type GPUVariationalLCSRanking
} from './variational-lcs-ranking-parameters';

/** At most 28 bitonic compare stages plus padding and gather for 128 rows. */
const MAXIMUM_RANKING_SORT_COMMAND_NODES = 30;
/** Score, pair tests, selection plan, line and vertex publication, two status passes. */
export const MAXIMUM_RANKING_COMMAND_NODES = MAXIMUM_RANKING_SORT_COMMAND_NODES + 7;

type RankingSource = Pick<GPUVariationalHyperbolicLCSProps, 'parameters' | 'output' | 'seeds'>;
export type VariationalLCSRankingTrace = {
  traceRows: GraphDataView<'float32'>;
  pointCounts: GraphDataView<'uint32'>;
  iterationCodes: GraphDataView<'uint32'>;
};

const read = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
  name,
  view,
  type,
  access: 'read'
});
const write = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
  name,
  view,
  type,
  access: 'read_write'
});

/** Keep constructor overlap checks aligned with the actual caller bindings of each dispatch. */
export function getVariationalLCSRankingBindings(
  source: RankingSource,
  ranking: GPUVariationalLCSRanking
) {
  const {output} = ranking;
  const rankingParameters = read('rankingParameters', ranking.parameters, 'f32');
  const hasSeeds = source.seeds.length > 0;
  const canPublish =
    hasSeeds && output.sourceFeatureRows.length > 0 && output.positions.length >= 2;
  return {
    score: hasSeeds
      ? [
          read('parameters', source.parameters, 'f32'),
          read('eigenvalues', source.output.eigenvalues, 'f32')
        ]
      : [],
    pairs: hasSeeds ? [rankingParameters] : [],
    plan: [rankingParameters, read('traceValidity', source.output.status.validity, 'u32')],
    lines: [
      write('offsets', output.offsets, 'u32'),
      ...(canPublish
        ? [
            write('sourceFeatureRows', output.sourceFeatureRows, 'u32'),
            write('scores', output.scores, 'f32')
          ]
        : [])
    ],
    vertices: canPublish ? [write('rankedPositions', output.positions, 'f32')] : [],
    cardinality: RANKING_CARDINALITY_FIELDS.map(name => write(name, output.status[name], 'u32')),
    diagnostics: RANKING_DIAGNOSTIC_FIELDS.map(name => write(name, output.status[name], 'u32'))
  };
}

function getPlanWordCount(seedCount: number): number {
  return RANKING_PLAN_HEADER_WORDS + RANKING_PLAN_CURVE_WORDS * seedCount;
}

export function preflightVariationalLCSRanking<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  seedCount: number
): void {
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'ranking pair scratch',
    4 * seedCount ** 2,
    'use fewer seeds'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'ranking plan scratch',
    4 * getPlanWordCount(seedCount),
    'use fewer seeds'
  );
}

export function getVariationalLCSRankingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: RankingSource,
  ranking: GPUVariationalLCSRanking,
  trace: VariationalLCSRankingTrace | undefined,
  dimensions: string,
  traceShape: string,
  tracePointStride: number
): readonly GPUCommandNode<Parameters>[] {
  const {output} = ranking;
  const seedCount = source.seeds.length;
  const lineCapacity = output.sourceFeatureRows.length;
  const vertexCapacity = output.positions.length;
  const operation = VARIATIONAL_LCS_ID;
  const bindings = getVariationalLCSRankingBindings(source, ranking);
  const seedShape = /* wgsl */ `const SEED_COUNT: u32 = ${seedCount}u;`;
  const planShape = /* wgsl */ `
const LINE_CAPACITY: u32 = ${lineCapacity}u;
const VERTEX_CAPACITY: u32 = ${vertexCapacity}u;`;
  const plan = createTransientView(
    graph,
    `${id}-ranking-plan`,
    'uint32',
    getPlanWordCount(seedCount)
  );
  const planRead = read('plan', plan, 'u32');
  const planWrite = write('plan', plan, 'u32');
  const nodes: GPUCommandNode<Parameters>[] = [];

  if (trace) {
    const scoreKeys = createTransientView(graph, `${id}-ranking-keys`, 'uint32', seedCount);
    const seedRows = createTransientView(graph, `${id}-ranking-seeds`, 'uint32', seedCount);
    const issueFlags = createTransientView(graph, `${id}-ranking-issues`, 'uint32', seedCount);
    const sortedKeys = createTransientView(graph, `${id}-ranking-sorted-keys`, 'uint32', seedCount);
    const sortedSeeds = createTransientView(
      graph,
      `${id}-ranking-sorted-seeds`,
      'uint32',
      seedCount
    );
    const equivalents = createTransientView(
      graph,
      `${id}-ranking-pairs`,
      'uint32',
      seedCount * seedCount
    );
    const traceRead = read('traceRows', trace.traceRows, 'f32');
    const pointCounts = read('pointCounts', trace.pointCounts, 'u32');
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-score-curves`,
        operation,
        invocationCount: seedCount,
        bindings: [
          ...bindings.score,
          traceRead,
          pointCounts,
          read('iterationCodes', trace.iterationCodes, 'u32'),
          write('scoreKeys', scoreKeys, 'u32'),
          write('seedRows', seedRows, 'u32'),
          write('issueFlags', issueFlags, 'u32')
        ],
        declarations: dimensions + traceShape + RANKING_SCORE_WGSL,
        body: RANKING_SCORE_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-compare-curves`,
        operation,
        invocationCount: seedCount * seedCount,
        bindings: [
          ...bindings.pairs,
          traceRead,
          pointCounts,
          read('scoreKeys', scoreKeys, 'u32'),
          write('equivalents', equivalents, 'u32')
        ],
        declarations: seedShape + traceShape + RANKING_PAIR_WGSL,
        body: RANKING_PAIR_BODY
      }),
      ...new GPUSort({
        id: `${id}-sort-curves`,
        algorithm: 'bitonic',
        direction: 'descending',
        keys: scoreKeys,
        values: seedRows,
        outputKeys: sortedKeys,
        outputValues: sortedSeeds
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-select-curves`,
        operation,
        // contract-allow: single-invocation optional reference ranking visits at most GPU_VARIATIONAL_LCS_RANKING_MAXIMUM_SEED_COUNT = 128 sorted seeds and compares each with earlier representatives in a precomputed pair table.
        invocationCount: 1,
        bindings: [
          ...bindings.plan,
          planWrite,
          pointCounts,
          read('sortedKeys', sortedKeys, 'u32'),
          read('sortedSeeds', sortedSeeds, 'u32'),
          read('equivalents', equivalents, 'u32'),
          read('issueFlags', issueFlags, 'u32')
        ],
        declarations: seedShape + planShape + RANKING_PARAMETER_WGSL + RANKING_PLAN_WGSL,
        body: RANKING_PLAN_BODY
      })
    );
    if (bindings.vertices.length > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-ranked-vertices`,
          operation,
          invocationCount: Math.min(seedCount, lineCapacity) * tracePointStride,
          bindings: [planRead, traceRead, ...bindings.vertices],
          declarations: traceShape + RANKING_PLAN_WGSL + RANKING_TRACE_WGSL,
          body: RANKING_PUBLISH_VERTICES_BODY
        })
      );
    }
  } else {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-select-empty-curves`,
        operation,
        invocationCount: 1,
        bindings: [...bindings.plan, planWrite],
        declarations: RANKING_PARAMETER_WGSL + RANKING_PLAN_WGSL,
        body: RANKING_PLAN_EMPTY_BODY
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-ranked-lines`,
      operation,
      invocationCount: bindings.vertices.length > 0 ? Math.min(seedCount, lineCapacity) : 1,
      bindings: [planRead, ...bindings.lines],
      declarations: RANKING_PLAN_WGSL,
      body:
        bindings.vertices.length > 0 ? RANKING_PUBLISH_LINES_BODY : 'offsets[offsetsOffset] = 0u;'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-ranked-cardinality`,
      operation,
      invocationCount: 1,
      bindings: [planRead, ...bindings.cardinality],
      declarations: RANKING_PLAN_WGSL,
      body: getRankingStatusBody(RANKING_CARDINALITY_FIELDS)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-ranked-diagnostics`,
      operation,
      invocationCount: 1,
      bindings: [planRead, ...bindings.diagnostics],
      declarations: RANKING_PLAN_WGSL,
      body: getRankingStatusBody(RANKING_DIAGNOSTIC_FIELDS)
    })
  );
  return nodes;
}

function getRankingStatusBody(fields: readonly string[]): string {
  return fields.map(name => `${name}[${name}Offset] = plan[planOffset + plan_${name}];`).join('\n');
}
