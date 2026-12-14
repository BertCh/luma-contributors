// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUVariationalHyperbolicLCSProps} from './gpu-variational-hyperbolic-lcs';
import {
  getVariationalLCSRankingNodes,
  type VariationalLCSRankingTrace
} from './ranking/variational-lcs-ranking-nodes';
import {
  getLCSEigenWGSL,
  VARIATIONAL_LCS_EIGEN_BODY,
  VARIATIONAL_LCS_FRAME_WGSL,
  VARIATIONAL_LCS_RIDGE_BODY,
  VARIATIONAL_LCS_RIDGE_WGSL,
  VARIATIONAL_LCS_SCATTER_WGSL,
  VARIATIONAL_LCS_TRACE_BODY,
  VARIATIONAL_LCS_TRACE_WGSL
} from './variational-lcs-kernels';
import {VARIATIONAL_LCS_ID} from './variational-lcs-parameters';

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

/** Caller-owned bindings shared between overlap validation and node declaration. */
export function getVariationalLCSCallerBindings(props: GPUVariationalHyperbolicLCSProps) {
  const {output, validity, parameters, positions, seeds} = props;
  const {eigenvalues, eigenvectors, conditionMask, lines, status} = output;
  const frame = read('parameters', parameters, 'f32');
  const eigensystem = [
    read('eigenvalues', eigenvalues, 'f32'),
    read('eigenvectors', eigenvectors, 'f32')
  ];
  const hasScatter =
    seeds.length > 0 && lines.sourceFeatureRows.length > 0 && lines.positions.length >= 2;
  return {
    eigen: [
      frame,
      read('flowPositions', positions, 'f32'),
      ...(validity ? [read('inputValidity', validity, 'u32')] : []),
      write('eigenvalues', eigenvalues, 'f32'),
      write('eigenvectors', eigenvectors, 'f32')
    ],
    ridge: [
      frame,
      ...eigensystem,
      write('conditionMask', conditionMask, 'u32'),
      write('conditionValidity', output.validity, 'u32')
    ],
    offsets: [write('offsets', lines.offsets, 'u32')],
    trace: seeds.length > 0 ? [frame, ...eigensystem, read('seeds', seeds, 'f32')] : [],
    lines: hasScatter
      ? [
          write('offsets', lines.offsets, 'u32'),
          write('sourceFeatureRows', lines.sourceFeatureRows, 'u32')
        ]
      : [],
    vertices: hasScatter ? [write('linePositions', lines.positions, 'f32')] : [],
    counts: [
      write('countOut', status.count, 'u32'),
      write('requiredCountOut', status.requiredCount, 'u32'),
      write('overflowOut', status.overflow, 'u32'),
      write('vertexCountOut', status.vertexCount, 'u32'),
      write('requiredVertexCountOut', status.requiredVertexCount, 'u32')
    ],
    iterationStatus: [
      frame,
      write('settingsValidityOut', status.validity, 'u32'),
      write('approximationOut', status.approximation, 'u32'),
      write('iterationCountOut', status.iterationCount, 'u32'),
      write('limitOut', status.iterationLimitReached, 'u32'),
      write('convergedOut', status.converged, 'u32')
    ],
    resolutionStatus: [
      ...(status.complete
        ? [
            read('convergedIn', status.converged, 'u32'),
            read('overflowIn', status.overflow, 'u32'),
            write('completeOut', status.complete, 'u32')
          ]
        : []),
      ...(status.unresolvedCount
        ? [write('unresolvedCountOut', status.unresolvedCount, 'u32')]
        : [])
    ]
  };
}

export function getVariationalLCSNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUVariationalHyperbolicLCSProps & {maximumIterations: number}
): readonly GPUCommandNode<Parameters>[] {
  const {grid, validity, output, seeds, maximumIterations} = props;
  const {lines, status} = output;
  const callerBindings = getVariationalLCSCallerBindings(props);
  const cellCount = grid.width * grid.height;
  const seedCount = seeds.length;
  const tracePointStride = 2 * maximumIterations + 1;
  const traceWordStride = 2 + 2 * tracePointStride;
  const dimensions = /* wgsl */ `
const WIDTH: u32 = ${grid.width}u;
const HEIGHT: u32 = ${grid.height}u;`;
  const traceShape = /* wgsl */ `
const MAXIMUM_ITERATIONS: u32 = ${maximumIterations}u;
const TRACE_POINT_STRIDE: u32 = ${tracePointStride}u;
const TRACE_WORD_STRIDE: u32 = ${traceWordStride}u;`;
  const sizingShape = /* wgsl */ `
const SEED_COUNT: u32 = ${seedCount}u;
const LINE_CAPACITY: u32 = ${lines.sourceFeatureRows.length}u;
const VERTEX_CAPACITY: u32 = ${lines.positions.length}u;`;
  const derivativeWords = createTransientView(graph, `${id}-derivatives`, 'float32', 5 * cellCount);
  const operation = VARIATIONAL_LCS_ID;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-eigensystem`,
      operation,
      invocationCount: cellCount,
      bindings: callerBindings.eigen,
      declarations: dimensions + getLCSEigenWGSL(Boolean(validity)),
      body: VARIATIONAL_LCS_EIGEN_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-condition-mask`,
      operation,
      invocationCount: cellCount,
      bindings: [...callerBindings.ridge, write('derivatives', derivativeWords, 'f32')],
      declarations: dimensions + VARIATIONAL_LCS_RIDGE_WGSL,
      body: VARIATIONAL_LCS_RIDGE_BODY
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-initialize-offsets`,
      operation,
      invocationCount: 1,
      bindings: callerBindings.offsets,
      body: 'offsets[offsetsOffset] = 0u;'
    })
  ];

  let iterationSummary: GraphDataView<'uint32'> | undefined;
  let unresolvedSummary: GraphDataView<'uint32'> | undefined;
  let rankingTrace: VariationalLCSRankingTrace | undefined;
  if (seedCount > 0) {
    const traceRows = createTransientView(
      graph,
      `${id}-trace-rows`,
      'float32',
      seedCount * traceWordStride
    );
    const pointCounts = createTransientView(graph, `${id}-point-counts`, 'uint32', seedCount);
    const lineFlags = createTransientView(graph, `${id}-line-flags`, 'uint32', seedCount);
    const pointEnds = createTransientView(graph, `${id}-point-ends`, 'uint32', seedCount);
    const lineRanks = createTransientView(graph, `${id}-line-ranks`, 'uint32', seedCount);
    const iterationCodes = createTransientView(graph, `${id}-iteration-codes`, 'uint32', seedCount);
    if (props.ranking) rankingTrace = {traceRows, pointCounts, iterationCodes};
    const unresolvedFlags = createTransientView(
      graph,
      `${id}-unresolved-flags`,
      'uint32',
      seedCount
    );
    iterationSummary = createTransientView(graph, `${id}-iteration-summary`, 'uint32', 1);
    unresolvedSummary = createTransientView(graph, `${id}-unresolved-summary`, 'uint32', 1);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-trace`,
        operation,
        invocationCount: seedCount,
        bindings: [
          ...callerBindings.trace,
          read('derivatives', derivativeWords, 'f32'),
          write('traceRows', traceRows, 'f32'),
          write('pointCounts', pointCounts, 'u32'),
          write('iterationCodes', iterationCodes, 'u32')
        ],
        declarations: dimensions + traceShape + VARIATIONAL_LCS_TRACE_WGSL,
        body: VARIATIONAL_LCS_TRACE_BODY
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-line-flags`,
        operation,
        invocationCount: seedCount,
        bindings: [
          read('pointCounts', pointCounts, 'u32'),
          read('traceRows', traceRows, 'f32'),
          write('lineFlags', lineFlags, 'u32'),
          write('unresolvedFlags', unresolvedFlags, 'u32')
        ],
        declarations: traceShape,
        body: /* wgsl */ `
  lineFlags[lineFlagsOffset + index] = u32(pointCounts[pointCountsOffset + index] >= 2u);
  unresolvedFlags[unresolvedFlagsOffset + index] = u32(traceRows[traceRowsOffset + TRACE_WORD_STRIDE * index + 1u]);`
      }),
      ...new GPUScan({
        id: `${id}-point-scan`,
        input: pointCounts,
        output: pointEnds,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-line-scan`,
        input: lineFlags,
        output: lineRanks,
        mode: 'inclusive'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-iteration-maximum`,
        input: iterationCodes,
        output: iterationSummary,
        operation: 'max'
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${id}-unresolved-total`,
        input: unresolvedFlags,
        output: unresolvedSummary,
        operation: 'sum'
      }).getCommandNodes(graph)
    );

    const prefixes = [read('pointEnds', pointEnds, 'u32'), read('lineRanks', lineRanks, 'u32')];
    const sizingSource = sizingShape + VARIATIONAL_LCS_SCATTER_WGSL;
    if (callerBindings.lines.length > 0) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-lines`,
          operation,
          invocationCount: seedCount,
          bindings: [...prefixes, ...callerBindings.lines],
          declarations: sizingSource,
          body: /* wgsl */ `
  let rank = lineRanks[lineRanksOffset + index];
  let pointEnd = pointEnds[pointEndsOffset + index];
  if (rank == getPreviousRank(index) || !fitsResult(rank, pointEnd)) { return; }
  offsets[offsetsOffset + rank] = pointEnd;
  sourceFeatureRows[sourceFeatureRowsOffset + rank - 1u] = index;`
        }),
        createWGSLKernelNode(graph, {
          id: `${id}-publish-vertices`,
          operation,
          invocationCount: seedCount * tracePointStride,
          bindings: [...prefixes, read('traceRows', traceRows, 'f32'), ...callerBindings.vertices],
          declarations: traceShape + sizingSource,
          body: /* wgsl */ `
  let seed = index / TRACE_POINT_STRIDE;
  let vertex = index % TRACE_POINT_STRIDE;
  let pointEnd = pointEnds[pointEndsOffset + seed];
  let pointStart = getPreviousPointEnd(seed);
  let rank = lineRanks[lineRanksOffset + seed];
  if (vertex >= pointEnd - pointStart || !fitsResult(rank, pointEnd)) { return; }
  let base = traceRowsOffset + TRACE_WORD_STRIDE * seed;
  let firstSlot = MAXIMUM_ITERATIONS - u32(traceRows[base]);
  let sourceOffset = base + 2u + 2u * (firstSlot + vertex);
  let destinationOffset = linePositionsOffset + 2u * (pointStart + vertex);
  linePositions[destinationOffset] = traceRows[sourceOffset];
  linePositions[destinationOffset + 1u] = traceRows[sourceOffset + 1u];`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-counts`,
        operation,
        invocationCount: seedCount,
        bindings: [...prefixes, ...callerBindings.counts],
        declarations: sizingSource,
        body: /* wgsl */ `
  let rank = lineRanks[lineRanksOffset + index];
  let pointEnd = pointEnds[pointEndsOffset + index];
  let last = index + 1u == SEED_COUNT;
  let fits = fitsResult(rank, pointEnd);
  if (last) {
    requiredCountOut[requiredCountOutOffset] = rank;
    requiredVertexCountOut[requiredVertexCountOutOffset] = pointEnd;
    overflowOut[overflowOutOffset] = u32(!fits);
  }
  // The inclusive prefixes are monotone. Only the first loss, or the final fitting row,
  // may write the retained sizes; skipped seeds leave both prefixes unchanged.
  if (last && fits) {
    countOut[countOutOffset] = rank;
    vertexCountOut[vertexCountOutOffset] = pointEnd;
  } else if (!fits) {
    let previousRank = getPreviousRank(index);
    let previousPointEnd = getPreviousPointEnd(index);
    if (fitsResult(previousRank, previousPointEnd)) {
      countOut[countOutOffset] = previousRank;
      vertexCountOut[vertexCountOutOffset] = previousPointEnd;
    }
  }`
      })
    );
  } else {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-empty-counts`,
        operation,
        invocationCount: 1,
        bindings: callerBindings.counts,
        body: /* wgsl */ `
  countOut[countOutOffset] = 0u;
  requiredCountOut[requiredCountOutOffset] = 0u;
  overflowOut[overflowOutOffset] = 0u;
  vertexCountOut[vertexCountOutOffset] = 0u;
  requiredVertexCountOut[requiredVertexCountOutOffset] = 0u;`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-iteration-status`,
      operation,
      invocationCount: 1,
      bindings: [
        ...callerBindings.iterationStatus,
        ...(iterationSummary ? [read('iterationSummary', iterationSummary, 'u32')] : []),
        ...(unresolvedSummary ? [read('unresolvedSummary', unresolvedSummary, 'u32')] : [])
      ],
      declarations: VARIATIONAL_LCS_FRAME_WGSL,
      body: /* wgsl */ `
  let usable = getLCSFrame().valid;
  let code = ${iterationSummary ? 'iterationSummary[iterationSummaryOffset]' : '0u'};
  let unresolved = ${unresolvedSummary ? 'unresolvedSummary[unresolvedSummaryOffset]' : '0u'};
  settingsValidityOut[settingsValidityOutOffset] = u32(usable);
  approximationOut[approximationOutOffset] = u32(usable);
  iterationCountOut[iterationCountOutOffset] = code / 2u;
  limitOut[limitOutOffset] = code % 2u;
  convergedOut[convergedOutOffset] = u32(usable && code % 2u == 0u && unresolved == 0u);`
    })
  );
  if (callerBindings.resolutionStatus.length > 0) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-publish-resolution-status`,
        operation,
        invocationCount: 1,
        bindings: [
          ...callerBindings.resolutionStatus,
          ...(status.unresolvedCount && unresolvedSummary
            ? [read('unresolvedSummary', unresolvedSummary, 'u32')]
            : [])
        ],
        body: /* wgsl */ `
  ${status.complete ? 'completeOut[completeOutOffset] = u32(convergedIn[convergedInOffset] != 0u && overflowIn[overflowInOffset] == 0u);' : ''}
  ${status.unresolvedCount ? `unresolvedCountOut[unresolvedCountOutOffset] = ${unresolvedSummary ? 'unresolvedSummary[unresolvedSummaryOffset]' : '0u'};` : ''}`
      })
    );
  }
  if (props.ranking) {
    nodes.push(
      ...getVariationalLCSRankingNodes(
        graph,
        id,
        props,
        props.ranking,
        rankingTrace,
        dimensions,
        traceShape,
        tracePointStride
      )
    );
  }
  return nodes;
}
