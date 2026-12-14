// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPUObjectAgreementOutput} from './gpu-object-agreement';
import {GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT} from './object-agreement-parameters';

export type ObjectAgreementInputs = Readonly<{
  matchRows: GraphDataView<'uint32'>;
  overlap: GraphDataView<'float32x3'>;
  validity: GraphDataView<'uint32'>;
  summaryCounts: GraphDataView<'uint32x3'>;
  sourceComplete: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
}>;

const SCORE_MATCHES_WGSL = /* wgsl */ `
  var accepted = 0u;
  var verifiedMatch = 0u;
  var acceptedOverlap = 0.0;
  if (validity[validityOffset + index] != 0u && matchRows[matchRowsOffset + index] != 0xffffffffu) {
    let intersectionOverUnion = overlap[overlapOffset + index * 3u + 2u];
    let threshold = parameters[parametersOffset];
    if (isFiniteBits(intersectionOverUnion) && intersectionOverUnion >= 0.0 && intersectionOverUnion <= 1.0) {
      verifiedMatch = 1u;
      if (intersectionOverUnion > threshold) {
        accepted = 1u;
        acceptedOverlap = intersectionOverUnion;
      }
    }
  }
  acceptedRows[acceptedRowsOffset + index] = accepted;
  verifiedRows[verifiedRowsOffset + index] = verifiedMatch;
  acceptedOverlaps[acceptedOverlapsOffset + index] = acceptedOverlap;
`;

export function createObjectAgreementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputs: ObjectAgreementInputs,
  output: GPUObjectAgreementOutput
): readonly GPUCommandNode<Parameters>[] {
  const {matchRows, overlap, validity, summaryCounts, sourceComplete, parameters} = inputs;
  const capacity = matchRows.length;
  const internal = `${id}-internal`;
  const scratch = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${internal}-${name}`, format, length);
  const read = getWGSLKernelBinding;
  const write = (name: string, view: GraphDataView) =>
    getWGSLKernelBinding(name, view, 'read_write');
  const nodes: GPUCommandNode<Parameters>[] = [];
  const countTotals = capacity > 0 ? scratch('count-totals', 'uint32', 2) : undefined;
  const overlapTotal = capacity > 0 ? scratch('overlap-total', 'float32', 1) : undefined;

  if (countTotals && overlapTotal) {
    const acceptedRows = scratch('accepted-rows', 'uint32', capacity);
    const verifiedRows = scratch('verified-rows', 'uint32', capacity);
    const acceptedOverlaps = scratch('accepted-overlaps', 'float32', capacity);
    const acceptedCount = graph.createDataView(countTotals.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 0
    });
    const verifiedCount = graph.createDataView(countTotals.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-score-matches`,
        operation: 'object-agreement',
        invocationCount: capacity,
        workgroupSize: 64,
        bindings: [
          read('matchRows', matchRows),
          read('overlap', overlap),
          read('validity', validity),
          read('parameters', parameters),
          write('acceptedRows', acceptedRows),
          write('verifiedRows', verifiedRows),
          write('acceptedOverlaps', acceptedOverlaps)
        ],
        declarations: IS_FINITE_BITS_WGSL,
        body: SCORE_MATCHES_WGSL
      }),
      ...new GPUReduction({
        id: `${internal}-accepted-count`,
        operation: 'sum',
        input: acceptedRows,
        output: acceptedCount
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${internal}-verified-count`,
        operation: 'sum',
        input: verifiedRows,
        output: verifiedCount
      }).getCommandNodes(graph),
      ...new GPUReduction({
        id: `${internal}-sum-overlap`,
        operation: 'sum',
        input: acceptedOverlaps,
        output: overlapTotal
      }).getCommandNodes(graph)
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation: 'object-agreement',
      invocationCount: 1,
      bindings: [
        read('parameters', parameters),
        read('sourceComplete', sourceComplete),
        read('summaryCounts', summaryCounts),
        ...(countTotals && overlapTotal
          ? [read('countTotals', countTotals), read('overlapTotal', overlapTotal)]
          : []),
        write('counts', output.counts),
        write('metrics', output.metrics),
        write('complete', output.status.complete)
      ],
      declarations: GET_NAN_WGSL + IS_FINITE_BITS_WGSL,
      body: /* wgsl */ `
  let nan = getNaN();
  let threshold = parameters[parametersOffset];
  let matched = summaryCounts[summaryCountsOffset];
  let missing = summaryCounts[summaryCountsOffset + 1u];
  let extra = summaryCounts[summaryCountsOffset + 2u];
  let truePositiveCount = ${countTotals ? 'countTotals[countTotalsOffset]' : '0u'};
  let verifiedCount = ${countTotals ? 'countTotals[countTotalsOffset + 1u]' : '0u'};
  let overlapSum = ${overlapTotal ? 'overlapTotal[overlapTotalOffset]' : '0.0'};
  var falsePositiveCount = 0u;
  var falseNegativeCount = 0u;
  var panopticQuality = nan;
  let certified = sourceComplete[sourceCompleteOffset] == 1u &&
    isFiniteBits(threshold) && threshold >= 0.0 && threshold <= 1.0 &&
    matched == verifiedCount && matched <= ${capacity}u &&
    extra <= ${capacity}u - matched &&
    missing <= ${GPU_OBJECT_AGREEMENT_MAXIMUM_FEATURE_COUNT}u - matched;
  if (certified) {
    let rejectedCount = matched - truePositiveCount;
    falsePositiveCount = extra + rejectedCount;
    falseNegativeCount = missing + rejectedCount;
    // The half-penalty gives the same divisor as half the sum of both object populations.
    let divisor = f32(truePositiveCount) + 0.5 * f32(falsePositiveCount + falseNegativeCount);
    if (divisor > 0.0) {
      panopticQuality = overlapSum / divisor;
    }
  }
  counts[countsOffset] = select(0u, truePositiveCount, certified);
  counts[countsOffset + 1u] = falsePositiveCount;
  counts[countsOffset + 2u] = falseNegativeCount;
  metrics[metricsOffset] = select(nan, overlapSum, certified);
  metrics[metricsOffset + 1u] = panopticQuality;
  complete[completeOffset] = u32(certified);
`
    })
  );
  return nodes;
}
