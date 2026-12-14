// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {readBinding, writeBinding} from './sparse-facility-kernels';
import {
  SPARSE_FACILITY_LOCATION_OPERATION as OPERATION,
  SPARSE_FACILITY_WORKGROUP_SIZE as WORKGROUP_SIZE
} from './sparse-facility-location-parameters';
import {
  FACILITY_SCORE_SUM_TREE_WGSL,
  FACILITY_SCORE_WORD_COUNT,
  getLoadFacilityScoreWGSL,
  getStoreFacilityScoreWGSL
} from './sparse-facility-score';

const DEMAND_TILE_SIZE = 1024;

export function getFacilityDemandTileCount(demandCount: number): number {
  return Math.ceil(demandCount / DEMAND_TILE_SIZE);
}

/** One workgroup per demand tile, then one workgroup per score to sum the tile totals. */
export function createFacilityDemandReduction<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  demandCount: number,
  groupCount: number
) {
  const tileCount = getFacilityDemandTileCount(demandCount);
  const partials =
    tileCount > 1
      ? createTransientView(
          graph,
          `${id}-partials`,
          'uint32',
          FACILITY_SCORE_WORD_COUNT * groupCount * tileCount
        )
      : undefined;
  const workgroup = {operation: OPERATION, workgroupSize: WORKGROUP_SIZE, guardIndex: false};
  return (props: {
    id: string;
    bindings: WGSLKernelBinding[];
    output: GraphDataView<'uint32'>;
    declarations: string;
    tileDeclarations?: string;
    // Optional code before the loop, plus one loop body that accumulates a demand into score.
    prepare?: string;
    body: string;
    dispatch?: {
      tiles: ReturnType<WGSLDispatchGate<Parameters>['getGate']>;
      combine: ReturnType<WGSLDispatchGate<Parameters>['getGate']>;
    };
  }) => {
    const nodes = [
      createWGSLKernelNode(graph, {
        ...workgroup,
        id: props.id,
        variant: 'facility-demand-score-tiles',
        invocationCount: groupCount * tileCount * WORKGROUP_SIZE,
        ...props.dispatch?.tiles,
        bindings: [...props.bindings, writeBinding('scoreOutput', partials ?? props.output)],
        declarations: `${props.declarations}
${props.tileDeclarations ?? ''}
${FACILITY_SCORE_SUM_TREE_WGSL}
${getStoreFacilityScoreWGSL('scoreOutput', 'storeDemandScore')}`,
        body: `let scoreGroup = workgroupIndex / ${tileCount}u;
  var score: FacilityScore;
  if (scoreGroup < ${groupCount}u) {
    let begin = (workgroupIndex % ${tileCount}u) * ${DEMAND_TILE_SIZE}u;
    let end = min(begin + ${DEMAND_TILE_SIZE}u, ${demandCount}u);
    ${props.prepare ?? ''}
    for (var demand = begin + localInvocationIndex; demand < end; demand += WORKGROUP_SIZE) {
      ${props.body}
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && scoreGroup < ${groupCount}u) {
    storeDemandScore(${FACILITY_SCORE_WORD_COUNT}u * workgroupIndex, facilityPartials[0]);
  }`
      })
    ];
    if (partials) {
      nodes.push(
        createWGSLKernelNode(graph, {
          ...workgroup,
          id: `${props.id}-combine`,
          variant: 'facility-demand-combine-tiles',
          invocationCount: groupCount * WORKGROUP_SIZE,
          ...props.dispatch?.combine,
          bindings: [
            readBinding('scoreInput', partials),
            writeBinding('scoreOutput', props.output)
          ],
          declarations: `${props.declarations}
${FACILITY_SCORE_SUM_TREE_WGSL}
${getLoadFacilityScoreWGSL('scoreInput', 'loadDemandScore')}
${getStoreFacilityScoreWGSL('scoreOutput', 'storeDemandScore')}`,
          body: `var score: FacilityScore;
  if (workgroupIndex < ${groupCount}u) {
    let first = workgroupIndex * ${tileCount}u;
    for (var tile = localInvocationIndex; tile < ${tileCount}u; tile += WORKGROUP_SIZE) {
      score = addFacilityScore(score, loadDemandScore(${FACILITY_SCORE_WORD_COUNT}u * (first + tile)));
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && workgroupIndex < ${groupCount}u) {
    storeDemandScore(${FACILITY_SCORE_WORD_COUNT}u * workgroupIndex, facilityPartials[0]);
  }`
        })
      );
    }
    return nodes;
  };
}
