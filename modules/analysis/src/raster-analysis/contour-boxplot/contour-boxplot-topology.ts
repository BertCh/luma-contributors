// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_RASTER_COMPONENT_NO_LABEL,
  GPURasterConnectedComponents
} from '../connected-components/index';
import {CONTOUR_BOXPLOT_UNOBSERVED_WGSL} from './contour-boxplot-parameters';
import type {GPUContourBoxplotProps} from './gpu-contour-boxplot';

const COUNTS_PER_MEMBER = 6;
const SOLVE_STATUS_WORDS = 3;

/**
 * Compose the categorical solver twice per member with dual foreground/background adjacency.
 * The stats-only route uses zero table capacity. Its requiredCount still counts all groups in
 * the current forest, and its per-cell minimum-root labels remain available.
 */
export function getContourBoxplotTopologyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  props: GPUContourBoxplotProps,
  cellCount: number,
  membership: GraphDataView<'uint32'>,
  overlaps: GraphDataView<'float32'>
): GPUCommandNode<Parameters>[] {
  const {grid, members, maximumIterations, output} = props;
  const memberCount = members.length;
  const {topology, status} = output;
  const transient = (name: string, length: number) =>
    createTransientView(graph, `${id}-topology-${name}`, 'uint32', length);
  const componentMask = transient('mask', cellCount);
  const labels = transient('labels', cellCount);
  const labelValidity = transient('label-validity', cellCount);
  const empty = transient('empty-table', 0);
  const exterior = transient('exterior', cellCount);
  const rootFlags = transient('hole-root-flags', cellCount);
  const holeCount = transient('hole-count', 1);
  const solveResults = transient('solve-results', COUNTS_PER_MEMBER * memberCount);
  const solveStatus = {
    count: transient('written-count', 1),
    requiredCount: transient('required-count', 1),
    overflow: transient('table-overflow', 1),
    componentCount: transient('component-count', 1),
    iterationCount: transient('round-count', 1),
    converged: transient('converged', 1),
    iterationLimitReached: transient('iteration-limit-reached', 1),
    complete: transient('table-complete', 1)
  };
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (let member = 0; member < memberCount; member++) {
    for (const background of [false, true]) {
      const solveId = `${id}-member-${member}-${background ? 'background' : 'foreground'}`;
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${solveId}-mask`,
          operation,
          bindings: [
            getWGSLKernelBinding('membership', membership),
            getWGSLKernelBinding('overlaps', overlaps),
            getWGSLKernelBinding('componentMask', componentMask, 'read_write')
          ],
          invocationCount: cellCount,
          declarations: CONTOUR_BOXPLOT_UNOBSERVED_WGSL,
          body: `let bits = membership[membershipOffset + index];
  let hasDomain = overlaps[overlapsOffset] > 0.0;
  let foreground = (bits & UNOBSERVED) == 0u && (bits & (1u << ${member}u)) != 0u;
  componentMask[componentMaskOffset + index] = u32(hasDomain && ${background ? '!foreground' : 'foreground'});`
        }),
        ...new GPURasterConnectedComponents({
          id: solveId,
          grid,
          input: {
            id: 'topology-mask',
            format: 'uint32',
            storage: {kind: 'buffer', values: componentMask},
            noDataValue: 0
          },
          connectivity: background ? 8 : 4,
          labelMode: 'minimum-cell',
          maximumIterations,
          output: {
            labels,
            validity: labelValidity,
            components: {
              ids: empty,
              classValues: empty,
              cellCount: empty,
              minimumColumn: empty,
              minimumRow: empty,
              maximumColumn: empty,
              maximumRow: empty,
              touchesRasterEdge: empty,
              status: solveStatus
            }
          }
        }).getCommandNodes(graph)
      );

      if (background) {
        nodes.push(
          createFillNode(graph, {
            id: `${solveId}-clear-exterior`,
            operation,
            view: exterior,
            type: 'u32',
            value: '0u'
          }),
          createWGSLKernelNode(graph, {
            id: `${solveId}-mark-exterior`,
            operation,
            bindings: [
              getWGSLKernelBinding('labels', labels),
              getWGSLKernelBinding('membership', membership),
              getWGSLKernelBinding('exterior', exterior, 'atomic')
            ],
            invocationCount: cellCount,
            declarations: CONTOUR_BOXPLOT_UNOBSERVED_WGSL,
            body: `let root = labels[labelsOffset + index];
  let column = index % ${grid.width}u;
  let row = index / ${grid.width}u;
  let boundary = column == 0u || column + 1u == ${grid.width}u ||
    row == 0u || row + 1u == ${grid.height}u;
  let missing = (membership[membershipOffset + index] & UNOBSERVED) != 0u;
  if (root != ${GPU_RASTER_COMPONENT_NO_LABEL}u && (boundary || missing)) {
    atomicOr(&exterior[exteriorOffset + root], 1u);
  }`
          }),
          createWGSLKernelNode(graph, {
            id: `${solveId}-mark-hole-roots`,
            operation,
            bindings: [
              getWGSLKernelBinding('labels', labels),
              getWGSLKernelBinding('exterior', exterior),
              getWGSLKernelBinding('rootFlags', rootFlags, 'read_write')
            ],
            invocationCount: cellCount,
            body: `let root = labels[labelsOffset + index];
  rootFlags[rootFlagsOffset + index] = u32(root == index && exterior[exteriorOffset + index] == 0u);`
          }),
          ...new GPUReduction({
            id: `${solveId}-count-holes`,
            input: rootFlags,
            output: holeCount,
            operation: 'sum'
          }).getCommandNodes(graph)
        );
      }

      const stateWord = member * COUNTS_PER_MEMBER + (background ? SOLVE_STATUS_WORDS : 0);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${solveId}-save-state`,
          operation,
          bindings: [
            getWGSLKernelBinding('groupCount', background ? holeCount : solveStatus.requiredCount),
            getWGSLKernelBinding('converged', solveStatus.converged),
            getWGSLKernelBinding('iterationCount', solveStatus.iterationCount),
            getWGSLKernelBinding('solveResults', solveResults, 'read_write')
          ],
          invocationCount: 1,
          body: `let state = solveResultsOffset + ${stateWord}u;
  solveResults[state] = groupCount[groupCountOffset];
  solveResults[state + 1u] = converged[convergedOffset];
  solveResults[state + 2u] = iterationCount[iterationCountOffset];`
        })
      );
    }
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-topology`,
      operation,
      bindings: [
        getWGSLKernelBinding('overlaps', overlaps),
        getWGSLKernelBinding('solveResults', solveResults),
        getWGSLKernelBinding('componentCounts', topology.componentCounts, 'read_write'),
        getWGSLKernelBinding('holeCounts', topology.holeCounts, 'read_write'),
        getWGSLKernelBinding('topologyValidity', topology.validity, 'read_write')
      ],
      invocationCount: memberCount,
      body: `let hasDomain = overlaps[overlapsOffset] > 0.0;
  let state = solveResultsOffset + index * ${COUNTS_PER_MEMBER}u;
  componentCounts[componentCountsOffset + index] = select(0u, solveResults[state], hasDomain);
  holeCounts[holeCountsOffset + index] = select(0u, solveResults[state + 3u], hasDomain);
  topologyValidity[topologyValidityOffset + index] = u32(hasDomain &&
    solveResults[state + 1u] != 0u && solveResults[state + 4u] != 0u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      bindings: [
        getWGSLKernelBinding('overlaps', overlaps),
        getWGSLKernelBinding('solveResults', solveResults),
        getWGSLKernelBinding('validCount', status.validCount, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write'),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write')
      ],
      // contract-allow: single-invocation status visits the member solve summaries, bounded by MAXIMUM_CONTOUR_BOXPLOT_MEMBERS = 16.
      invocationCount: 1,
      body: `let observedCells = u32(overlaps[overlapsOffset]);
  var allConverged = true;
  var rounds = 0u;
  for (var member = 0u; member < ${memberCount}u; member++) {
    let state = solveResultsOffset + member * ${COUNTS_PER_MEMBER}u;
    allConverged = allConverged && solveResults[state + 1u] != 0u && solveResults[state + 4u] != 0u;
    rounds = max(rounds, max(solveResults[state + 2u], solveResults[state + 5u]));
  }
  let hasDomain = observedCells != 0u;
  validCount[validCountOffset] = observedCells;
  complete[completeOffset] = u32(hasDomain && allConverged);
  converged[convergedOffset] = u32(hasDomain && allConverged);
  iterationCount[iterationCountOffset] = rounds;
  iterationLimitReached[iterationLimitReachedOffset] = u32(hasDomain && !allConverged);`
    })
  );
  return nodes;
}
