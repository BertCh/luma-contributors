// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSpatialBlockRangeParameterValues,
  getSpatialBlockRangeSearchParameters,
  RANGE_DIAGNOSTIC_LENGTH,
  RANGE_SEARCH_STATUS_FIELDS,
  RANGE_STATE_LENGTH,
  RANGE_STATE_WORD,
  type GPUSpatialBlockRangeSearchOptions,
  type GPUSpatialBlockRangeSearchStatus
} from './spatial-block-range-parameters';
import {
  getSpatialBlockRangeDistancesWGSL,
  getSpatialBlockRangeSearchWGSL
} from './spatial-block-range-wgsl';
import {createSpatialBlockPolygonNodes} from './spatial-block-polygon-nodes';
import {
  getSpatialBlockPolygonScratchLength,
  type GPUSpatialBlockPolygonOutput
} from './spatial-block-polygon-parameters';

export function createSpatialBlockRangeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: {
    positions: GraphDataView<'float32x2'>;
    mask?: GraphDataView<'uint32'>;
    foldCount: number;
    seed?: number;
  },
  design: {
    predictionPositions: GraphDataView<'float32x2'>;
    rangeSearch?: GPUSpatialBlockRangeSearchOptions;
    parameters?: GraphDataView<'uint32'>;
    status?: GPUSpatialBlockRangeSearchStatus;
    polygons?: GPUSpatialBlockPolygonOutput;
    maximumFoldFraction?: number;
    diagnostics?: GraphDataView<'float32'>;
  },
  folds: GraphDataView<'uint32'>
) {
  const rowCount = props.positions.length;
  const predictionCount = design.predictionPositions.length;
  // Declare the optional resource first so an ID collision leaves the range graph reusable.
  const polygonScratch = design.polygons
    ? createContributorTransientView(
        graph,
        `${id}-internal-range-polygon-scratch`,
        'uint32',
        getSpatialBlockPolygonScratchLength(rowCount)
      )
    : undefined;
  const settings = getSpatialBlockRangeSearchParameters(
    design.rangeSearch!,
    rowCount,
    props.seed ?? 0,
    design.maximumFoldFraction
  );
  const {parameters, nodes: parameterNodes} = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-range-parameters`,
    design.parameters ?? getSpatialBlockRangeParameterValues(settings)
  );
  const distanceCount = (rowCount + predictionCount) * rowCount;
  const distances = createTransientView(graph, `${id}-range-distances`, 'float32', distanceCount);
  const state = createTransientView(graph, `${id}-range-state`, 'float32', RANGE_STATE_LENGTH);
  const positionBinding = {
    name: 'positions',
    view: props.positions,
    type: 'f32',
    access: 'read'
  } as const;
  const nodes = [
    ...parameterNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-range-distances`,
      operation: 'GPUSpatialCrossValidation',
      variant: 'continuous-range-distances',
      invocationCount: distanceCount,
      bindings: [
        positionBinding,
        {
          name: 'predictionPositions',
          view: design.predictionPositions,
          type: 'f32',
          access: 'read'
        },
        {name: 'distances', view: distances, type: 'f32', access: 'read_write'}
      ],
      ...getSpatialBlockRangeDistancesWGSL(rowCount)
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-range-search`,
      operation: 'GPUSpatialCrossValidation',
      variant: 'continuous-range',
      // contract-allow: single-invocation -- reference-tier range search is bounded to 64 sample rows, 256 prediction rows and 129 range evaluations.
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        positionBinding,
        {name: 'distances', view: distances, type: 'f32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        ...(props.mask
          ? [{name: 'mask', view: props.mask, type: 'u32' as const, access: 'read' as const}]
          : []),
        {name: 'folds', view: folds, type: 'u32', access: 'read_write'},
        {name: 'state', view: state, type: 'f32', access: 'read_write'},
        ...(polygonScratch
          ? [
              {
                name: 'polygonScratch',
                view: polygonScratch,
                type: 'u32',
                access: 'read_write'
              } as const
            ]
          : [])
      ],
      ...getSpatialBlockRangeSearchWGSL(
        rowCount,
        predictionCount,
        props.foldCount,
        settings.maximumIterations,
        Boolean(props.mask),
        Boolean(polygonScratch)
      )
    })
  ];
  const publishBindings: WGSLKernelBinding[] = [
    {name: 'state', view: state, type: 'f32', access: 'read'}
  ];
  const writes: string[] = [];
  if (design.diagnostics) {
    publishBindings.push({
      name: 'diagnostics',
      view: design.diagnostics,
      type: 'f32',
      access: 'read_write'
    });
    writes.push(`if (index < ${RANGE_DIAGNOSTIC_LENGTH}u) {
  diagnostics[diagnosticsOffset + index] = state[stateOffset + index];
}`);
  }
  for (const field of RANGE_SEARCH_STATUS_FIELDS) {
    const view = design.status?.[field];
    if (!view) continue;
    publishBindings.push({name: field, view, type: 'u32', access: 'read_write'});
    writes.push(`if (index == 0u) {
  ${field}[${field}Offset] = u32(state[stateOffset + ${RANGE_STATE_WORD[field]}u]);
}`);
  }
  if (writes.length) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-range-publish`,
        operation: 'GPUSpatialCrossValidation',
        variant: 'continuous-range-publish',
        invocationCount: design.diagnostics ? RANGE_DIAGNOSTIC_LENGTH : 1,
        bindings: publishBindings,
        body: writes.join('\n')
      })
    );
  }
  if (design.polygons && polygonScratch) {
    nodes.push(
      ...createSpatialBlockPolygonNodes(
        graph,
        id,
        props.positions,
        state,
        polygonScratch,
        design.polygons
      )
    );
  }
  return {nodes, state};
}
