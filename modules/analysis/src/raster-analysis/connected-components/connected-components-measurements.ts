// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getSortedSegmentSumNodes} from '../../analysis-core/kernels/sorted-segment-sums';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {GPURasterPatchMetrics} from '../raster-patches/gpu-raster-patch-metrics';
import {getPatchRunSegmentsBody, getPatchSegmentCount} from '../raster-patches/patch-labels';
import {
  COMPONENT_HAS_VALUE_NO_DATA,
  COMPONENT_PARAMETER_FLAGS,
  COMPONENT_VALUE_NO_DATA,
  COMPONENT_VALUE_OFFSET,
  COMPONENT_VALUE_SCALE
} from './connected-components-parameters';
import type {
  GPURasterComponentTable,
  GPURasterComponentValueOutput
} from './gpu-raster-connected-components';

export function getComponentMeasurementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  grid: GPURasterMetadata,
  classBand: GraphDataView,
  valueBand: GPURasterBufferBand<'float32'> | undefined,
  table: GPURasterComponentTable,
  parents: GraphDataView<'uint32'>,
  patchLabels: GraphDataView<'uint32'>,
  parameters: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters>[] {
  const {width, height} = grid;
  const capacity = table.ids.length;
  const {cellCount, minimumColumn, minimumRow, maximumColumn, maximumRow} = table;
  const metrics = new GPURasterPatchMetrics({
    id: `${id}-patch-metrics`,
    grid,
    labels: patchLabels,
    output: {
      pixelCounts: cellCount,
      minColumns: minimumColumn,
      minRows: minimumRow,
      maxColumns: maximumColumn,
      maxRows: maximumRow
    }
  });
  // The reused patch metric passes already discard out-of-capacity labels. The labels here
  // describe a coherent partition even at the budget limit, so the metrics measure that prefix.
  return [
    ...metrics.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-identity`,
      operation,
      variant: 'component-identity',
      bindings: [
        {name: 'parents', view: parents, type: 'u32', access: 'read'},
        {name: 'patchLabels', view: patchLabels, type: 'u32', access: 'read'},
        {name: 'classBand', view: classBand, type: 'u32', access: 'read'},
        {name: 'classValues', view: table.classValues, type: 'u32', access: 'read_write'},
        {name: 'firstCells', view: table.ids, type: 'u32', access: 'read_write'}
      ],
      invocationCount: parents.length,
      body: `let label = patchLabels[patchLabelsOffset + index];
  if (parents[parentsOffset + index] == index && label != 0u && label <= ${capacity}u) {
    let componentRow = label - 1u;
    firstCells[firstCellsOffset + componentRow] = index;
    classValues[classValuesOffset + componentRow] = classBand[classBandOffset + index];
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-raster-edge`,
      operation,
      variant: 'raster-edge',
      bindings: [
        {name: 'cellCount', view: cellCount, type: 'u32', access: 'read'},
        {name: 'minimumColumn', view: minimumColumn, type: 'u32', access: 'read'},
        {name: 'minimumRow', view: minimumRow, type: 'u32', access: 'read'},
        {name: 'maximumColumn', view: maximumColumn, type: 'u32', access: 'read'},
        {name: 'maximumRow', view: maximumRow, type: 'u32', access: 'read'},
        {
          name: 'touchesRasterEdge',
          view: table.touchesRasterEdge,
          type: 'u32',
          access: 'read_write'
        }
      ],
      invocationCount: capacity,
      body: `let touchesEdge = minimumColumn[minimumColumnOffset + index] == 0u ||
    minimumRow[minimumRowOffset + index] == 0u ||
    maximumColumn[maximumColumnOffset + index] == ${width - 1}u ||
    maximumRow[maximumRowOffset + index] == ${height - 1}u;
  touchesRasterEdge[touchesRasterEdgeOffset + index] = u32(cellCount[cellCountOffset + index] > 0u && touchesEdge);`
    }),
    ...(valueBand && table.values
      ? getComponentValueNodes(
          graph,
          id,
          operation,
          grid,
          valueBand,
          table.values,
          patchLabels,
          parameters
        )
      : [])
  ];
}

function getComponentValueNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  grid: GPURasterMetadata,
  valueBand: GPURasterBufferBand<'float32'>,
  output: GPURasterComponentValueOutput,
  patchLabels: GraphDataView<'uint32'>,
  parameters: GraphDataView<'uint32'> | undefined
): GPUCommandNode<Parameters>[] {
  const cellCount = patchLabels.length;
  const capacity = output.sum.length;
  // The shared raster adapter applies metadata calibration. Parameters instead calibrate the
  // raw band in this contribution pass so per-frame settings can change without recompilation.
  const {band, nodes: bandNodes} = parameters
    ? {band: valueBand, nodes: []}
    : getRasterBufferBandNodes(graph, `${id}-value-band`, valueBand, grid, true);
  const sampleValidity = band.validity
    ? 'sampleValidity[sampleValidityOffset + index] != 0u'
    : 'true';
  const readValue = parameters
    ? `let rawValue = valueSamples[valueSamplesOffset + index];
  let flags = parameters[parametersOffset + ${COMPONENT_PARAMETER_FLAGS}u];
  let noDataValue = bitcast<f32>(parameters[parametersOffset + ${COMPONENT_VALUE_NO_DATA}u]);
  let scale = bitcast<f32>(parameters[parametersOffset + ${COMPONENT_VALUE_SCALE}u]);
  let offset = bitcast<f32>(parameters[parametersOffset + ${COMPONENT_VALUE_OFFSET}u]);
  let value = rawValue * scale + offset;
  let observed = ${sampleValidity} && isFiniteValue(rawValue) && isFiniteValue(value) &&
    ((flags & ${COMPONENT_HAS_VALUE_NO_DATA}u) == 0u || rawValue != noDataValue);`
    : `let value = valueSamples[valueSamplesOffset + index];
  let observed = ${sampleValidity} && isFiniteValue(value);`;
  const contributions = createTransientView(graph, `${id}-contributions`, 'float32', cellCount);
  const valueFlags = createTransientView(graph, `${id}-value-flags`, 'uint32', cellCount);
  const segmentKeys = createTransientView(graph, `${id}-value-segment-keys`, 'uint32', cellCount);
  return [
    ...bandNodes,
    createWGSLKernelNode(graph, {
      id: `${id}-value-contributions`,
      operation,
      variant: 'value-contributions',
      bindings: [
        {name: 'patchLabels', view: patchLabels, type: 'u32', access: 'read'},
        {name: 'valueSamples', view: band.storage.values, type: 'f32', access: 'read'},
        ...(band.validity
          ? [
              {
                name: 'sampleValidity',
                view: band.validity,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(parameters
          ? [{name: 'parameters', view: parameters, type: 'u32' as const, access: 'read' as const}]
          : []),
        {name: 'contributions', view: contributions, type: 'f32', access: 'read_write'},
        {name: 'valueFlags', view: valueFlags, type: 'u32', access: 'read_write'},
        {name: 'segmentKeys', view: segmentKeys, type: 'u32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `let label = patchLabels[patchLabelsOffset + index];
  ${readValue}
  valueFlags[valueFlagsOffset + index] = u32(observed);
  segmentKeys[segmentKeysOffset + index] = select(label - 1u, ${capacity}u, label == 0u);
  contributions[contributionsOffset + index] = select(0.0, value, observed);`
    }),
    createFillNode(graph, {
      id: `${id}-value-count-clear`,
      operation,
      view: output.validCount,
      type: 'u32',
      value: '0u'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-value-counts`,
      operation,
      variant: 'value-counts',
      bindings: [
        {name: 'keys', view: patchLabels, type: 'u32', access: 'read'},
        {name: 'valueFlags', view: valueFlags, type: 'u32', access: 'read'},
        {name: 'validCount', view: output.validCount, type: 'atomic<u32>', access: 'read_write'}
      ],
      invocationCount: getPatchSegmentCount(grid.width, grid.height),
      declarations: `const WIDTH: u32 = ${grid.width}u;`,
      body: getPatchRunSegmentsBody(grid.width, {
        declareRunState: 'var runValidCount = 0u;',
        onRunStart: 'runValidCount = 0u;',
        onPixel: 'runValidCount += valueFlags[valueFlagsOffset + rowBase + column];',
        onRun: `if (runKey <= ${capacity}u && runValidCount > 0u) {
          atomicAdd(&validCount[validCountOffset + runKey - 1u], runValidCount);
        }`
      })
    }),
    ...getSortedSegmentSumNodes(graph, {
      id: `${id}-value-sums`,
      operation,
      segmentCount: capacity,
      segmentKeys,
      sumContributions: contributions,
      sums: output.sum
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-value-means`,
      operation,
      variant: 'value-means',
      bindings: [
        {name: 'validCount', view: output.validCount, type: 'u32', access: 'read'},
        {name: 'componentSum', view: output.sum, type: 'u32', access: 'read'},
        {name: 'mean', view: output.mean, type: 'f32', access: 'read_write'}
      ],
      invocationCount: capacity,
      declarations: GET_NAN_WGSL,
      body: `let population = validCount[validCountOffset + index];
  let sumBits = componentSum[componentSumOffset + index];
  // A non-finite reduction makes the mean unavailable, even if it would fit in float32.
  if (population == 0u || (sumBits & 0x7f800000u) == 0x7f800000u) {
    mean[meanOffset + index] = getNaN();
  } else {
    mean[meanOffset + index] = bitcast<f32>(sumBits) / f32(population);
  }`
    })
  ];
}
