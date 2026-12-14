// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  COMPONENT_CLASS_NO_DATA,
  COMPONENT_HAS_CLASS_NO_DATA,
  COMPONENT_PARAMETER_FLAGS
} from '../../../analysis-core/kernels/raster-component-forest';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_RASTER_COMPONENT_NO_LABEL} from '../connected-components-parameters';
import type {
  GPURasterFrontierTable,
  GPURasterOccupancyFrontiersProps
} from './gpu-raster-occupancy-frontiers';
import {
  FRONTIER_OCCUPANCY_FREE,
  FRONTIER_OCCUPANCY_UNKNOWN
} from './occupancy-frontier-information-gain-parameters';
import {
  GPU_RASTER_OCCUPANCY_FREE,
  GPU_RASTER_OCCUPANCY_UNKNOWN
} from './occupancy-frontiers-parameters';

const OPERATION = 'GPURasterOccupancyFrontiers';

export function createFrontierClassificationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  grid: GPURasterOccupancyFrontiersProps['grid'],
  input: GPURasterOccupancyFrontiersProps['input'],
  connectivity: GPURasterOccupancyFrontiersProps['connectivity'],
  classes: GraphDataView<'uint32'>,
  parameters: GraphDataView<'uint32'> | undefined,
  occupancyStates?: GraphDataView<'uint32'>
) {
  const {width, height} = grid;
  const {validity, noDataValue} = input;
  const signed = input.format === 'sint32';
  const wordType = signed ? 'i32' : 'u32';
  const nativeNoData = parameters
    ? `((parameters[parametersOffset + ${COMPONENT_PARAMETER_FLAGS}u] & ${COMPONENT_HAS_CLASS_NO_DATA}u) != 0u &&
     occupancyValue == parameters[parametersOffset + ${COMPONENT_CLASS_NO_DATA}u])`
    : noDataValue !== undefined
      ? `occupancyValue == ${noDataValue}u`
      : undefined;
  const unknown =
    [
      ...(signed ? [] : [`occupancyValue == ${GPU_RASTER_OCCUPANCY_UNKNOWN}u`]),
      ...(nativeNoData ? [nativeNoData] : []),
      ...(validity ? ['observed[observedOffset + cellIndex] == 0u'] : [])
    ].join(' || ') || 'false';
  const free = signed ? 'occupancyValue < 0i' : `occupancyValue == ${GPU_RASTER_OCCUPANCY_FREE}u`;
  return createWGSLKernelNode(graph, {
    id: `${id}-classify`,
    operation: OPERATION,
    variant: `${input.format}-${connectivity === 4 ? 'four-neighbors' : 'eight-neighbors'}${occupancyStates ? '-occupancy-states' : ''}`,
    bindings: [
      {name: 'occupancy', view: input.storage.values, type: wordType, access: 'read'},
      ...(validity
        ? [{name: 'observed', view: validity, type: 'u32', access: 'read'} as const]
        : []),
      ...(parameters
        ? [{name: 'parameters', view: parameters, type: 'u32', access: 'read'} as const]
        : []),
      {name: 'classes', view: classes, type: 'u32', access: 'read_write'},
      ...(occupancyStates
        ? [
            {
              name: 'occupancyStates',
              view: occupancyStates,
              type: 'u32',
              access: 'read_write'
            } as const
          ]
        : [])
    ],
    invocationCount: classes.length,
    declarations: /* wgsl */ `
fn isUnknown(cellIndex: u32, occupancyValue: ${wordType}) -> bool {
  return ${unknown};
}

fn isUnknownAt(column: i32, row: i32) -> bool {
  if (column < 0 || column >= ${width}i || row < 0 || row >= ${height}i) {
    return false;
  }
  let cellIndex = u32(row) * ${width}u + u32(column);
  return isUnknown(cellIndex, occupancy[occupancyOffset + cellIndex]);
}`,
    body: /* wgsl */ `let occupancyValue = occupancy[occupancyOffset + index];
  let column = i32(index % ${width}u);
  let row = i32(index / ${width}u);${occupancyStates ? '\n  let cellUnknown = isUnknown(index, occupancyValue);' : ''}
  let frontier = ${free} &&
    !${occupancyStates ? 'cellUnknown' : 'isUnknown(index, occupancyValue)'} &&
    (isUnknownAt(column - 1, row) || isUnknownAt(column + 1, row) ||
     isUnknownAt(column, row - 1) || isUnknownAt(column, row + 1)${
       connectivity === 8
         ? ` || isUnknownAt(column - 1, row - 1) || isUnknownAt(column + 1, row - 1) ||
     isUnknownAt(column - 1, row + 1) || isUnknownAt(column + 1, row + 1)`
         : ''
     });
  classes[classesOffset + index] = select(${GPU_RASTER_COMPONENT_NO_LABEL}u, 1u, frontier);${
    occupancyStates
      ? `\n  occupancyStates[occupancyStatesOffset + index] = select(select(0u, ${FRONTIER_OCCUPANCY_FREE}u, ${free}), ${FRONTIER_OCCUPANCY_UNKNOWN}u, cellUnknown);`
      : ''
  }`
  });
}

export function createFrontierSourceIdsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  frontierTable: GPURasterFrontierTable,
  sourceIds: GraphDataView<'uint32'> | undefined
) {
  const {ids, status} = frontierTable;
  return createWGSLKernelNode(graph, {
    id: `${id}-source-ids`,
    operation: OPERATION,
    variant: sourceIds ? 'gather-source-ids' : 'representative-source-ids',
    bindings: [
      {name: 'count', view: status.count, type: 'u32', access: 'read'},
      {name: 'representatives', view: ids, type: 'u32', access: 'read'},
      ...(sourceIds
        ? [{name: 'inputIds', view: sourceIds, type: 'u32', access: 'read'} as const]
        : []),
      {name: 'sourceIds', view: frontierTable.sourceIds, type: 'u32', access: 'read_write'}
    ],
    invocationCount: ids.length,
    body: /* wgsl */ `if (index < count[countOffset]) {
    let representative = representatives[representativesOffset + index];
    sourceIds[sourceIdsOffset + index] = ${
      sourceIds ? 'inputIds[inputIdsOffset + representative]' : 'representative'
    };
  }`
  });
}
