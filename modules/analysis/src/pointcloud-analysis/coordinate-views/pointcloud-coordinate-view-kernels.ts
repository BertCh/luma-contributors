// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUPointCloudCoordinateViewsOutput,
  GPUPointCloudCoordinateViewsProps
} from './gpu-pointcloud-coordinate-views';

const OPERATION = 'GPUPointCloudCoordinateViews';

export function getPointCloudCoordinateViewNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  inputs: Pick<GPUPointCloudCoordinateViewsProps, 'positions' | 'pointCount' | 'mask'>,
  output: GPUPointCloudCoordinateViewsOutput
): GPUCommandNode<Parameters>[] {
  const {positions, pointCount, mask} = inputs;
  const pointCountBindings: WGSLKernelBinding[] = pointCount
    ? [{name: 'pointCount', view: pointCount, type: 'u32', access: 'read'}]
    : [];
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (positions.length > 0) {
    // Scalar words match the packed layout and preserve finite values without float arithmetic.
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-split`,
        operation: OPERATION,
        variant: 'split',
        invocationCount: positions.length,
        bindings: [
          {name: 'sourcePositions', view: positions, type: 'u32', access: 'read'},
          ...pointCountBindings,
          ...(mask ? [{name: 'sourceMask', view: mask, type: 'u32', access: 'read'} as const] : []),
          {name: 'positionsOut', view: output.positions, type: 'u32', access: 'read_write'},
          {name: 'elevationsOut', view: output.elevations, type: 'u32', access: 'read_write'},
          {name: 'sourceRowsOut', view: output.sourceRows, type: 'u32', access: 'read_write'},
          {name: 'validityOut', view: output.validity, type: 'u32', access: 'read_write'},
          {
            name: 'elevationValidityOut',
            view: output.elevationValidity,
            type: 'u32',
            access: 'read_write'
          }
        ],
        declarations: `${IS_FINITE_VALUE_BITS_WGSL}
const MISSING_COORDINATE: u32 = 0x7fc00000u;`,
        body: /* wgsl */ `
  var xWord = MISSING_COORDINATE;
  var yWord = MISSING_COORDINATE;
  var elevationWord = MISSING_COORDINATE;
  if (${pointCount ? 'index < pointCount[pointCountOffset]' : 'true'}${mask ? ' && sourceMask[sourceMaskOffset + index] != 0u' : ''}) {
    let sourceWord = sourcePositionsOffset + 3u * index;
    xWord = sourcePositions[sourceWord];
    yWord = sourcePositions[sourceWord + 1u];
    elevationWord = sourcePositions[sourceWord + 2u];
  }
  let horizontalValid = isFiniteValueBits(xWord) && isFiniteValueBits(yWord);
  let elevationValid = isFiniteValueBits(elevationWord);
  let outputWord = positionsOutOffset + 2u * index;
  positionsOut[outputWord] = select(MISSING_COORDINATE, xWord, horizontalValid);
  positionsOut[outputWord + 1u] = select(MISSING_COORDINATE, yWord, horizontalValid);
  elevationsOut[elevationsOutOffset + index] = select(MISSING_COORDINATE, elevationWord, elevationValid);
  sourceRowsOut[sourceRowsOutOffset + index] = index;
  validityOut[validityOutOffset + index] = u32(horizontalValid);
  elevationValidityOut[elevationValidityOutOffset + index] = u32(elevationValid);`
      })
    );
  }
  // Keep the split at eight storage bindings with both optional inputs. Publish even at zero rows.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-completeness`,
      operation: OPERATION,
      variant: 'completeness',
      invocationCount: 1,
      bindings: [
        ...pointCountBindings,
        {name: 'completeOut', view: output.status.complete, type: 'u32', access: 'read_write'}
      ],
      declarations: pointCount ? `const POINT_CAPACITY: u32 = ${positions.length}u;` : '',
      body: `completeOut[completeOutOffset] = ${pointCount ? 'u32(pointCount[pointCountOffset] <= POINT_CAPACITY)' : '1u'};`
    })
  );
  return nodes;
}
