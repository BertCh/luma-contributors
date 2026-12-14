// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_BITS_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {GPUBufferSurfaceProps} from '../../polygon-buffer/gpu-buffer-surface';

const OPERATION = 'GPUBufferSurfaceWithMembership';

export function createBufferFeatureSlice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: GPUBufferSurfaceProps['geometry']
) {
  const positions = createTransientView(
    graph,
    `${id}-slice-positions`,
    'float32x2',
    geometry.positions.length
  );
  const featureOffsets = createTransientView(graph, `${id}-slice-features`, 'uint32', 2);
  const parameters = createTransientView(graph, `${id}-slice-parameters`, 'float32', 4);
  const ranges = createTransientView(graph, `${id}-slice-ranges`, 'uint32', 8);
  const sliced: GPUBufferSurfaceProps['geometry'] =
    geometry.kind === 'lines'
      ? {
          kind: 'lines',
          positions,
          featureOffsets,
          lineOffsets: createTransientView(
            graph,
            `${id}-slice-lines`,
            'uint32',
            geometry.lineOffsets.length
          )
        }
      : {
          kind: 'polygons',
          positions,
          featureOffsets,
          polygonOffsets: createTransientView(
            graph,
            `${id}-slice-polygons`,
            'uint32',
            geometry.polygonOffsets.length
          ),
          ringOffsets: createTransientView(
            graph,
            `${id}-slice-rings`,
            'uint32',
            geometry.ringOffsets.length
          )
        };
  return {geometry: sliced, featureOffsets, parameters, ranges};
}

/**
 * Rebases one logical feature into the reusable input tile. Unused entries repeat the terminal
 * offset. The descriptor contains part, ring and vertex start/end, input loss and stroke suppression.
 */
export function getBufferFeatureSliceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  row: number,
  source: GPUBufferSurfaceProps,
  distances: GraphDataView<'float32'> | undefined,
  slice: ReturnType<typeof createBufferFeatureSlice<Parameters>>
): GPUCommandNode<Parameters>[] {
  const geometry = source.geometry;
  const isPolygon = geometry.kind === 'polygons';
  const parts = isPolygon ? geometry.polygonOffsets : geometry.lineOffsets;
  const rings = isPolygon ? geometry.ringOffsets : undefined;
  const {ranges, parameters} = slice;
  const bindings = [
    getWGSLKernelBinding('ranges', ranges, 'read_write'),
    getWGSLKernelBinding('parameters', source.parameters),
    getWGSLKernelBinding('localParameters', parameters, 'read_write'),
    getWGSLKernelBinding('parts', parts),
    getWGSLKernelBinding('localFeatures', slice.featureOffsets, 'read_write'),
    ...(geometry.featureOffsets ? [getWGSLKernelBinding('features', geometry.featureOffsets)] : []),
    ...(rings ? [getWGSLKernelBinding('rings', rings)] : []),
    ...(distances ? [getWGSLKernelBinding('distances', distances)] : [])
  ];
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-slice`,
      operation: OPERATION,
      invocationCount: 1,
      bindings,
      declarations: IS_FINITE_BITS_WGSL,
      body: `let sourceRow = ${row}u;
  let distance = ${distances ? 'distances[distancesOffset + sourceRow]' : 'parameters[parametersOffset]'};
  var valid = isFiniteBits(distance);
  var firstPart = ${geometry.featureOffsets ? 'features[featuresOffset + sourceRow]' : 'sourceRow'};
  var endPart = ${geometry.featureOffsets ? 'features[featuresOffset + sourceRow + 1u]' : 'sourceRow + 1u'};
  var firstRing = 0u;
  var endRing = 0u;
  var firstVertex = 0u;
  var endVertex = 0u;
  if (firstPart > endPart || endPart >= ${parts.length}u) { valid = false; }
  if (valid) {
    ${
      rings
        ? `firstRing = parts[partsOffset + firstPart];
    endRing = parts[partsOffset + endPart];
    if (firstRing > endRing || endRing >= ${rings.length}u) {
      valid = false;
    } else {
      firstVertex = rings[ringsOffset + firstRing];
      endVertex = rings[ringsOffset + endRing];
    }`
        : `firstVertex = parts[partsOffset + firstPart];
    endVertex = parts[partsOffset + endPart];`
    }
    if (firstVertex > endVertex || endVertex > ${geometry.positions.length}u) { valid = false; }
  }
  if (!valid) {
    firstPart = 0u; endPart = 0u; firstRing = 0u; endRing = 0u;
    firstVertex = 0u; endVertex = 0u;
  }
  ranges[rangesOffset] = firstPart;
  ranges[rangesOffset + 1u] = endPart;
  ranges[rangesOffset + 2u] = firstRing;
  ranges[rangesOffset + 3u] = endRing;
  ranges[rangesOffset + 4u] = firstVertex;
  ranges[rangesOffset + 5u] = endVertex;
  ranges[rangesOffset + 6u] = select(1u, 0u, valid);
  let suppressStroke = ${isPolygon ? 'false' : 'distance <= 0.0'};
  ranges[rangesOffset + 7u] = select(0u, 1u, suppressStroke);
  localFeatures[localFeaturesOffset] = 0u;
  localFeatures[localFeaturesOffset + 1u] = select(endPart - firstPart, 0u, suppressStroke);
  localParameters[localParametersOffset] = select(0.0, distance, valid);
  localParameters[localParametersOffset + 1u] = parameters[parametersOffset + 1u];
  localParameters[localParametersOffset + 2u] = parameters[parametersOffset + 2u];
  localParameters[localParametersOffset + 3u] = parameters[parametersOffset + 3u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-slice-positions`,
      operation: OPERATION,
      invocationCount: geometry.positions.length,
      bindings: [
        getWGSLKernelBinding('ranges', ranges, 'atomic'),
        getWGSLKernelBinding('positions', geometry.positions),
        getWGSLKernelBinding('localPositions', slice.geometry.positions, 'read_write')
      ],
      declarations: IS_FINITE_BITS_WGSL,
      body: `let firstVertex = atomicLoad(&ranges[rangesOffset + 4u]);
  if (index >= atomicLoad(&ranges[rangesOffset + 5u]) - firstVertex) {
    localPositions[localPositionsOffset + 2u * index] = 0.0;
    localPositions[localPositionsOffset + 2u * index + 1u] = 0.0;
    return;
  }
  let source = firstVertex + index;
  let horizontal = positions[positionsOffset + 2u * source];
  let vertical = positions[positionsOffset + 2u * source + 1u];
  if (atomicLoad(&ranges[rangesOffset + 7u]) != 0u &&
      (!isFiniteBits(horizontal) || !isFiniteBits(vertical))) {
    atomicOr(&ranges[rangesOffset + 6u], 1u);
  }
  localPositions[localPositionsOffset + 2u * index] = horizontal;
  localPositions[localPositionsOffset + 2u * index + 1u] = vertical;`
    })
  ];
  const copyOffsets = (
    name: string,
    input: GraphDataView<'uint32'>,
    output: GraphDataView<'uint32'>,
    rangeIndex: number,
    baseIndex: number
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-slice-${name}`,
      operation: OPERATION,
      invocationCount: output.length,
      bindings: [
        getWGSLKernelBinding('ranges', ranges),
        getWGSLKernelBinding('offsets', input),
        getWGSLKernelBinding('localOffsets', output, 'read_write')
      ],
      body: `let first = ranges[rangesOffset + ${rangeIndex}u];
  let end = ranges[rangesOffset + ${rangeIndex + 1}u];
  let base = ranges[rangesOffset + ${baseIndex}u];
  if (first == end || ranges[rangesOffset + 7u] != 0u) {
    localOffsets[localOffsetsOffset + index] = 0u;
    return;
  }
  let source = first + min(index, end - first);
  localOffsets[localOffsetsOffset + index] = offsets[offsetsOffset + source] - base;`
    });
  if (geometry.kind === 'polygons' && slice.geometry.kind === 'polygons') {
    nodes.push(
      copyOffsets('polygons', geometry.polygonOffsets, slice.geometry.polygonOffsets, 0, 2),
      copyOffsets('rings', geometry.ringOffsets, slice.geometry.ringOffsets, 2, 4)
    );
  } else if (geometry.kind === 'lines' && slice.geometry.kind === 'lines') {
    nodes.push(copyOffsets('lines', geometry.lineOffsets, slice.geometry.lineOffsets, 0, 4));
  }
  return nodes;
}
