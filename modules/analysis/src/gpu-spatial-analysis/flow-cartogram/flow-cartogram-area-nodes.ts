// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {getOffsetRangeSearchSource} from '../../raster-analysis/polygon-rasterization/polygon-rasterization-parameters';

export type FlowAreaGeometry = {
  positions: GraphDataView<'float32x2'>;
  ringOffsets: GraphDataView<'uint32'>;
  polygonOffsets: GraphDataView<'uint32'>;
  featureOffsets: GraphDataView<'uint32'>;
};

/** Measure each ring around its own first vertex before composing the nested GeoArrow offsets. */
export function createFlowAreaNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  geometry: FlowAreaGeometry,
  areas: GraphDataView<'float32'>
): readonly GPUCommandNode<Parameters>[] {
  const {positions, ringOffsets, polygonOffsets, featureOffsets} = geometry;
  const ringCount = ringOffsets.length - 1;
  const polygonCount = polygonOffsets.length - 1;
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const edgeAreas = scratch('edge-areas', positions.length);
  const ringAreas = scratch('ring-areas', ringCount);
  const signedRings = scratch('shell-and-hole-areas', ringCount);
  const polygonAreas = scratch('polygon-areas', polygonCount);
  const bind = getWGSLKernelBinding;
  const reduce = (
    name: string,
    input: GraphDataView<'float32'>,
    offsets: GraphDataView<'uint32'>,
    output: GraphDataView<'float32'>
  ) =>
    new GPUSegmentedReduction({
      id: `${id}-${name}`,
      input,
      segmentOffsets: offsets,
      output,
      operation: 'sum'
    }).getCommandNodes(graph);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-edge-cross`,
      operation: 'GPUFlowCartogram',
      invocationCount: positions.length,
      bindings: [
        bind('vertices', positions),
        bind('rings', ringOffsets),
        bind('edgeAreas', edgeAreas, 'read_write')
      ],
      declarations: `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${getOffsetRangeSearchSource('findRing', 'rings', ringCount)}
fn getPosition(vertex: u32) -> vec2f {
  let offset = verticesOffset + 2u * vertex;
  return vec2f(vertices[offset], vertices[offset + 1u]);
}`,
      body: `let ring = findRing(index);
var area = 0.0;
if (ring < ${ringCount}u) {
  let first = rings[ringsOffset + ring];
  let last = rings[ringsOffset + ring + 1u];
  let next = select(index + 1u, first, index + 1u == last);
  let origin = getPosition(first);
  if (index != first && next != first) {
    let start = getPosition(index);
    let finish = getPosition(next);
    let relativeStart = start - origin;
    let relativeFinish = finish - origin;
    let positive = relativeStart.x * relativeFinish.y;
    let negative = relativeStart.y * relativeFinish.x;
    let determinant = positive - negative;
    let bound = 3.0e-7 * (abs(positive) + abs(negative));
    if (abs(determinant) > bound) {
      area = 0.5 * determinant;
    } else if ((relativeStart.x != 0.0 && relativeFinish.y != 0.0) ||
               (relativeStart.y != 0.0 && relativeFinish.x != 0.0)) {
      // Preserve the low bits of both products, including cancellation after translation.
      area = 0.5 * orientExactDeterminant(origin, start, finish);
    }
  }
}
edgeAreas[edgeAreasOffset + index] = area;`
    }),
    ...reduce('ring-area', edgeAreas, ringOffsets, ringAreas),
    createWGSLKernelNode(graph, {
      id: `${id}-ring-roles`,
      operation: 'GPUFlowCartogram',
      invocationCount: ringCount,
      bindings: [
        bind('ringAreas', ringAreas),
        bind('polygons', polygonOffsets),
        bind('signedRings', signedRings, 'read_write')
      ],
      declarations: getOffsetRangeSearchSource('findPolygon', 'polygons', polygonCount),
      body: `let polygon = findPolygon(index);
var area = 0.0;
if (polygon < ${polygonCount}u) {
  let magnitude = abs(ringAreas[ringAreasOffset + index]);
  area = select(-magnitude, magnitude, index == polygons[polygonsOffset + polygon]);
}
signedRings[signedRingsOffset + index] = area;`
    }),
    ...reduce('polygon-area', signedRings, polygonOffsets, polygonAreas),
    ...reduce('feature-area', polygonAreas, featureOffsets, areas)
  ];
}
