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
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterReprojectionMethod} from '../gpu-raster-reprojection';
import {
  getRasterResamplingFilter,
  RASTER_REPROJECTION_SAFE_COORDINATE
} from './raster-reprojection-filters';

// Four uint32 reductions, each with at most four 256-way levels and one final copy, plus
// one destination-coordinate pass and one bounds publication pass.
export const REPROJECTION_WINDOW_COMMAND_NODE_ALLOWANCE = 22;

// One interleaved float32 coordinate pair per destination row, addressed by uint32.
export const MAXIMUM_REPROJECTION_WINDOW_DESTINATION_CELL_COUNT = 0x7fffffff;

export type RasterReprojectionWindow = {
  capacity: number;
  /** Packed [left, top, width, height], zero dimensions on empty support or overflow. */
  bounds: GraphDataView<'uint32'>;
  coordinates: GraphDataView<'float32'>;
  candidateOverflow: GraphDataView<'uint32'>;
};

export const READ_REPROJECTION_WINDOW_WGSL = /* wgsl */ `
let windowLeft = rasterWindow[rasterWindowOffset];
let windowTop = rasterWindow[rasterWindowOffset + 1u];
let windowWidth = rasterWindow[rasterWindowOffset + 2u];
let windowHeight = rasterWindow[rasterWindowOffset + 3u];`;

function getRasterSupportWGSL(method: GPURasterReprojectionMethod): string {
  const resamplingFilter = getRasterResamplingFilter(method);
  // At lattice centers, both signed filters have exact cardinal weights. Else take the
  // nominal support, including very small weights that may round to zero in the sampler.
  const support = resamplingFilter
    ? /* wgsl */ `
  let fullSupport = vec2i(base + (${resamplingFilter.firstOffset}), base + ${resamplingFilter.lastOffset});
  return select(fullSupport, vec2i(base), coordinate == baseCoordinate);`
    : method === 'nearest'
      ? 'return vec2i(base + select(0, 1, fract(coordinate) >= 0.5));'
      : // Match the bilinear sampler's geometric support. At a center both endpoints coincide.
        'return vec2i(base, i32(ceil(coordinate)));';
  return /* wgsl */ `
fn reprojectionSupport(coordinate: f32) -> vec2i {
  let baseCoordinate = floor(coordinate);
  let base = i32(baseCoordinate);
  ${support}
}`;
}

/** Bounds the actual destination samples rather than assuming projected edges or corners are extrema. */
export function createRasterReprojectionWindowNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  window: RasterReprojectionWindow,
  source: GPURasterMetadata,
  method: GPURasterReprojectionMethod,
  coordinateKernel: Pick<
    WGSLKernelProps<Parameters>,
    'invocationCount' | 'bindings' | 'declarations' | 'modules' | 'defines' | 'body'
  >
): readonly GPUCommandNode<Parameters>[] {
  const operation = 'GPURasterTileReprojection';
  const edges = (['left', 'top', 'right', 'bottom'] as const).map((name, index) => ({
    name,
    operation: index < 2 ? ('min' as const) : ('max' as const),
    candidates: createTransientView(
      graph,
      `${id}-${name}-candidates`,
      'uint32',
      coordinateKernel.invocationCount
    ),
    result: createTransientView(graph, `${id}-${name}`, 'uint32', 1)
  }));
  const candidates = createWGSLKernelNode(graph, {
    ...coordinateKernel,
    id: `${id}-candidates`,
    operation,
    bindings: [
      ...coordinateKernel.bindings,
      {name: 'coordinates', view: window.coordinates, type: 'f32', access: 'read_write'},
      ...edges.map(({name, candidates}) => ({
        name,
        view: candidates,
        type: 'u32' as const,
        access: 'read_write' as const
      }))
    ],
    declarations: `${coordinateKernel.declarations}\n${getRasterSupportWGSL(method)}`,
    body: /* wgsl */ `${coordinateKernel.body}
// The lower sentinel is above the last source index. Upper bounds are exclusive, so
// zero is neutral for the corresponding max reduction, including when every row is invalid.
var lower = vec2u(${source.width}u, ${source.height}u);
var upper = vec2u(0u);
let usable = valid && abs(column) <= ${RASTER_REPROJECTION_SAFE_COORDINATE}.0 && abs(row) <= ${RASTER_REPROJECTION_SAFE_COORDINATE}.0;
let missing = bitcast<f32>(0x7fc00000u | (index & 0u));
coordinates[coordinatesOffset + 2u * index] = select(missing, column, usable);
coordinates[coordinatesOffset + 2u * index + 1u] = select(missing, row, usable);
if (usable) {
  let columnSupport = reprojectionSupport(column);
  let rowSupport = reprojectionSupport(row);
  let insideLower = max(vec2i(0), vec2i(columnSupport.x, rowSupport.x));
  let insideUpper = min(vec2i(${source.width}, ${source.height}), vec2i(columnSupport.y, rowSupport.y) + vec2i(1));
  if (all(insideLower < insideUpper)) {
    lower = vec2u(insideLower);
    upper = vec2u(insideUpper);
  }
}
left[leftOffset + index] = lower.x;
top[topOffset + index] = lower.y;
right[rightOffset + index] = upper.x;
bottom[bottomOffset + index] = upper.y;`
  });

  const reductions = edges.flatMap(edge =>
    new GPUReduction({
      id: `${id}-reduce-${edge.name}`,
      input: edge.candidates,
      output: edge.result,
      operation: edge.operation
    }).getCommandNodes(graph)
  );
  const publish = createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation,
    invocationCount: 1,
    bindings: [
      ...edges.map(({name, result}) => ({
        name,
        view: result,
        type: 'u32' as const,
        access: 'read' as const
      })),
      {name: 'rasterWindow', view: window.bounds, type: 'u32', access: 'read_write'},
      {name: 'candidateOverflow', view: window.candidateOverflow, type: 'u32', access: 'read_write'}
    ],
    body: /* wgsl */ `
let lower = vec2u(left[leftOffset], top[topOffset]);
let upper = vec2u(right[rightOffset], bottom[bottomOffset]);
var shape = vec2u(0u);
var overflow = false;
if (all(lower < upper)) {
  shape = upper - lower;
  overflow = shape.x > ${window.capacity}u / shape.y;
  if (overflow) { shape = vec2u(0u); }
}
let origin = select(vec2u(0u), lower, all(shape > vec2u(0u)));
rasterWindow[rasterWindowOffset] = origin.x;
rasterWindow[rasterWindowOffset + 1u] = origin.y;
rasterWindow[rasterWindowOffset + 2u] = shape.x;
rasterWindow[rasterWindowOffset + 3u] = shape.y;
candidateOverflow[candidateOverflowOffset] = u32(overflow);`
  });
  return [candidates, ...reductions, publish];
}
