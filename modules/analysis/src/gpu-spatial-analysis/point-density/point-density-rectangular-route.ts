// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** Matches the endpoint threshold of getRectangularGridCoordinate. */
const WIDE_BOUND_MAGNITUDE = 2 ** 125;

/** At this magnitude a wide axis can flush the reciprocal used by published grid kernels. */
export function hasWidePointDensityBounds(bounds: readonly number[]): boolean {
  return bounds.some(value => Math.abs(Math.fround(value)) >= WIDE_BOUND_MAGNITUDE);
}

/** Wide frames replace the published grid results with the reductions of their exact keys.
 * On ordinary frames leave the published words untouched, including the float sum bits.
 */
export function createPointDensityWideResultNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    bounds: GraphDataView<'float32x4'>;
    keyed: GraphDataView<'uint32'> | GraphDataView<'float32'>;
    output: GraphDataView<'uint32'> | GraphDataView<'float32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: props.id,
    operation: 'GPUPointDensity',
    variant: 'publish-wide-grid-result',
    invocationCount: props.output.length,
    bindings: [
      {name: 'boundsWords', view: props.bounds, type: 'u32', access: 'read'},
      {name: 'keyedWords', view: props.keyed, type: 'u32', access: 'read'},
      {name: 'resultWords', view: props.output, type: 'u32', access: 'read_write'}
    ],
    body: `let boundMagnitude = max(
    max(boundsWords[boundsWordsOffset] & 0x7fffffffu, boundsWords[boundsWordsOffset + 1u] & 0x7fffffffu),
    max(boundsWords[boundsWordsOffset + 2u] & 0x7fffffffu, boundsWords[boundsWordsOffset + 3u] & 0x7fffffffu)
  );
  if (boundMagnitude >= 0x7e000000u && boundMagnitude < 0x7f800000u) {
    resultWords[resultWordsOffset + index] = keyedWords[keyedWordsOffset + index];
  }`
  });
}
