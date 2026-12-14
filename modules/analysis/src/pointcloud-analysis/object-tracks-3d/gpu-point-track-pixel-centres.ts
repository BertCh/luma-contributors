// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_CAMERA_GEOMETRY_WGSL} from '../../analysis-core/contracts/camera-geometry';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT,
  MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT
} from './object-tracks-3d-parameters';

/** Bounds the packed XY binding by the consuming tracker's maximum clip shape. */
const MAXIMUM_POINT_TRACK_PAIR_COUNT =
  MAXIMUM_OBJECT_TRACKS_3D_QUERY_COUNT * MAXIMUM_OBJECT_TRACKS_3D_FRAME_COUNT;

export type GPUPointTrackPixelCentresProps = {
  id?: string;
  /** GPUVideoPointTracking's packed query-major edge-origin XY output. */
  positions: GraphDataView<'float32'>;
  /** Same packed order in integer-centre coordinates. Forward validity and occlusion unchanged. */
  output: GraphDataView<'float32'>;
};

/** Pixel format boundary only. The fixed views can be reused on subsequent submissions. */
export class GPUPointTrackPixelCentres implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly positions: GraphDataView<'float32'>;
  private readonly output: GraphDataView<'float32'>;

  constructor({
    id = 'gpu-point-track-pixel-centres',
    positions,
    output
  }: GPUPointTrackPixelCentresProps) {
    const identity = {id, contributor: 'GPUPointTrackPixelCentres'};
    validateSinglePackedView(positions, ['float32'], identity, 'positions');
    validateSinglePackedView(output, ['float32'], identity, 'output');
    validateCapacity(
      id,
      'positions.length / 2',
      positions.length / 2,
      1,
      MAXIMUM_POINT_TRACK_PAIR_COUNT
    );
    validateViewLength(id, 'output', output, positions.length);
    validateGraphOutputsDisjointFromInputs(id, {output}, {positions});
    this.id = id;
    this.positions = positions;
    this.output = output;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, positions, output} = this;
    validateGraphChunkBindingRanges(graph, id, {positions, output});
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-convert`,
        operation: 'GPUPointTrackPixelCentres',
        invocationCount: positions.length,
        bindings: [
          getWGSLKernelBinding('positions', positions),
          getWGSLKernelBinding('centres', output, 'read_write')
        ],
        declarations: GPU_CAMERA_GEOMETRY_WGSL,
        body: /* wgsl */ `
          let edge = positions[positionsOffset + index];
          let centre = pixelEdgeToCentre(edge);
          // Keep an out-of-frame edge coordinate below the top-left pixel's inclusive bound.
          centres[centresOffset + index] = select(
            centre, -0.5000000596046448, edge < 0.0 && centre == -0.5
          );`
      })
    ];
  }
}
