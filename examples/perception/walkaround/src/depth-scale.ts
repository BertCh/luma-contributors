// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUDepthScaleConsistency,
  getGPUDepthScaleConsistencyParameterValues
} from '../../../../modules/analysis/src/raster-analysis/depth-scale-consistency/index';
import {addWalkaroundKernel, getBindings, IMAGE_WGSL, PUBLISH_SCALE} from './kernels';
import type {Column, WalkaroundBuffers, WalkaroundColumns, WalkaroundGraph} from './resources';
import {MAXIMUM_DEPTH_SCALE_FRAME_GAP} from '../../../../modules/analysis/src/raster-analysis/depth-scale-consistency/depth-scale-consistency-parameters';
import {DEPTH_INTERVAL, IMAGE, PIXELS} from './scene';

export function packWalkaroundScaleParameters(frameGap = 1): Float32Array {
  return getGPUDepthScaleConsistencyParameterValues({
    processNoise: 0.02 / DEPTH_INTERVAL,
    measurementNoise: 0.002,
    minimumInlierCount: 7,
    frameGap: Math.min(frameGap, MAXIMUM_DEPTH_SCALE_FRAME_GAP)
  });
}

/** Match Z only when the reference has been transformed to the current pinhole. */
export function addWalkaroundDepthScale(
  graph: WalkaroundGraph,
  buffers: WalkaroundBuffers,
  columns: WalkaroundColumns,
  mode: 'replay' | 'video'
): void {
  const buffer = buffers.column.bind(buffers);
  const view = (column: Column<'float32'>, validity: Column<'uint32'>) => ({
    id: column.buffer.id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: graph.view(column)},
    validity: graph.view(validity)
  });
  const state = buffer('depth-scale-state', 'float32', 4, Float32Array.of(0, 0.02, 0, 1));
  const scaledDepth = buffer('scaled-depth', 'float32', PIXELS);
  const scaledValidity = buffer('scaled-depth-validity', 'uint32', PIXELS);
  const reference =
    mode === 'replay'
      ? {
          depth: view(columns.depth, columns.validity),
          pixelRows: graph.view(
            buffer(
              'scale-sample-rows',
              'uint32',
              63,
              Uint32Array.from(
                {length: 63},
                (_, index) =>
                  Math.floor(((Math.floor(index / 9) + 1) * IMAGE.height) / 8) * IMAGE.width +
                  Math.floor((((index % 9) + 1) * IMAGE.width) / 10)
              )
            )
          ),
          propagated: graph.view(
            buffer('scale-reference-is-propagated', 'uint32', 1, Uint32Array.of(1))
          )
        }
      : {
          // Optical flow preserves previous-camera Z. An invalid landmark lets the producer apply
          // the unit-scale prior without observing a ratio from the transported display raster.
          layout: 'landmarks' as const,
          depth: view(
            buffer('missing-metric-depth', 'float32', 1),
            buffer('missing-metric-validity', 'uint32', 1)
          ),
          pixelRows: graph.view(buffer('missing-metric-pixel', 'uint32', 1)),
          status: {complete: graph.view(buffer('metric-reference-unavailable', 'uint32', 1))}
        };
  graph.add(
    new GPUDepthScaleConsistency({
      grid: IMAGE,
      depth: view(columns.rawDepth, columns.rawValidity),
      reference,
      state: graph.view(state),
      parameters: graph.view(columns.scaleParameters),
      output: {
        depth: view(scaledDepth, scaledValidity),
        scale: graph.view(columns.scale),
        variance: graph.view(columns.scaleVariance),
        ...graph.status(buffers, 'validity', 'inlierCount'),
        status: graph.status(
          buffers,
          'complete',
          'invalidCount',
          'approximation',
          'inputIncomplete'
        )
      }
    })
  );
  addWalkaroundKernel(
    graph,
    'publish-fresh-depth',
    PIXELS,
    [
      ['scaledDepth', scaledDepth],
      ['scaledValidity', scaledValidity],
      ...getBindings(columns, [], ['age', 'depth', 'validity'])
    ],
    PUBLISH_SCALE,
    IMAGE_WGSL
  );
}
