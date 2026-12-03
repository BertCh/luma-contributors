// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateMaximumCount,
  validateOption,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_GRID_MAXIMUM_CELL_COUNT} from '../../raster-band-utils';
import {
  captureRasterWaveletPorts,
  type GPURasterWaveletTransformOutput
} from '../gpu-raster-wavelet-transform';
import {
  createRasterWaveletAxisNode,
  createRasterWaveletStatusNode,
  preflightRasterWaveletDispatch
} from '../wavelet-transform-kernels';
import {captureRasterWaveletGrid} from '../wavelet-transform-parameters';
import {
  buildRasterTemporalWaveletLayout,
  TEMPORAL_WAVELET_TRANSFORM_ID,
  type GPURasterTemporalWaveletLayout
} from './temporal-wavelet-transform-parameters';

const OPERATION = 'GPURasterTemporalWaveletTransform';

/** Caller-owned packed frames and one-word completeness and overflow status views. */
export type GPURasterTemporalWaveletTransformOutput = {
  /** Packed sint32. Approximation followed by detail frames for forward, time order for inverse. */
  values: GPURasterWaveletTransformOutput['values'];
  status: GPURasterWaveletTransformOutput['status'];
};

/** Construction-time configuration and borrowed views for one temporal decomposition. */
export type GPURasterTemporalWaveletTransformProps = {
  /** Prefix for graph nodes and transient IDs. Defaults to 'raster-temporal-wavelet-transform'. */
  id?: string;
  /** Common spatial grid of all frames, including their original affine and row order. */
  grid: GPURasterMetadata;
  /** Number of consecutive, equally spaced frames, starting at local time index zero. */
  frameCount: number;
  /** Packed sint32 view with exactly `frameCount * grid.width * grid.height` words. */
  input: GraphDataView<'sint32'>;
  /** Optional upstream certificate. Supply the forward status when reconstructing coefficients. */
  inputStatus?: GPURasterTemporalWaveletTransformOutput['status'];
  direction: 'forward' | 'inverse';
  output: GPURasterTemporalWaveletTransformOutput;
};

/**
 * Single-level reversible integer CDF 5/3 lifting at each spatial cell across ordered frames.
 * Whole-sample symmetric extension reflects a missing neighbor to the available neighbor of
 * the same parity. The even phase starts at frame zero. A single frame is copied exactly.
 * Spatial addressing is `frame * frameStride + row * rowStride + column` in both directions.
 *
 * Compile-time: all props, including grid, frame count, direction and view identities.
 * Per-frame: buffer contents, including any supplied status. Only `status.complete = 1`
 * certifies exact coefficients or reconstructed samples. Overflow can leave wrapped values.
 */
export class GPURasterTemporalWaveletTransform implements GPUCommandNodeProducer {
  readonly id: string;
  /** Captured spatial metadata shared by the input, coefficients and reconstructed frames. */
  readonly grid: Readonly<GPURasterMetadata>;
  readonly layout: GPURasterTemporalWaveletLayout;

  private readonly direction: GPURasterTemporalWaveletTransformProps['direction'];
  private readonly ports: ReturnType<typeof captureRasterWaveletPorts>;

  constructor(props: GPURasterTemporalWaveletTransformProps) {
    validateRequirement(
      TEMPORAL_WAVELET_TRANSFORM_ID,
      props !== null && typeof props === 'object',
      'props must be a temporal wavelet transform configuration object'
    );
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'frameCount',
      'input',
      'inputStatus',
      'direction',
      'output'
    ]);
    const id = captured.id ?? TEMPORAL_WAVELET_TRANSFORM_ID;
    validateOption(id, 'direction', captured.direction, ['forward', 'inverse']);
    const grid = captureRasterWaveletGrid(id, captured.grid);
    const layout = buildRasterTemporalWaveletLayout(id, grid, captured.frameCount);
    const ports = captureRasterWaveletPorts(
      id,
      captured.input,
      'input',
      captured.inputStatus,
      captured.output,
      layout.length,
      layout.length
    );
    // WGSL indexes relative to the aligned binding, including any prefix before the view.
    for (const [path, view] of [
      ['input', ports.source],
      ['output.values', ports.destination]
    ] as const) {
      validateMaximumCount(
        id,
        `${path} aligned binding word count`,
        view.length + getViewElementOffset(view),
        RASTER_GRID_MAXIMUM_CELL_COUNT
      );
    }
    this.ports = ports;
    this.id = id;
    this.grid = grid;
    this.layout = layout;
    this.direction = captured.direction;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, layout, direction, ports} = this;
    const {source, destination, inputStatus, outputStatus} = ports;
    validateGraphChunkBindingRanges(graph, id, {
      input: source,
      'inputStatus.complete': inputStatus?.complete,
      'inputStatus.overflow': inputStatus?.overflow,
      'output.values': destination,
      'output.status.complete': outputStatus.complete,
      'output.status.overflow': outputStatus.overflow
    });
    validateCapacity(
      id,
      'status storage bindings',
      inputStatus ? 5 : 3,
      1,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    preflightRasterWaveletDispatch(graph, id, layout.frameStride * layout.lowFrameCount);

    const overflow = createTransientView(graph, `${id}-arithmetic-overflow`, 'uint32', 1);
    return [
      createFillNode(graph, {
        id: `${id}-clear-overflow`,
        operation: OPERATION,
        view: overflow,
        type: 'u32',
        value: '0u'
      }),
      // A virtual column is one spatial cell across time. One virtual row is a whole frame.
      createRasterWaveletAxisNode(graph, {
        id: `${id}-lift-time`,
        operation: OPERATION,
        shape: {width: layout.frameStride, height: layout.frameCount},
        rowStride: layout.frameStride,
        axis: 'column',
        direction,
        source,
        destination,
        overflow
      }),
      createRasterWaveletStatusNode(
        graph,
        `${id}-publish-status`,
        overflow,
        outputStatus,
        inputStatus,
        OPERATION
      )
    ];
  }
}
