// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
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
  createRasterWaveletCopyNode,
  createRasterWaveletStatusNode,
  preflightRasterWaveletDispatch
} from '../wavelet-transform-kernels';
import {captureRasterWaveletGrid} from '../wavelet-transform-parameters';
import {
  buildRasterTemporalWaveletLayout,
  buildRasterTemporalWaveletLevels,
  TEMPORAL_WAVELET_TRANSFORM_ID,
  type GPURasterTemporalWaveletLayout
} from './temporal-wavelet-transform-parameters';

const OPERATION = 'GPURasterTemporalWaveletTransform';

/** Caller-owned packed frames and one-word completeness and overflow status views. */
export type GPURasterTemporalWaveletTransformOutput = {
  /** Packed sint32. Coarsest approximation then detail frames (coarse to fine), or time order. */
  values: GPURasterWaveletTransformOutput['values'];
  status: GPURasterWaveletTransformOutput['status'];
};

/** Construction-time configuration and borrowed views for reversible temporal lifting. */
export type GPURasterTemporalWaveletTransformProps = {
  /** Prefix for graph nodes and transient IDs. Defaults to 'raster-temporal-wavelet-transform'. */
  id?: string;
  /** Common spatial grid of all frames, including their original affine and row order. */
  grid: GPURasterMetadata;
  /** Number of consecutive, equally spaced frames, starting at local time index zero. */
  frameCount: number;
  /** Defaults to one. Up to the first singleton approximation, or one for a singleton input. */
  levelCount?: number;
  /** Packed sint32 view with exactly `frameCount * grid.width * grid.height` words. */
  input: GraphDataView<'sint32'>;
  /** Optional upstream certificate. Supply the forward status when reconstructing coefficients. */
  inputStatus?: GPURasterTemporalWaveletTransformOutput['status'];
  direction: 'forward' | 'inverse';
  output: GPURasterTemporalWaveletTransformOutput;
};

/**
 * Reversible integer CDF 5/3 lifting at each spatial cell across ordered frames.
 * Whole-sample symmetric extension reflects a missing neighbor to the available neighbor of
 * the same parity. The even phase starts at frame zero. A single frame is copied exactly.
 * Spatial addressing is `frame * frameStride + row * rowStride + column` in both directions.
 * Each further level splits only the preceding approximation prefix. The inverse visits these
 * splits in reverse and requires the same frame count and level count as the forward transform.
 *
 * Compile-time: all props, including grid, frame count, level count, direction and view identities.
 * Per-frame: buffer contents, including any supplied status. Only `status.complete = 1`
 * certifies exact coefficients or reconstructed samples. Overflow can leave wrapped values.
 */
export class GPURasterTemporalWaveletTransform implements GPUCommandNodeProducer {
  readonly id: string;
  /** Captured spatial metadata shared by the input, coefficients and reconstructed frames. */
  readonly grid: Readonly<GPURasterMetadata>;
  readonly layout: GPURasterTemporalWaveletLayout;
  /** Finest to coarsest. Each detail band occupies frames [lowFrameCount, frameCount). */
  readonly levels: readonly Pick<GPURasterTemporalWaveletLayout, 'frameCount' | 'lowFrameCount'>[];
  readonly estimatedCommandNodeCount: number;

  private readonly direction: GPURasterTemporalWaveletTransformProps['direction'];
  private readonly ports: ReturnType<typeof captureRasterWaveletPorts>;
  private readonly scratchLength: number;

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
      'levelCount',
      'input',
      'inputStatus',
      'direction',
      'output'
    ]);
    const id = captured.id ?? TEMPORAL_WAVELET_TRANSFORM_ID;
    const {direction} = captured;
    validateOption(id, 'direction', direction, ['forward', 'inverse']);
    const grid = captureRasterWaveletGrid(id, captured.grid);
    const layout = buildRasterTemporalWaveletLayout(id, grid, captured.frameCount);
    const levelCount = captured.levelCount === undefined ? 1 : captured.levelCount;
    const levels = buildRasterTemporalWaveletLevels(id, layout.frameCount, levelCount);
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
    const inverse = direction === 'inverse';
    const hasInnerLevels = levelCount > 1;
    // Each inner forward pass touches at most the first low-pass prefix. A multilevel inverse
    // stages the full atlas before restoring prefixes. Both sizes are bounded by layout.length.
    const scratchLength = !hasInnerLevels
      ? 0
      : inverse
        ? layout.length
        : layout.frameStride * layout.lowFrameCount;
    const estimatedCommandNodeCount = 3 + 2 * (levelCount - 1) + Number(inverse && hasInnerLevels);
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.ports = ports;
    this.id = id;
    this.grid = grid;
    this.layout = layout;
    this.levels = levels;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.direction = direction;
    this.scratchLength = scratchLength;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    const {id, layout, levels, direction, ports, scratchLength} = this;
    const {source, destination, inputStatus, outputStatus} = ports;
    const inverse = direction === 'inverse';
    const {frameStride} = layout;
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
    if (scratchLength > 0) {
      const scratchByteLength = scratchLength * Int32Array.BYTES_PER_ELEMENT;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'temporal scratch',
        scratchByteLength,
        'reduce frameCount or the grid dimensions'
      );
      validateCapacity(
        id,
        'temporal scratch byteLength',
        scratchByteLength,
        Int32Array.BYTES_PER_ELEMENT,
        graph.device.limits.maxBufferSize
      );
    }
    // The first lifting pass and the largest forward prefix copy have the same invocation
    // count. Only staging the full atlas for a multilevel inverse needs a larger dispatch.
    preflightRasterWaveletDispatch(
      graph,
      id,
      inverse && scratchLength > 0 ? layout.length : frameStride * layout.lowFrameCount
    );

    // WebGPU requires separate buffers for the read-only atlas and writable overflow flag.
    const overflow = createContributorTransientView(
      graph,
      `${id}-arithmetic-overflow`,
      'uint32',
      1
    );
    const scratch =
      scratchLength > 0
        ? createContributorTransientView(
            graph,
            `${id}-internal-temporal-scratch`,
            'sint32',
            scratchLength
          )
        : undefined;
    const lift = (
      levelIndex: number,
      levelSource: GraphDataView<'sint32'>,
      levelDestination: GraphDataView<'sint32'>
    ) =>
      // A virtual column is one spatial cell across time. One virtual row is a whole frame.
      createRasterWaveletAxisNode(graph, {
        id: levelIndex === 0 ? `${id}-lift-time` : `${id}-lift-time-level-${levelIndex + 1}`,
        operation: OPERATION,
        shape: {width: frameStride, height: levels[levelIndex].frameCount},
        rowStride: frameStride,
        axis: 'column',
        direction,
        source: levelSource,
        destination: levelDestination,
        overflow
      });
    const nodes = [
      createFillNode(graph, {
        id: `${id}-clear-overflow`,
        operation: OPERATION,
        view: overflow,
        type: 'u32',
        value: '0u'
      })
    ];
    if (!scratch) {
      nodes.push(lift(0, source, destination));
    } else {
      const atlas = inverse ? scratch : destination;
      const workspace = inverse ? destination : scratch;
      nodes.push(
        inverse
          ? createRasterWaveletCopyNode(
              graph,
              `${id}-stage-atlas`,
              source,
              atlas,
              frameStride,
              frameStride,
              OPERATION
            )
          : lift(0, source, atlas)
      );
      for (let pass = 1; pass < levels.length; pass++) {
        const levelIndex = inverse ? levels.length - pass : pass;
        const length = levels[levelIndex].frameCount * frameStride;
        const prefix = (view: GraphDataView<'sint32'>) =>
          graph.createDataView(view.buffer, {
            format: 'sint32',
            byteOffset: view.byteOffset,
            length
          });
        const atlasPrefix = prefix(atlas);
        const workspacePrefix = prefix(workspace);
        nodes.push(
          lift(levelIndex, atlasPrefix, workspacePrefix),
          // Only copy the prefix back. Detail bands outside it stay in the atlas.
          createRasterWaveletCopyNode(
            graph,
            `${id}-copy-time-level-${levelIndex + 1}`,
            workspacePrefix,
            atlasPrefix,
            frameStride,
            frameStride,
            OPERATION
          )
        );
      }
      if (inverse) nodes.push(lift(0, atlas, destination));
    }
    nodes.push(
      createRasterWaveletStatusNode(
        graph,
        `${id}-publish-status`,
        overflow,
        outputStatus,
        inputStatus,
        OPERATION
      )
    );
    return nodes;
  }
}
