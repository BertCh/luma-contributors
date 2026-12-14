// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPU_CAMERA_AVAILABILITY} from '../../analysis-core/contracts/camera-geometry';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUModelTensorInputOutput} from '../model-tensor/index';
import {
  MODEL_TENSOR_WORKGROUP_SIZE,
  validateModelTensorDispatch,
  validateModelTensorResources,
  validateModelTensorScratch,
  validateModelTensorView
} from '../model-tensor/model-tensor-kernels';
import {COMPOSITE_RGB_BYTE_ON_WHITE_WGSL} from './byte-image-resize';
import {
  captureVideoFrameTextureSource,
  declareSampledVideoFrame,
  validateVideoFrameTextureSource,
  type GPUVideoFrameTextureSource
} from './gpu-video-frame-tensor';
import {declareSmolVLMByteResize, planSmolVLMByteResize} from './smolvlm-frame-kernels';
import {
  getGPUSmolVLMFramePlan,
  SMOLVLM_FRAME_ID,
  SMOLVLM_FRAME_TILE_SIZE,
  type GPUSmolVLMFramePlan
} from './smolvlm-frame-parameters';

type Tile = GPUModelTensorInputOutput & {tensor: GraphDataView<'float32'>};
const TILE_PIXELS = SMOLVLM_FRAME_TILE_SIZE ** 2;

export type GPUSmolVLMFrameTilesOutput = {
  /** Ordered, caller-owned FP32 NCHW tiles with a validity mask and certificate per tile. */
  tiles: readonly GPUModelTensorInputOutput[];
};

export type GPUSmolVLMFrameTilesProps = {
  id?: string;
  device: Device;
  /** Use an unavailable source in a separate graph over the same output buffers to clear a dropout. */
  source:
    | GPUVideoFrameTextureSource
    | Readonly<{kind: 'unavailable'; sourceSize: GPUSmolVLMFramePlan['sourceSize']}>;
  /** Optional one-word availability for a supplied texture. Exactly one admits this frame. */
  availability?: GraphDataView<'uint32'>;
  output: GPUSmolVLMFrameTilesOutput;
};

/**
 * Prepares one frame using the SmolVLM-256M-Instruct checkpoint's default split-image processor.
 * Resizes byte RGBA to the 2048-long-edge grid, then to the split grid. Crops 512-square tiles
 * row-major and appends a 512-square global view. Composites and normalizes after the last resize.
 *
 * Compile-time: texture topology, source dimensions and destination views.
 * Per-frame: texels or external binding and optional availability. The external graph requires a
 * fresh binding on every submission. To clear on a missing frame, submit a separately compiled
 * unavailable-source graph with the same destination buffers. Caller retains frame stamps.
 */
export class GPUSmolVLMFrameTiles implements GPUCommandNodeProducer {
  readonly id: string;
  readonly plan: GPUSmolVLMFramePlan;
  readonly estimatedCommandNodeCount: number;
  private readonly graph: GPUCommandGraph;
  private readonly callerViews: Readonly<Record<string, GraphDataView | undefined>>;
  private readonly availability?: GraphDataView<'uint32'>;
  private readonly tiles: readonly Tile[];
  private readonly frame?: {
    source: GPUVideoFrameTextureSource;
    firstResize: ReturnType<typeof planSmolVLMByteResize>;
    splitResize?: ReturnType<typeof planSmolVLMByteResize>;
    globalResize: ReturnType<typeof planSmolVLMByteResize>;
  };

  constructor(inputProps: GPUSmolVLMFrameTilesProps) {
    const {
      id = SMOLVLM_FRAME_ID,
      device,
      source: input,
      availability,
      output
    } = captureConstructionFields(inputProps, ['id', 'device', 'source', 'availability', 'output']);
    validateRequirement(id, device?.type === 'webgpu', 'device must be WebGPU');
    const source =
      input?.kind === 'unavailable'
        ? {kind: 'unavailable' as const, sourceSize: input.sourceSize}
        : captureVideoFrameTextureSource(id, input);
    const sourceDimensions =
      source.kind === 'unavailable' ? source.sourceSize : getTextureSize(source);
    const plan = getGPUSmolVLMFramePlan(sourceDimensions, id);
    const outputTiles = output?.tiles;
    validateRequirement(
      id,
      Array.isArray(outputTiles),
      'output.tiles must supply an array of prepared tiles'
    );
    validateCapacity(
      id,
      'output.tiles.length',
      outputTiles.length,
      plan.tiles.length,
      plan.tiles.length
    );
    const outputs: Record<string, GraphDataView> = {};
    const tiles = plan.tiles.map((_, index): Tile => {
      const tile = outputTiles[index];
      const path = `output.tiles[${index}]`;
      validateRequirement(
        id,
        Boolean(tile),
        `${path} must supply tensor, validity and status.complete`
      );
      const {tensor, validity, status} = captureConstructionFields(tile, [
        'tensor',
        'validity',
        'status'
      ]);
      validateRequirement(id, Boolean(status), `${path}.status must supply complete`);
      const capturedStatus = captureWritableStatusFields(id, status, ['complete']);
      validateModelTensorView(id, `${path}.tensor`, tensor, 'float32', 3 * TILE_PIXELS);
      validateModelTensorView(id, `${path}.validity`, validity, 'uint32', TILE_PIXELS);
      validateModelTensorView(id, `${path}.status.complete`, capturedStatus.complete, 'uint32', 1);
      outputs[`${path}.tensor`] = tensor;
      outputs[`${path}.validity`] = validity;
      outputs[`${path}.status.complete`] = capturedStatus.complete;
      return {tensor: tensor as GraphDataView<'float32'>, validity, status: capturedStatus};
    });
    if (availability !== undefined) {
      validateRequirement(
        id,
        source.kind !== 'unavailable',
        'availability requires a texture source'
      );
      validateModelTensorView(id, 'availability', availability, 'uint32', 1);
    }
    const graph = tiles[0].tensor.buffer.graph as GPUCommandGraph;
    this.callerViews = validateModelTensorResources(id, device, graph, {availability}, outputs);
    let estimatedCommandNodeCount = tiles.length;
    if (source.kind !== 'unavailable') {
      validateVideoFrameTextureSource(id, device, graph, source);
      const firstResize = planSmolVLMByteResize(id, plan.sourceSize, plan.firstResizeSize);
      const needsSplitResize = plan.firstResizeSize.some(
        (dimension, axis) => dimension !== plan.splitSize[axis]
      );
      const splitResize = needsSplitResize
        ? planSmolVLMByteResize(id, plan.firstResizeSize, plan.splitSize)
        : undefined;
      const globalResize = planSmolVLMByteResize(id, plan.splitSize, plan.tensorSize);
      const resizes = splitResize
        ? [firstResize, splitResize, globalResize]
        : [firstResize, globalResize];
      for (const resize of resizes) {
        validateModelTensorDispatch(id, device, resize.horizontalPixelCount, 3);
        validateModelTensorDispatch(id, device, resize.destinationPixelCount, 3);
        validateModelTensorScratch(id, device, {
          'resize coefficients': resize.coefficients.byteLength,
          'horizontal byte RGBA': resize.horizontalPixelCount * Uint32Array.BYTES_PER_ELEMENT,
          'vertical byte RGBA': resize.destinationPixelCount * Uint32Array.BYTES_PER_ELEMENT
        });
      }
      // Each resize uploads coefficients and runs two axes. Opaque inputs add one render pass.
      estimatedCommandNodeCount += resizes.length * 3 + Number(source.kind === 'external');
      this.frame = {source, firstResize, splitResize, globalResize};
    }
    validateModelTensorDispatch(
      id,
      device,
      TILE_PIXELS,
      3 + Number(Boolean(this.frame)) + Number(availability !== undefined)
    );
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.plan = plan;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.graph = graph;
    this.availability = availability;
    this.tiles = tiles;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan, frame, availability} = this;
    validateRequirement(id, graph === this.graph, 'graph must match the graph of the caller views');
    validateGraphChunkBindingRanges(graph, id, this.callerViews);
    const nodes: GPUCommandNode<Parameters>[] = [];
    let split: GraphDataView<'uint32'> | undefined;
    let global: GraphDataView<'uint32'> | undefined;
    if (frame) {
      const sampled = declareSampledVideoFrame(graph, id, frame.source, nodes);
      const first = declareSmolVLMByteResize(
        graph,
        id,
        'resize-source',
        frame.firstResize,
        sampled,
        nodes
      );
      split = frame.splitResize
        ? declareSmolVLMByteResize(graph, id, 'resize-split', frame.splitResize, first, nodes)
        : first;
      global = declareSmolVLMByteResize(
        graph,
        id,
        'resize-global',
        frame.globalResize,
        split,
        nodes
      );
    }
    for (const [tileIndex, tile] of this.tiles.entries()) {
      const {
        kind,
        origin: [left, top]
      } = plan.tiles[tileIndex];
      const side = SMOLVLM_FRAME_TILE_SIZE;
      const sourceWidth = kind === 'global' ? side : plan.splitSize[0];
      const sourcePixels = kind === 'global' ? global : split;
      const usable = availability
        ? `availability[availabilityOffset] == ${GPU_CAMERA_AVAILABILITY.available}u`
        : String(Boolean(sourcePixels));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-publish-tile-${tileIndex}`,
          operation: id,
          invocationCount: TILE_PIXELS,
          workgroupSize: MODEL_TENSOR_WORKGROUP_SIZE,
          bindings: [
            ...(sourcePixels ? [getWGSLKernelBinding('sourcePixels', sourcePixels)] : []),
            getWGSLKernelBinding('tensorValues', tile.tensor, 'read_write'),
            getWGSLKernelBinding('validity', tile.validity, 'read_write'),
            getWGSLKernelBinding('complete', tile.status.complete, 'read_write'),
            ...(availability ? [getWGSLKernelBinding('availability', availability)] : [])
          ],
          declarations: sourcePixels
            ? /* wgsl */ `
${COMPOSITE_RGB_BYTE_ON_WHITE_WGSL}
override SOURCE_WIDTH: u32;
override TILE_LEFT: u32;
override TILE_TOP: u32;
`
            : undefined,
          constants: sourcePixels
            ? {SOURCE_WIDTH: sourceWidth, TILE_LEFT: left, TILE_TOP: top}
            : undefined,
          body: /* wgsl */ `
let usable = ${usable};
var values = vec3f(0.0);
${
  sourcePixels
    ? /* wgsl */ `
if (usable) {
  let column = index % ${side}u + TILE_LEFT;
  let row = index / ${side}u + TILE_TOP;
  let color = unpack4x8unorm(sourcePixels[sourcePixelsOffset + row * SOURCE_WIDTH + column]);
  let rgb = vec3i(compositeRGBByteOnWhite(color, 0u), compositeRGBByteOnWhite(color, 1u),
    compositeRGBByteOnWhite(color, 2u));
  values = 2.0 * vec3f(rgb) / 255.0 - vec3f(1.0);
}
`
    : ''
}
let base = tensorValuesOffset + index;
tensorValues[base] = values.r;
tensorValues[base + ${TILE_PIXELS}u] = values.g;
tensorValues[base + ${2 * TILE_PIXELS}u] = values.b;
validity[validityOffset + index] = u32(usable);
if (index == 0u) { complete[completeOffset] = u32(usable); }
`
        })
      );
    }
    return nodes;
  }
}

function getTextureSize(source: GPUVideoFrameTextureSource): GPUSmolVLMFramePlan['sourceSize'] {
  const texture = source.kind === 'texture' ? source.view : source.texture;
  return [texture.width, texture.height];
}
