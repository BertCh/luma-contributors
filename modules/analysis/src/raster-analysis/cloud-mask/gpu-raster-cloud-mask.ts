// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralConvolution,
  GPUNeuralDepthwiseConvolution
} from '../../analysis-core/neural-kernels/index';
import {
  GPUTiledInference,
  planGPUTiledInference,
  type GPUTiledInferenceInputBand,
  type GPUTiledInferenceModelTile,
  type GPUTiledInferenceOutput,
  type GPUTiledInferenceProps
} from '../tiled-inference/index';
import {CLOUD_MASK_POSTPROCESS_WGSL, createCloudStepNode} from './cloud-mask-kernels';
import {
  CLOUD_MASK_CLASS_COUNT,
  CLOUD_MASK_ID,
  CLOUD_MASK_REDUCTION_WIDTH,
  MINIMUM_CLOUD_MASK_TILE_AXIS,
  CLOUD_MASK_WORD_BYTES,
  validateCloudMaskModel,
  validateCloudMaskTile,
  type RasterCloudMaskEncoder,
  type RasterCloudMaskModelVersion
} from './cloud-mask-parameters';
import {getCloudWeightLength, planCloudNetwork, type CloudNetwork} from './cloud-mask-plan';
import {getCloudMaskWeightLayout, type RasterCloudMaskWeightLayout} from './cloud-mask-weights';

type FloatView = GraphDataView<'float32'>;

const CLOUD_MASK_STATUS_FIELDS = [
  'tileCount',
  'batchCount',
  'budgetLimitedBatchCount',
  'approximation',
  'complete'
] as const;

export type GPURasterCloudMaskWeights = {
  encoder: RasterCloudMaskEncoder;
  /** Packed shards in planRasterCloudMaskWeights order, imported read-only into the command graph. */
  buffers: readonly FloatView[];
  maximumWeightBufferByteLength?: number;
};

export type GPURasterCloudMaskOutput = Pick<
  GPUTiledInferenceOutput,
  'weightSum' | 'validity' | 'status'
> & {
  /** Clear, thick cloud, thin cloud and cloud shadow as four float32 planes in that order. */
  probabilities: FloatView;
  /** Argmax class index. First class wins ties. Missing cells use 0xffffffff. */
  labels: GraphDataView<'uint32'>;
};

export type GPURasterCloudMaskProps = Pick<
  GPUTiledInferenceProps,
  | 'id'
  | 'grid'
  | 'tileWidth'
  | 'tileHeight'
  | 'halo'
  | 'outputBounds'
  | 'maximumTileBatchByteLength'
  | 'graphPartition'
> & {
  device: Device;
  input: readonly [
    red: GPUTiledInferenceInputBand,
    green: GPUTiledInferenceInputBand,
    nearInfrared: GPUTiledInferenceInputBand
  ];
  modelVersion: RasterCloudMaskModelVersion;
  /** One model, or both distinct encoders from this release for the official logit ensemble. */
  weights: readonly GPURasterCloudMaskWeights[];
  output: GPURasterCloudMaskOutput;
};

type WeightModel = {
  layers: RasterCloudMaskWeightLayout['layers'];
  buffers: readonly FloatView[];
};

/**
 * OmniCloudMask V2–V4 land/atmosphere segmentation on aligned red, green and near-infrared
 * imagery. Supply imagery at 10–50 m ground sample distance (5–50 m for V3–V4).
 * The source affine and row order are preserved. Each tile normalizes its bands independently,
 * predicts four logit planes, and contributes tapered logits to the window. The final
 * publication contains softmax probabilities and labels. During a partial publication, only the
 * running logit mosaic at cells with positive weightSum and the tiling status are defined.
 * The repository taper can change both probabilities and labels compared with the upstream
 * patch gradient, even with identical tile origins and logits. A failed convolution or
 * covariance overflow excludes that tile. Pixels without any valid tile prediction are missing.
 * A numeric raw nodata sentinel defaults to zero per band.
 *
 * Compile-time: device, grid, tiling/window/partition, byte budgets, version, encoder choices,
 * view shapes and optional ports, band metadata. Per-frame: contents of imported band,
 * calibration, validity and packed weight views. The caller owns all public views and buffers.
 */
export class GPURasterCloudMask implements GPUCommandNodeProducer {
  readonly id: string;
  readonly window: GPUTiledInference['window'];
  readonly graphPartitionCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly device: Device;
  private readonly tiled: GPUTiledInference;
  private readonly output: GPURasterCloudMaskOutput;
  private readonly weights: Readonly<Record<string, FloatView>>;
  private readonly finalPartition: boolean;

  constructor(inputProps: GPURasterCloudMaskProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'device',
      'grid',
      'tileWidth',
      'tileHeight',
      'halo',
      'outputBounds',
      'maximumTileBatchByteLength',
      'graphPartition',
      'input',
      'modelVersion',
      'weights',
      'output'
    ]);
    const id = props.id ?? CLOUD_MASK_ID;
    const {device, modelVersion} = props;
    const partition = props.graphPartition;
    validateRequirement(
      id,
      partition === undefined || (partition !== null && typeof partition === 'object'),
      'graphPartition must supply an index and a correction view'
    );
    const graphPartition =
      partition === undefined
        ? undefined
        : captureConstructionFields(partition, ['index', 'correction']);
    validateRequirement(id, device?.type === 'webgpu', 'device must be a WebGPU device');
    validateRequirement(
      id,
      modelVersion === 2 || modelVersion === 3 || modelVersion === 4,
      'modelVersion must be 2, 3 or 4'
    );
    validateRequirement(
      id,
      Array.isArray(props.input) && props.input.length === 3,
      'input must supply three packed bands in red, green and near-infrared order'
    );
    validateRequirement(
      id,
      Array.isArray(props.weights),
      'weights must supply one or two encoders'
    );
    validateCapacity(id, 'weights.length', props.weights.length, 1, 2);
    validateRequirement(
      id,
      Boolean(props.output),
      'output must supply probabilities, labels, validity, weightSum and status'
    );

    validateCloudMaskTile(id, props.tileWidth, props.tileHeight);
    const plan = planGPUTiledInference({
      id,
      grid: props.grid,
      tileWidth: props.tileWidth,
      tileHeight: props.tileHeight,
      halo: props.halo
    });
    validateRequirement(
      id,
      plan.tileWidth >= MINIMUM_CLOUD_MASK_TILE_AXIS &&
        plan.tileHeight >= MINIMUM_CLOUD_MASK_TILE_AXIS,
      `grid.width and grid.height must each supply at least ${MINIMUM_CLOUD_MASK_TILE_AXIS} pixels`
    );
    const input = Array.from(props.input, (band: GPUTiledInferenceInputBand, index) => {
      validateRequirement(id, Boolean(band), `input[${index}] must supply a float32 raster band`);
      const fields = captureConstructionFields(band, [
        'id',
        'format',
        'storage',
        'noDataValue',
        'scale',
        'offset',
        'validity',
        'calibration'
      ]);
      return {...fields, noDataValue: fields.noDataValue ?? 0};
    });
    const outputFields = captureConstructionFields(props.output, [
      'probabilities',
      'labels',
      'validity',
      'weightSum',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(outputFields.labels),
      'output.labels must supply a packed uint32 class view'
    );
    validateRequirement(
      id,
      Boolean(outputFields.probabilities),
      'output.probabilities must supply a packed float32 view'
    );
    validateRequirement(
      id,
      outputFields.status !== null && typeof outputFields.status === 'object',
      'output.status must supply five named uint32 scalars'
    );

    const modelInputs = Array.from(
      props.weights,
      (weightModel: GPURasterCloudMaskWeights, index) => {
        validateRequirement(
          id,
          Boolean(weightModel),
          `weights[${index}] must supply an encoder and buffers`
        );
        const fields = captureConstructionFields(weightModel, [
          'encoder',
          'buffers',
          'maximumWeightBufferByteLength'
        ]);
        validateCloudMaskModel(id, modelVersion, fields.encoder);
        validateRequirement(
          id,
          Array.isArray(fields.buffers),
          `weights[${index}].buffers must supply an array of packed float32 shards`
        );
        return {...fields, buffers: Array.from(fields.buffers) as FloatView[]};
      }
    );
    validateRequirement(
      id,
      new Set(modelInputs.map(model => model.encoder)).size === modelInputs.length,
      'weights must contain at most one model per encoder'
    );
    const weightViews: Record<string, FloatView> = {};
    const weightModels: WeightModel[] = modelInputs.map(
      ({encoder, buffers, maximumWeightBufferByteLength}, index) => {
        const layout = getCloudMaskWeightLayout(id, {
          encoder,
          modelVersion,
          maximumWeightBufferByteLength
        });
        validateViewLength(id, `weights[${index}].buffers`, buffers, layout.bufferLengths.length);
        for (const [bufferIndex, length] of layout.bufferLengths.entries()) {
          const name = `weights[${index}].buffers[${bufferIndex}]`;
          const view = buffers[bufferIndex];
          validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
          validateViewLength(id, name, view, length);
          validateRequirement(
            id,
            !view.buffer.transient && (view.buffer.usage & Buffer.STORAGE) !== 0,
            `${name} must be an imported buffer with STORAGE usage`
          );
          validateMaximumCount(
            id,
            `${name} buffer byteLength`,
            view.buffer.byteLength,
            device.limits.maxBufferSize
          );
          weightViews[name] = view;
        }
        return {layers: layout.layers, buffers};
      }
    );
    const {outputGrid} = plan.getWindow(props.outputBounds);
    validateSinglePackedView(
      outputFields.probabilities,
      ['float32'],
      `${id} output.probabilities`,
      id
    );
    validateViewLength(
      id,
      'output.probabilities',
      outputFields.probabilities,
      CLOUD_MASK_CLASS_COUNT * outputGrid.width * outputGrid.height
    );
    validateRequirement(
      id,
      (outputFields.probabilities.buffer.usage & Buffer.STORAGE) !== 0,
      'output.probabilities must include Buffer.STORAGE usage'
    );
    const output = {
      ...outputFields,
      status: captureWritableStatusFields(id, outputFields.status, CLOUD_MASK_STATUS_FIELDS)
    };
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.probabilities': output.probabilities,
        'output.labels': output.labels,
        'output.validity': output.validity,
        'output.weightSum': output.weightSum,
        'output.status.complete': output.status.complete,
        'output.status.approximation': output.status.approximation,
        'output.status.tileCount': output.status.tileCount,
        'output.status.batchCount': output.status.batchCount,
        'output.status.budgetLimitedBatchCount': output.status.budgetLimitedBatchCount,
        'graphPartition.correction': graphPartition?.correction
      },
      weightViews
    );
    const network = planCloudNetwork(
      plan.tileWidth,
      plan.tileHeight,
      modelInputs.map(({encoder}) => ({encoder, modelVersion}))
    );
    // The model uses a 64-lane fixed tree, and the tiler has five status buffer bindings.
    validateMaximumCount(
      id,
      'workgroup width',
      CLOUD_MASK_REDUCTION_WIDTH,
      device.limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(
      id,
      'workgroup invocation count',
      CLOUD_MASK_REDUCTION_WIDTH,
      device.limits.maxComputeInvocationsPerWorkgroup
    );
    validateMaximumCount(
      id,
      'reduction workgroup storage bytes',
      CLOUD_MASK_REDUCTION_WIDTH * 16,
      device.limits.maxComputeWorkgroupStorageSize
    );
    validateMaximumCount(
      id,
      'storage binding count',
      5,
      device.limits.maxStorageBuffersPerShaderStage
    );
    validateMaximumCount(id, 'bind group count', 1, device.limits.maxBindGroups);
    validateMaximumCount(id, 'bindings per bind group', 5, device.limits.maxBindingsPerBindGroup);
    const scratchByteLengths = [
      ...network.scratchLengths.map(length => length * CLOUD_MASK_WORD_BYTES),
      CLOUD_MASK_WORD_BYTES, // Shared neural convolution certificate.
      CLOUD_MASK_WORD_BYTES // Cumulative tile certificate, including covariance overflow.
    ];
    for (const [index, bytes] of scratchByteLengths.entries()) {
      const name = `tile scratch[${index}]`;
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        bytes,
        'reduce tileWidth or tileHeight'
      );
      validateMaximumCount(id, `${name} byteLength`, bytes, device.limits.maxBufferSize);
    }

    const tiled = new GPUTiledInference({
      grid: plan.grid,
      id,
      tileWidth: props.tileWidth,
      tileHeight: props.tileHeight,
      halo: props.halo,
      input,
      outputBounds: props.outputBounds,
      blend: 'linear',
      maximumTileBatchByteLength: props.maximumTileBatchByteLength,
      graphPartition,
      output: {
        values: output.probabilities,
        labels: output.labels,
        validity: output.validity,
        weightSum: output.weightSum,
        status: output.status
      },
      model: {
        predictionChannelCount: CLOUD_MASK_CLASS_COUNT,
        // Both encoders have tile-global dependencies. Zero guard retains the overlap for blending.
        receptiveFieldRadius: 0,
        approximateTiling: true,
        // Reserve two commands per tile in the planner for the public replay reset and softmax
        // even when a partition's upper bound nearly fills the command budget.
        maximumCommandNodeCount: network.commandNodeCount + 2,
        scratchByteLengths,
        addTileToGraph: (graph, tile) => {
          graph.add(createModelNodes(graph, tile, network, weightModels));
        }
      }
    });
    const finalPartition = (graphPartition?.index ?? 0) === tiled.graphPartitionCount - 1;
    validateRequirement(
      id,
      tiled.graphPartitionCount === 1 || graphPartition !== undefined,
      `graphPartition must supply a shared correction view for ${tiled.graphPartitionCount} command graphs`
    );
    const estimatedCommandNodeCount = tiled.estimatedCommandNodeCount;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);
    this.id = id;
    this.device = device;
    this.tiled = tiled;
    this.window = tiled.window;
    this.graphPartitionCount = tiled.graphPartitionCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.output = output;
    this.weights = weightViews;
    this.finalPartition = finalPartition;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, output} = this;
    validateRequirement(id, graph.device === this.device, 'graph.device must match device');
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.weights));
    validateGraphChunkBindingRanges(graph, id, this.weights);
    const tiled = this.tiled.getCommandNodes(graph);
    const reset = createFillNode(graph, {
      id: `${id}-reset-completion`,
      operation: 'GPURasterCloudMask',
      view: output.status.complete,
      type: 'u32',
      value: '0u'
    });
    for (const node of tiled) {
      if (!node.dependsOn?.length) node.dependsOn = [reset.id];
    }
    if (!this.finalPartition) return [reset, ...tiled];
    const checkpoint = tiled[tiled.length - 1];
    const {width, height} = this.window.outputGrid;
    const probabilities = createWGSLKernelNode(graph, {
      id: `${id}-publish-probabilities`,
      operation: 'GPURasterCloudMask',
      variant: 'softmax',
      invocationCount: width * height,
      bindings: [
        getWGSLKernelBinding('probabilities', output.probabilities, 'read_write'),
        getWGSLKernelBinding('validity', output.validity)
      ],
      body: CLOUD_MASK_POSTPROCESS_WGSL
    });
    // The tiler's checkpoint writes the public completion word. Keep the actual write
    // after the probabilities, including when execution stops at a command boundary.
    probabilities.dependsOn = checkpoint.dependsOn;
    checkpoint.dependsOn = [probabilities.id];
    return [reset, ...tiled.slice(0, -1), probabilities, checkpoint];
  }
}

function createModelNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  tile: GPUTiledInferenceModelTile,
  network: CloudNetwork,
  models: readonly WeightModel[]
): GPUCommandNode<Parameters>[] {
  const weightLayers = models.flatMap(({layers, buffers}) =>
    layers.map(layer => ({
      ...layer,
      view: buffers[layer.bufferIndex]
    }))
  );
  function weightView(weight: (typeof weightLayers)[number], offset: number, length: number) {
    return graph.createDataView(weight.view.buffer, {
      format: 'float32',
      length,
      byteOffset: weight.view.byteOffset + (weight.offset + offset) * CLOUD_MASK_WORD_BYTES
    });
  }

  const layerComplete = tile.scratch[tile.scratch.length - 2];
  const tileComplete = tile.scratch[tile.scratch.length - 1];
  const results: FloatView[] = [];
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${tile.id}-model-reset-completion`,
      operation: 'GPURasterCloudMask',
      view: tileComplete,
      type: 'u32',
      value: '1u'
    })
  ];
  let weightIndex = 0;
  for (const {kernel, inputs, output, weight} of network.steps) {
    const id = `${tile.id}-model-${output.index}`;
    const scratch = tile.scratch[network.scratchSlots[output.index]];
    const result =
      kernel.kind === 'prediction'
        ? tile.prediction
        : graph.createDataView(scratch.buffer, {
            format: 'float32',
            byteOffset: scratch.byteOffset,
            length: output.length
          });
    const sources = inputs.map(source => (source.index < 0 ? tile.input : results[source.index]));
    const layer = weight ? weightLayers[weightIndex++] : undefined;
    if (kernel.kind === 'convolution' && weight?.kind === 'convolution' && layer) {
      const [source] = inputs;
      const channels = output.channels;
      const weightLength = getCloudWeightLength(weight) - channels;
      const Convolution =
        kernel.groups === source.channels && kernel.groups === channels
          ? GPUNeuralDepthwiseConvolution
          : GPUNeuralConvolution;
      const parameters = {
        id,
        device: graph.device,
        shape: {
          batchSize: 1,
          inputHeight: source.height,
          inputWidth: source.width,
          inputChannels: source.channels,
          outputChannels: channels,
          kernelHeight: kernel.kernel,
          kernelWidth: kernel.kernel,
          paddingY: kernel.padding,
          paddingX: kernel.padding,
          strideY: kernel.stride,
          strideX: kernel.stride
        },
        groups: kernel.groups,
        input: sources[0],
        weights: {format: 'float32' as const, values: weightView(layer, 0, weightLength)},
        bias: weightView(layer, weightLength, channels),
        activation: kernel.activation,
        output: {values: result, status: {complete: layerComplete}}
      };
      nodes.push(...new Convolution(parameters).getCommandNodes(graph));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-collect-completion`,
          operation: 'GPURasterCloudMask',
          variant: 'collect-convolution-status',
          invocationCount: 1,
          bindings: [
            getWGSLKernelBinding('layerComplete', layerComplete),
            getWGSLKernelBinding('tileComplete', tileComplete, 'read_write')
          ],
          body: 'tileComplete[tileCompleteOffset] &= layerComplete[layerCompleteOffset];'
        })
      );
    } else {
      const statistics = kernel.kind === 'prediction' ? sources.pop() : undefined;
      nodes.push(
        createCloudStepNode(
          graph,
          id,
          {kernel, inputs: statistics ? inputs.slice(0, -1) : inputs, output, weight},
          sources,
          result,
          tile.validity,
          statistics,
          layer ? weightView(layer, 0, layer.length) : undefined,
          kernel.kind === 'prediction' || kernel.kind === 'covariance-softmax'
            ? tileComplete
            : undefined
        )
      );
    }
    results.push(result);
  }
  return nodes;
}
