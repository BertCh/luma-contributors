// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCompletenessStatusPort} from '../contracts/status';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  GPU_FITTING_MAXIMUM_BINDING_BYTES,
  GPU_FITTING_MAXIMUM_ROW_COUNT,
  GPU_FITTING_MAXIMUM_WORK,
  validateFittingView
} from '../kernels/fitting-utils';
import {GPU_FITTING_GRADIENT_TILE_ROWS} from '../kernels/gpu-fitting-gradient-sums';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateStatusFields
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  DENSE_NETWORK_ID,
  DENSE_NETWORK_GRADIENT_PARTIAL_WORDS,
  DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS,
  DENSE_NETWORK_NORMALIZATION_WORDS,
  DENSE_NETWORK_SQUARED_LOSS_PARTIAL_WORDS,
  getDenseNetworkControlCount,
  planDenseNetworkLayout,
  type GPUDenseNetworkLayer,
  type GPUDenseNetworkLayout
} from './dense-network-parameters';
import {getDenseNetworkNodes} from './dense-network-nodes';

/** Bounds logical transient allocation even when retained forward activations overlap. */
const DENSE_NETWORK_MAXIMUM_SCRATCH_BYTES = 256 * 1024 * 1024;

type FloatView = GraphDataView<'float32'>;
type MutableGradientPorts = {
  /** Gradient of the scalar objective in the exact order of the model parameters. */
  parameterGradients: FloatView;
  /** Packed batch-row-major input gradient. */
  inputGradients: FloatView;
};

export type GPUDenseNetworkOutput = {
  /** Packed batch-row-major network output. */
  predictions: FloatView;
  /** One if the batch, model and requested results are finite and active controls are valid. */
  status: Required<GPUCompletenessStatusPort>;
};

type DenseNetworkBackward =
  | (MutableGradientPorts & {
      /** Caller supplies the gradient w.r.t. predictions; it is used without further scaling. */
      outputGradients: FloatView;
      targets?: never;
      loss?: never;
      meanLoss?: never;
    })
  | (MutableGradientPorts & {
      /** Targets are packed in prediction order. The loss is averaged over rows and channels. */
      targets: FloatView;
      loss: 'mse' | 'huber';
      /** Caller-owned scalar. On incomplete submissions, NaN also prevents GPUAdamStep updates. */
      meanLoss: FloatView;
      outputGradients?: never;
    });

export type GPUDenseNetworkProps = {
  id?: string;
  rowCount: number;
  inputWidth: number;
  layers: readonly GPUDenseNetworkLayer[];
  /** Packed batch-row-major inputs. */
  inputs: FloatView;
  /** Packed row-major weights, biases and optional normalization parameters; see layout helper. */
  parameters: FloatView;
  /** Packed by getGPUDenseNetworkControlValues. Can be replayed through GPUParameterBuffer. */
  controls: FloatView;
  output: GPUDenseNetworkOutput;
  /** Omit for a forward-only graph. Each mode carries its caller-owned gradient destinations. */
  backward?: DenseNetworkBackward;
};

export type DenseNetworkSnapshot = Readonly<
  Omit<GPUDenseNetworkProps, 'inputWidth' | 'layers' | 'backward' | 'output'> & {
    output: Readonly<{
      predictions: FloatView;
      status: Readonly<Required<GPUCompletenessStatusPort>>;
    }>;
    backward?: Readonly<DenseNetworkBackward>;
  }
>;

/**
 * Batched float32 dense evaluation with optional affine LayerNorm and manual backpropagation.
 * Compile-time: rowCount, inputWidth, layer widths/activations/LayerNorm, loss or external
 * adjoint mode, and view layouts. Per-frame: all view contents. Use the same flat model
 * and gradient views with GPUAdamStep. No fitting loop or CPU readback is performed here.
 *
 * Limits: 32 layers, 1024 channels per layer, 100,000 parameters, 5 billion
 * multiply-accumulates per evaluation, 256 MiB of total graph scratch, and 128 MiB per
 * binding or the lower device limit. The rounded float32 sine phase must be within [-128, 128]
 * radians. It is reduced before evaluating sine or cosine.
 * Fixed-order parameter reduction is repeatable for finite inputs on one device/compiler.
 */
export class GPUDenseNetwork implements GPUCommandNodeProducer {
  readonly id: string;
  readonly layout: GPUDenseNetworkLayout;
  readonly multiplyAccumulateCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: DenseNetworkSnapshot;
  private readonly scratchBindings: Readonly<Record<string, number>>;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUDenseNetworkProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'rowCount',
      'inputWidth',
      'layers',
      'inputs',
      'parameters',
      'controls',
      'output',
      'backward'
    ]);
    const id = fields.id ?? DENSE_NETWORK_ID;
    this.id = id;
    const {rowCount, inputs, parameters, controls} = fields;
    validateRequirement(id, Boolean(fields.output), 'output must supply predictions and status');
    const {predictions, status} = captureConstructionFields(fields.output, [
      'predictions',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(status) && typeof status === 'object',
      'output.status must supply a complete scalar'
    );
    validateStatusFields(
      id,
      status,
      ['complete'],
      key => `output.status supports only complete; ${String(key)} has no writer`
    );
    const output = Object.freeze({
      predictions,
      status: captureConstructionFields(status, ['complete'])
    });
    const backward = snapshotBackward(id, fields.backward);
    this.props = Object.freeze({id, rowCount, inputs, parameters, controls, output, backward});
    validateCapacity(id, 'rowCount', rowCount, 1, GPU_FITTING_MAXIMUM_ROW_COUNT);
    const layout = planDenseNetworkLayout(id, fields.inputWidth, fields.layers);
    this.layout = layout;

    // Count forward products, input adjoints, and weight gradients plus the scalar sums
    // in the activation, LayerNorm, and loss formulas. Built-in transcendental instruction
    // counts and hardware-level tiling/padding are device dependent.
    let multiplyAccumulatesPerRow = 0;
    for (const layer of layout.layers) {
      let perChannel = layer.inputWidth * (backward ? 3 : 1);
      if (layer.scaleOffset !== undefined) perChannel += backward ? 6 : 2;
      if (layer.activation === 'gelu') perChannel += backward ? 5 : 1;
      if (layer.activation === 'tanh' && backward) perChannel++;
      multiplyAccumulatesPerRow += layer.width * perChannel;
    }
    if (backward?.loss) {
      multiplyAccumulatesPerRow += layout.outputWidth * (backward.loss === 'huber' ? 3 : 1);
    }
    this.multiplyAccumulateCount = rowCount * multiplyAccumulatesPerRow;
    validateMaximumCount(
      id,
      'multiplyAccumulateCount',
      this.multiplyAccumulateCount,
      GPU_FITTING_MAXIMUM_WORK
    );

    const inputLength = rowCount * layout.inputWidth;
    const predictionLength = rowCount * layout.outputWidth;
    validateFittingView(id, 'inputs', inputs, 'float32', inputLength);
    validateFittingView(id, 'parameters', parameters, 'float32', layout.parameterCount);
    validateFittingView(
      id,
      'controls',
      controls,
      'float32',
      getDenseNetworkControlCount(layout.layers.length)
    );
    validateFittingView(id, 'output.predictions', predictions, 'float32', predictionLength);
    validateFittingView(id, 'output.status.complete', output.status.complete, 'uint32', 1);

    const inputViews: Record<string, FloatView> = {inputs, parameters, controls};
    const writableViews: Record<string, GraphDataView> = {
      'output.predictions': predictions,
      'output.status.complete': output.status.complete
    };
    if (backward) {
      const signal = backward.outputGradients ?? backward.targets;
      validateFittingView(
        id,
        backward.outputGradients ? 'backward.outputGradients' : 'backward.targets',
        signal,
        'float32',
        predictionLength
      );
      validateFittingView(
        id,
        'backward.parameterGradients',
        backward.parameterGradients,
        'float32',
        layout.parameterCount
      );
      validateFittingView(
        id,
        'backward.inputGradients',
        backward.inputGradients,
        'float32',
        inputLength
      );
      inputViews[backward.outputGradients ? 'backward.outputGradients' : 'backward.targets'] =
        signal;
      writableViews['backward.parameterGradients'] = backward.parameterGradients;
      writableViews['backward.inputGradients'] = backward.inputGradients;
      if (backward.meanLoss) {
        validateFittingView(id, 'backward.meanLoss', backward.meanLoss, 'float32', 1);
        writableViews['backward.meanLoss'] = backward.meanLoss;
      }
    }
    validateDisjointWritableViews(id, writableViews);
    validateGraphOutputsDisjointFromInputs(id, writableViews, inputViews);
    validateGraphOutputsDisjointFromInputs(
      id,
      [output.status.complete],
      Object.entries(writableViews)
        .filter(([name]) => name !== 'output.status.complete')
        .map(([, view]) => view)
    );
    this.views = {...inputViews, ...writableViews};

    const tileCount = Math.ceil(rowCount / GPU_FITTING_GRADIENT_TILE_ROWS);
    const treeDepth = Math.ceil(Math.log2(tileCount));
    const normalizedLayerCount = layout.layers.filter(
      layer => layer.scaleOffset !== undefined
    ).length;
    const scratchBindings: Record<string, number> = {
      'layer activations': rowCount * Math.max(...layout.layers.map(layer => layer.width))
    };
    if (normalizedLayerCount) {
      scratchBindings['LayerNorm row statistics'] = rowCount * DENSE_NETWORK_NORMALIZATION_WORDS;
    }
    if (backward) {
      scratchBindings['transposed weights'] = Math.max(
        ...layout.layers.map(layer => layer.inputWidth * layer.width)
      );
      scratchBindings['gradient partials'] =
        tileCount *
        DENSE_NETWORK_GRADIENT_PARTIAL_WORDS *
        Math.max(
          ...layout.layers.map(
            layer => (layer.shiftOffset ?? layer.biasOffset) + layer.width - layer.weightOffset
          )
        );
    }
    for (const [name, length] of Object.entries(scratchBindings)) {
      validateMaximumCount(id, `${name} byteLength`, length * 4, GPU_FITTING_MAXIMUM_BINDING_BYTES);
    }
    this.scratchBindings = scratchBindings;
    validateMaximumCount(
      id,
      'scratchByteLength',
      getDenseNetworkScratchWords(layout, rowCount, tileCount, Boolean(backward), backward?.loss) *
        4,
      DENSE_NETWORK_MAXIMUM_SCRATCH_BYTES
    );
    const nonlinearLayerCount = layout.layers.filter(
      layer => layer.activation !== 'identity'
    ).length;
    const projectionLayerCount = layout.layers.filter(
      layer => layer.scaleOffset !== undefined && layer.width !== 2
    ).length;
    // A nonempty packed matrix product or transpose contributes one published command node.
    this.estimatedCommandNodeCount =
      2 +
      layout.layers.length * 2 +
      3 * normalizedLayerCount +
      (backward
        ? layout.layers.length * (3 + treeDepth) +
          nonlinearLayerCount +
          normalizedLayerCount +
          projectionLayerCount
        : 0) +
      (backward?.meanLoss ? 3 + treeDepth : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, layout, props, scratchBindings, views} = this;
    validateGraphChunkBindingRanges(graph, id, views);
    for (const [name, view] of Object.entries(views)) {
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        graph.device.limits.maxBufferSize
      );
    }
    for (const [name, length] of Object.entries(scratchBindings)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        length * 4,
        'reduce rowCount or layer width'
      );
      validateMaximumCount(id, `${name} byteLength`, length * 4, graph.device.limits.maxBufferSize);
    }
    const {limits} = graph.device;
    validateCapacity(
      id,
      'maxComputeWorkgroupSizeX',
      limits.maxComputeWorkgroupSizeX,
      256,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupSizeY',
      limits.maxComputeWorkgroupSizeY,
      16,
      0xffffffff
    );
    validateCapacity(
      id,
      'maxComputeInvocationsPerWorkgroup',
      limits.maxComputeInvocationsPerWorkgroup,
      256,
      0xffffffff
    );
    // GPUMatMul places two 16 by 16 float32 tiles in workgroup memory.
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      2048,
      0xffffffff
    );
    // The largest binding group is the result certificate or the normalized sine activation.
    const normalizedSine = layout.layers.some(
      layer => layer.scaleOffset !== undefined && layer.activation === 'sine'
    );
    const sine = layout.layers.some(layer => layer.activation === 'sine');
    const requiredBindings = props.backward
      ? props.backward.meanLoss || normalizedSine
        ? 8
        : 7
      : normalizedSine
        ? 6
        : sine
          ? 5
          : 4;
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      requiredBindings,
      0xffffffff
    );
    return getDenseNetworkNodes(graph, id, props, layout);
  }
}

/** Sum logical scratch before lifetime reuse, including the loss and gradient reductions. */
function getDenseNetworkScratchWords(
  layout: GPUDenseNetworkLayout,
  rowCount: number,
  tileCount: number,
  backward: boolean,
  loss: 'mse' | 'huber' | undefined
): number {
  let total = 0;
  for (const [index, layer] of layout.layers.entries()) {
    const elements = rowCount * layer.width;
    const normalized = layer.scaleOffset !== undefined;
    const weights = layer.inputWidth * layer.width;
    total += elements; // Matrix product.
    if (index < layout.layers.length - 1) total += elements; // Intermediate predictions.
    if (normalized) total += elements + rowCount * DENSE_NETWORK_NORMALIZATION_WORDS;
    if (!backward) continue;
    if (layer.activation !== 'identity') total += 2 * elements; // Saved preactivation and adjoint.
    if (normalized) {
      // Centered values, affine adjoint and row adjoint statistics.
      total += 2 * elements;
      if (layer.width !== 2) total += rowCount * DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS;
    }
    total += weights; // Transpose.
    if (index > 0) total += rowCount * layer.inputWidth;
    total += getDenseNetworkTreeScratchWords(
      tileCount,
      (weights + (normalized ? 3 : 1) * layer.width) * DENSE_NETWORK_GRADIENT_PARTIAL_WORDS
    );
  }
  if (loss) {
    total += rowCount * layout.outputWidth + 1; // Loss adjoints and scalar mean.
    if (loss === 'huber') total += rowCount; // Row losses.
    total += getDenseNetworkTreeScratchWords(
      tileCount,
      loss === 'mse' ? DENSE_NETWORK_SQUARED_LOSS_PARTIAL_WORDS : 1
    );
  }
  return total;
}

function getDenseNetworkTreeScratchWords(tileCount: number, termCount: number): number {
  let words = 0;
  for (let tiles = tileCount; tiles > 1; tiles = Math.ceil(tiles / 2)) words += tiles * termCount;
  return words;
}

function snapshotBackward(
  id: string,
  backward: GPUDenseNetworkProps['backward']
): DenseNetworkSnapshot['backward'] {
  if (!backward) return undefined;
  const fields = captureConstructionFields(backward, [
    'outputGradients',
    'targets',
    'loss',
    'meanLoss',
    'parameterGradients',
    'inputGradients'
  ]);
  const {outputGradients, targets, loss, meanLoss, parameterGradients, inputGradients} = fields;
  if (outputGradients) {
    validateRequirement(
      id,
      targets === undefined && loss === undefined && meanLoss === undefined,
      'backward.outputGradients cannot be combined with targets, loss or meanLoss'
    );
    return Object.freeze({outputGradients, parameterGradients, inputGradients});
  }
  validateRequirement(
    id,
    Boolean(targets && meanLoss) && (loss === 'mse' || loss === 'huber'),
    'backward requires outputGradients or targets, meanLoss and a loss of mse or huber'
  );
  return Object.freeze({
    targets: targets!,
    loss: loss!,
    meanLoss: meanLoss!,
    parameterGradients,
    inputGradients
  });
}
