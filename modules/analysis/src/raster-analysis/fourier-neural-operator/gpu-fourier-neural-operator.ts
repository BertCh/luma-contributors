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
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {selectNeuralGemmTile} from '../../analysis-core/neural-kernels/neural-gemm-wgsl';
import {NEURAL_WORKGROUP_SIZE} from '../../analysis-core/neural-kernels/neural-kernel';
import {validateRasterGrid} from '../raster-band-utils';
import {validateRasterRegistrationFFT} from '../remote-sensing/raster-binding-validation';
import {getFourierNeuralOperatorNodes} from './fourier-neural-operator-nodes';
import {
  FOURIER_NEURAL_OPERATOR_ID,
  planFourierNeuralOperator,
  type FourierNeuralOperatorAffineWeights,
  type FourierNeuralOperatorPlan,
  type FourierNeuralOperatorShape,
  type FourierNeuralOperatorWeights
} from './fourier-neural-operator-parameters';

type FloatView = GraphDataView<'float32'>;

export type GPUFourierNeuralOperatorOutput = {
  /** Packed [row, column, output channel] on the original grid. NaN on an incomplete submission. */
  values: FloatView;
  /** One uint32 per cell. The global transform makes completeness a whole-grid predicate. */
  validity: GraphDataView<'uint32'>;
  /** complete certifies the full finite inference. approximation marks a usable surrogate result. */
  status: Required<GPUCompletenessStatusPort & GPUApproximationStatusPort>;
};

export type GPUFourierNeuralOperatorProps = Omit<FourierNeuralOperatorShape, 'grid'> & {
  id?: string;
  grid: GPURasterMetadata;
  input: {
    /** Preprocessed float32 model tensor, packed [row, column, input channel]. */
    values: FloatView;
    /** Optional uint32 tensor with one validity flag per cell. Zero invalidates the whole input. */
    validity?: GraphDataView<'uint32'>;
  };
  weights: FourierNeuralOperatorWeights<FloatView>;
  output: GPUFourierNeuralOperatorOutput;
};

export type FourierNeuralOperatorBindings = Pick<
  GPUFourierNeuralOperatorProps,
  'input' | 'weights' | 'output'
>;

/**
 * A periodic, two-dimensional Fourier neural operator with caller-supplied weights.
 *
 * Compile-time: grid shape, channel counts, layer activations and mode counts, view layouts.
 * Per-frame: all input, validity and weight view contents.
 * The caller prepares the input tensor, including coordinate channels if required by its model.
 * Transforms use raster index space. The output follows the input affine and row order.
 * Complex intermediates must fit float32, including the imaginary products at DC and Nyquist.
 */
export class GPUFourierNeuralOperator implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: FourierNeuralOperatorPlan;
  private readonly bindings: FourierNeuralOperatorBindings;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(props: GPUFourierNeuralOperatorProps) {
    const shape = captureConstructionFields(props, [
      'id',
      'grid',
      'inputChannelCount',
      'hiddenChannelCount',
      'outputChannelCount',
      'layers'
    ]);
    const id = shape.id ?? FOURIER_NEURAL_OPERATOR_ID;
    this.id = id;
    validateRequirement(id, Boolean(shape.grid), 'grid must supply raster metadata');
    const grid = captureConstructionFields(shape.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    validateRequirement(
      id,
      Array.isArray(grid.affine),
      'grid.affine must contain six finite values'
    );
    const plan = planFourierNeuralOperator(id, {...shape, grid});
    validateRasterGrid(id, grid);
    this.plan = plan;

    const bindings = snapshotBindings(id, plan, props);
    const {input, weights, output} = bindings;
    const inputs: Record<string, GraphDataView> = {};
    const outputs: Record<string, GraphDataView> = {};
    inputs['input.values'] = checkView(
      id,
      'input.values',
      input.values,
      'float32',
      plan.inputLength
    );
    if (input.validity !== undefined) {
      inputs['input.validity'] = checkView(
        id,
        'input.validity',
        input.validity,
        'uint32',
        plan.cellCount
      );
    }
    const checkAffine = (
      name: string,
      affine: FourierNeuralOperatorAffineWeights<FloatView>,
      inputChannelCount: number,
      outputChannelCount: number
    ): void => {
      inputs[`${name}.weights`] = checkView(
        id,
        `${name}.weights`,
        affine.weights,
        'float32',
        inputChannelCount * outputChannelCount
      );
      inputs[`${name}.bias`] = checkView(
        id,
        `${name}.bias`,
        affine.bias,
        'float32',
        outputChannelCount
      );
    };
    const {hiddenChannelCount, inputChannelCount, outputChannelCount} = plan;
    checkAffine('weights.lifting', weights.lifting, inputChannelCount, hiddenChannelCount);
    for (const [layerIndex, layer] of weights.layers.entries()) {
      const name = `weights.layers[${layerIndex}]`;
      inputs[`${name}.spectralWeights`] = checkView(
        id,
        `${name}.spectralWeights`,
        layer.spectralWeights,
        'float32',
        plan.layers[layerIndex].spectralWeightCount
      );
      checkAffine(`${name}.skip`, layer.skip, hiddenChannelCount, hiddenChannelCount);
    }
    checkAffine('weights.projection', weights.projection, hiddenChannelCount, outputChannelCount);
    outputs['output.values'] = checkView(
      id,
      'output.values',
      output.values,
      'float32',
      plan.outputLength
    );
    outputs['output.validity'] = checkView(
      id,
      'output.validity',
      output.validity,
      'uint32',
      plan.cellCount
    );
    for (const field of ['complete', 'approximation'] as const) {
      const name = `output.status.${field}`;
      outputs[name] = checkView(id, name, output.status[field], 'uint32', 1);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    for (const [name, view] of Object.entries(outputs)) {
      const others = Object.fromEntries(Object.entries(outputs).filter(([port]) => port !== name));
      validateGraphOutputsDisjointFromInputs(id, {[name]: view}, others);
    }
    this.views = {...inputs, ...outputs};
    this.bindings = bindings;

    // Each affine emits its weight check and three shared neural nodes. Every FFT stays batched.
    this.estimatedCommandNodeCount =
      12 + plan.layers.length * (7 + 2 * plan.transformStatistics.dispatchCountPerEncode);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, plan, views} = this;
    const {device} = graph;
    const {limits} = device;
    validateGraphChunkBindingRanges(graph, id, views);
    validateRasterRegistrationFFT(graph, id, plan.width, plan.height, plan.hiddenChannelCount);
    for (const [name, view] of Object.entries(views)) {
      const bindingOffset =
        view.byteOffset - getViewElementOffset(view) * Uint32Array.BYTES_PER_ELEMENT;
      validateRequirement(
        id,
        bindingOffset % limits.minStorageBufferOffsetAlignment === 0,
        `${name} binding offset must be a multiple of ${limits.minStorageBufferOffsetAlignment}`
      );
      validateMaximumCount(
        id,
        `${name} buffer byteLength`,
        view.buffer.byteLength,
        limits.maxBufferSize
      );
    }
    for (const [name, byteLength] of [
      ['hidden tensor scratch', plan.hiddenLength * 4],
      ['projection scratch', plan.outputLength * 4],
      ['dense status scratch', 4]
    ] as const) {
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        byteLength,
        'reduce the grid or channel count'
      );
      validateMaximumCount(
        id,
        `${name} byteLength (maxBufferSize)`,
        byteLength,
        limits.maxBufferSize
      );
    }
    validateMaximumCount(
      id,
      'workgroupSize.x',
      NEURAL_WORKGROUP_SIZE,
      limits.maxComputeWorkgroupSizeX
    );
    validateMaximumCount(id, 'workgroupSize.z', 1, limits.maxComputeWorkgroupSizeZ);
    validateMaximumCount(id, 'storage buffer count', 5, limits.maxStorageBuffersPerShaderStage);
    validateMaximumCount(id, 'bind group count', 1, limits.maxBindGroups);
    validateMaximumCount(id, 'bindings per bind group', 5, limits.maxBindingsPerBindGroup);

    const maximumWorkgroupCount = limits.maxComputeWorkgroupsPerDimension ** 3;
    const invocationCount = Math.max(plan.inputLength, plan.hiddenLength, plan.outputLength);
    validateMaximumCount(
      id,
      'tensor dispatch workgroup count',
      Math.ceil(invocationCount / NEURAL_WORKGROUP_SIZE),
      maximumWorkgroupCount
    );
    for (const channelCount of [plan.hiddenChannelCount, plan.outputChannelCount]) {
      const tile = selectNeuralGemmTile(
        plan.cellCount,
        channelCount,
        limits.maxComputeWorkgroupStorageSize
      );
      validateMaximumCount(
        id,
        'affine workgroup storage bytes',
        tile.workgroupStorageBytes,
        limits.maxComputeWorkgroupStorageSize
      );
      validateMaximumCount(
        id,
        'affine dispatch workgroup count',
        Math.ceil(plan.cellCount / tile.tileRows) * Math.ceil(channelCount / tile.tileColumns),
        maximumWorkgroupCount
      );
    }
    // The weight check for affine products is a simple one-dimensional dispatch.
    const affineWeightCount = Math.max(
      plan.inputChannelCount * plan.hiddenChannelCount,
      plan.hiddenChannelCount ** 2,
      plan.hiddenChannelCount * plan.outputChannelCount
    );
    validateMaximumCount(
      id,
      'affine weight check workgroup count',
      Math.ceil(affineWeightCount / NEURAL_WORKGROUP_SIZE),
      maximumWorkgroupCount
    );
    return getFourierNeuralOperatorNodes(graph, id, plan, this.bindings);
  }
}

function snapshotBindings(
  id: string,
  plan: FourierNeuralOperatorPlan,
  props: GPUFourierNeuralOperatorProps
): FourierNeuralOperatorBindings {
  const {input, weights, output} = captureConstructionFields(props, ['input', 'weights', 'output']);
  validateRequirement(id, Boolean(input), 'input must supply values');
  validateRequirement(id, Boolean(weights), 'weights must supply lifting, layers and projection');
  validateRequirement(id, Boolean(output), 'output must supply values, validity and status');
  const inputFields = captureConstructionFields(input, ['values', 'validity']);
  const {lifting, layers, projection} = captureConstructionFields(weights, [
    'lifting',
    'layers',
    'projection'
  ]);
  const {values, validity, status} = captureConstructionFields(output, [
    'values',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    status !== null && typeof status === 'object',
    'output.status must supply complete and approximation'
  );
  const statusFields = captureWritableStatusFields(id, status, ['complete', 'approximation']);
  validateRequirement(
    id,
    Array.isArray(layers) && layers.length === plan.layers.length,
    `weights.layers must contain ${plan.layers.length} layers`
  );
  return {
    input: inputFields,
    weights: {
      lifting: snapshotAffine(id, 'weights.lifting', lifting),
      layers: Array.from(layers, (layer, layerIndex) => {
        const name = `weights.layers[${layerIndex}]`;
        validateRequirement(id, Boolean(layer), `${name} must supply spectralWeights and skip`);
        const {spectralWeights, skip} = captureConstructionFields(layer, [
          'spectralWeights',
          'skip'
        ]);
        return {spectralWeights, skip: snapshotAffine(id, `${name}.skip`, skip)};
      }),
      projection: snapshotAffine(id, 'weights.projection', projection)
    },
    output: {values, validity, status: statusFields}
  };
}

function snapshotAffine(
  id: string,
  name: string,
  affine: FourierNeuralOperatorAffineWeights<FloatView>
): FourierNeuralOperatorAffineWeights<FloatView> {
  validateRequirement(id, Boolean(affine), `${name} must supply weights and bias`);
  return captureConstructionFields(affine, ['weights', 'bias']);
}

function checkView<Format extends 'float32' | 'uint32'>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  return view;
}
