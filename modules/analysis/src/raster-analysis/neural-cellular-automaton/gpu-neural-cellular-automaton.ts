// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {getGPUDenseNetworkLayout} from '../../analysis-core/dense-network/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {
  getNeuralCellularAutomatonLayers,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS,
  NEURAL_CELLULAR_AUTOMATON_ID,
  NEURAL_CELLULAR_AUTOMATON_PARAMETER_COUNT,
  validateNeuralCellularAutomatonNetworkShape
} from './neural-cellular-automaton-parameters';
import {
  getNeuralCellularAutomatonDispatchWordCount,
  getNeuralCellularAutomatonNodes,
  NEURAL_CELLULAR_AUTOMATON_PHASE_NODES,
  type NeuralCellularAutomatonNodeProps
} from './neural-cellular-automaton-nodes';

const STATUS_FIELDS = ['iterationCount', 'complete'] as const;

/** Keeps one submission within a bounded number of dense products and stencil taps. */
const MAXIMUM_NEURAL_CELLULAR_AUTOMATON_WORK = 5_000_000_000;
/** Bounds the sum of logical transients before graph lifetime reuse. */
const MAXIMUM_NEURAL_CELLULAR_AUTOMATON_SCRATCH_BYTES = 256 * 1024 * 1024;

export type GPUNeuralCellularAutomatonOutput = {
  /**
   * One uint32 row per field. iterationCount counts committed steps. complete is one when the
   * packed request was valid and every requested step committed. A valid zero-step run is complete.
   */
  status: Required<Pick<GPUIterationStatusPort, 'iterationCount'> & GPUCompletenessStatusPort>;
};

export type GPUNeuralCellularAutomatonProps = {
  id?: string;
  /** Simulation grid. The stencil operates in pixel coordinates. */
  grid: GPURasterMetadata;
  /** Persistent packed float32 state in [row, column, channel] order, updated in place. */
  state: GraphDataView<'float32'>;
  /** Persistent uint32 generation, initialized by the caller and incremented modulo 2^32. */
  generation: GraphDataView<'uint32'>;
  /** Number of scalars per cell, in [1, 32]. */
  channelCount: number;
  /** Width of the ReLU hidden layer, in [1, 256]. Defaults to 128. */
  hiddenWidth?: number;
  /** Graph step capacity in [1, 64]. Defaults to one. */
  maximumSteps?: number;
  /** Flat weights and biases in getGPUNeuralCellularAutomatonNetworkLayout order. */
  modelParameters: GraphDataView<'float32'>;
  /** Packed uint32 view from getGPUNeuralCellularAutomatonParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPUNeuralCellularAutomatonOutput;
};

/**
 * Runs Growing NCA inference with fixed zero-padded perception and a two-layer residual network.
 *
 * Compile-time props: id, grid dimensions, channelCount, hiddenWidth, maximumSteps,
 * and view layouts. Per-frame inputs: state, generation, modelParameters and parameters bytes.
 * Runtime requests outside the packed parameter bounds execute zero steps. A step with a nonfinite
 * dense result, invalid input to the dense network, or nonfinite residual sum is discarded.
 * Previously committed steps and the matching generation are preserved on failure.
 */
export class GPUNeuralCellularAutomaton implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;

  private readonly kernelProps: NeuralCellularAutomatonNodeProps;
  private readonly views: readonly GraphDataView[];

  constructor(props: GPUNeuralCellularAutomatonProps) {
    const {
      id = NEURAL_CELLULAR_AUTOMATON_ID,
      grid,
      state,
      generation,
      channelCount,
      hiddenWidth = 128,
      maximumSteps = 1,
      modelParameters,
      parameters,
      output
    } = captureConstructionFields(props, [
      'id',
      'grid',
      'state',
      'generation',
      'channelCount',
      'hiddenWidth',
      'maximumSteps',
      'modelParameters',
      'parameters',
      'output'
    ]);
    this.id = id;
    const capturedGrid = captureConstructionFields(grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const {width, height} = capturedGrid;
    const cellCount = validateRasterGrid(id, capturedGrid);
    validateNeuralCellularAutomatonNetworkShape(id, channelCount, hiddenWidth);
    validateCapacity(id, 'maximumSteps', maximumSteps, 1, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS);
    const stateLength = cellCount * channelCount;
    const stackedLength = width * (height + 1) * channelCount;
    // Two 3×3 convolutions on the stacked planes, then (3C × H) and (H × C) per cell.
    validateMaximumCount(
      id,
      'grid, channelCount, hiddenWidth and maximumSteps multiply-accumulate count',
      maximumSteps * (18 * stackedLength + 4 * stateLength * hiddenWidth),
      MAXIMUM_NEURAL_CELLULAR_AUTOMATON_WORK
    );
    // Persistent workspace: three stacked planes, perception, prediction, candidate and liveness.
    // Each dense invocation additionally declares two hidden buffers and one output-width product.
    const scratchWords =
      3 * stackedLength +
      5 * stateLength +
      cellCount +
      30 +
      maximumSteps * cellCount * (2 * hiddenWidth + channelCount) +
      2 * getNeuralCellularAutomatonDispatchWordCount(maximumSteps) +
      getNeuralCellularAutomatonDispatchWordCount(1);
    validateMaximumCount(
      id,
      'grid, channelCount, hiddenWidth and maximumSteps scratchByteLength',
      scratchWords * 4,
      MAXIMUM_NEURAL_CELLULAR_AUTOMATON_SCRATCH_BYTES
    );

    const outputStatus = output?.status;
    validateRequirement(
      id,
      outputStatus != null,
      'output.status must supply iterationCount and complete'
    );
    const status = captureWritableStatusFields(id, outputStatus, STATUS_FIELDS);
    const layers = getNeuralCellularAutomatonLayers(channelCount, hiddenWidth);
    const layout = getGPUDenseNetworkLayout(3 * channelCount, layers);
    const inputs = {parameters, modelParameters};
    const writable = {
      state,
      generation,
      'output.status.iterationCount': status.iterationCount,
      'output.status.complete': status.complete
    };
    const ports = {...inputs, ...writable};
    const identity = {id, contributor: 'GPUNeuralCellularAutomaton'};
    for (const [name, view] of Object.entries(ports)) {
      const format = name === 'state' || name === 'modelParameters' ? 'float32' : 'uint32';
      const length =
        name === 'state'
          ? stateLength
          : name === 'modelParameters'
            ? layout.parameterCount
            : name === 'parameters'
              ? NEURAL_CELLULAR_AUTOMATON_PARAMETER_COUNT
              : 1;
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    for (const [name, view] of Object.entries({state, generation})) {
      validateRequirement(
        id,
        !view.buffer.transient,
        `${name} must use imported persistent storage`
      );
    }
    validateDisjointWritableViews(id, writable, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, writable, inputs);

    this.views = Object.values(ports);
    this.kernelProps = {
      id,
      width,
      height,
      channelCount,
      maximumSteps,
      state,
      generation,
      modelParameters,
      parameters,
      output: {status},
      layers,
      layout
    };
    // Schedule reset, initialization and publication plus one advance and commit per step.
    this.estimatedCommandNodeCount = 3 + maximumSteps * (NEURAL_CELLULAR_AUTOMATON_PHASE_NODES + 2);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, width, height, channelCount, layers, maximumSteps} = this.kernelProps;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRasterStorageBindings(graph, id, this.views, {
      'stacked channel planes (each)': width * (height + 1) * channelCount * 4,
      perception: width * height * channelCount * 3 * 4,
      'dense hidden layer (each)': width * height * layers[0].width * 4,
      'step dispatch schedule (each)': getNeuralCellularAutomatonDispatchWordCount(maximumSteps) * 4
    });
    const {limits} = graph.device;
    validateRequirement(id, graph.device.type === 'webgpu', 'device must support WebGPU compute');
    validateCapacity(id, 'maxComputeWorkgroupSizeX', limits.maxComputeWorkgroupSizeX, 256);
    validateCapacity(id, 'maxComputeWorkgroupSizeY', limits.maxComputeWorkgroupSizeY, 16);
    validateCapacity(
      id,
      'maxComputeInvocationsPerWorkgroup',
      limits.maxComputeInvocationsPerWorkgroup,
      256
    );
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      limits.maxComputeWorkgroupStorageSize,
      2048
    );
    validateCapacity(
      id,
      'maxStorageBuffersPerShaderStage',
      limits.maxStorageBuffersPerShaderStage,
      8
    );
    return getNeuralCellularAutomatonNodes(graph, this.kernelProps);
  }
}
