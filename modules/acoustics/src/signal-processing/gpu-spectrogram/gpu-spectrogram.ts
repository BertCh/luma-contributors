// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {
  createTransientView,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT1D} from '@luma.gl/graph/gpu-primitives';
import {
  DEFAULT_SPECTROGRAM_ID,
  GPU_SPECTROGRAM_PARAMETER_LENGTH,
  resolveSpectrogramShape,
  type SpectrogramShape
} from './spectrogram-parameters';
import {getSpectrogramGatherWGSL, getSpectrogramMagnitudeWGSL} from './spectrogram-wgsl';

// Gather and magnitude each bind two inputs and one output.
const REQUIRED_STORAGE_BINDINGS = 3;

/** Caller-owned, packed float32 spectrogram destination. */
export type GPUSpectrogramOutput = {
  /**
   * Exactly frameCount * (frameSize / 2 + 1) values in frame-major order, DC through Nyquist.
   * Bin k is k * sampleRate / frameSize Hz. Values are unnormalized linear magnitudes in the
   * input amplitude units, or amplitude decibels relative to unity.
   */
  magnitudes: GraphDataView<'float32'>;
};

/** Frame geometry and caller-owned packed views for a mono spectrogram. */
export type GPUSpectrogramProps = SpectrogramShape & {
  /** Unique graph contributor ID. Defaults to 'gpu-spectrogram'. */
  id?: string;
  /** One finite float32 PCM amplitude per sample. */
  signal: GraphDataView<'float32'>;
  /** Signal length in samples. Defaults to signal.length and must equal it when supplied. */
  signalLength?: number;
  /** Packed float32 settings from getGPUSpectrogramParameterValues, at least four words. */
  parameters: GraphDataView<'float32'>;
  /** Destination, in a buffer distinct from both inputs. */
  output: GPUSpectrogramOutput;
};

/**
 * Gathers zero-padded periodic-window frames, runs the forward batched complex GPUFFT1D and
 * publishes one-sided magnitudes. Frames begin at startSample + frameIndex * hopSize. The DC
 * and Nyquist bins are included, with the same unnormalized amplitude convention as other bins.
 *
 * Compile-time: ID, frameSize, hopSize, frameCount, signalLength, window and view layouts.
 * The window specializes the gather shader. Per-frame: signal contents, decibels, floorDecibels,
 * gain and startSample. Update the parameter buffer and submit the same compiled command graph.
 */
export class GPUSpectrogram implements GPUCommandNodeProducer {
  /** Prefix for command nodes and graph-owned scratch. */
  readonly id: string;
  /** Exact command count for the packed gather, FFT and magnitude passes. */
  readonly estimatedCommandNodeCount: number;

  private readonly shape: ReturnType<typeof resolveSpectrogramShape>;
  private readonly fftStats: {
    elementCount: number;
    passCount: number;
    complexBufferByteLength: number;
  };
  private readonly signal: GraphDataView<'float32'>;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly magnitudes: GraphDataView<'float32'>;

  /** Captures geometry in samples and validates the packed float32 views. */
  constructor(input: GPUSpectrogramProps) {
    const {id = DEFAULT_SPECTROGRAM_ID, signal, signalLength, parameters, output} = input;
    const magnitudes = output?.magnitudes;
    this.id = id;

    validateSinglePackedView(signal, ['float32'], `${id} signal`, id);
    const shape = resolveSpectrogramShape(id, input, signalLength ?? signal.length, 'gpu');
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateSinglePackedView(magnitudes, ['float32'], `${id} output.magnitudes`, id);
    validateViewLength(id, 'signal', signal, shape.signalLength);
    validateCapacity(id, 'parameters.length', parameters.length, GPU_SPECTROGRAM_PARAMETER_LENGTH);
    validateViewLength(id, 'output.magnitudes', magnitudes, shape.magnitudeCount);
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.magnitudes': magnitudes},
      {signal, parameters}
    );

    this.shape = shape;
    this.signal = signal;
    this.parameters = parameters;
    this.magnitudes = magnitudes;
    const elementCount = shape.frameSize * shape.frameCount;
    this.fftStats = {
      elementCount,
      passCount: 1 + Math.log2(shape.frameSize),
      complexBufferByteLength: 8 * elementCount
    };
    this.estimatedCommandNodeCount = 1 + this.fftStats.passCount + 1;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares one gather, the forward complex FFT passes, and one magnitude kernel. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, shape, fftStats, signal, parameters, magnitudes} = this;
    const {frameSize, hopSize, frameCount, binCount, magnitudeCount, signalLength, window} = shape;
    const views = {signal, parameters, 'output.magnitudes': magnitudes};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    const {device} = graph;
    const bindingHint =
      'reduce the signal length or frame batch to fit the device storage binding limit';
    for (const [name, view] of Object.entries(views)) {
      validateGPUStorageBindingByteLength(
        device,
        id,
        name,
        (Math.max(1, view.length) + getViewElementOffset(view)) * Float32Array.BYTES_PER_ELEMENT,
        bindingHint
      );
    }
    validateGPUStorageBindingByteLength(
      device,
      id,
      'frameCount * frameSize complex scratch',
      fftStats.complexBufferByteLength,
      bindingHint
    );
    validateMaximumCount(
      id,
      'required storage bindings',
      REQUIRED_STORAGE_BINDINGS,
      device.limits.maxStorageBuffersPerShaderStage
    );
    validateRequirement(
      id,
      device.limits.maxComputeWorkgroupSizeX >= 256 &&
        device.limits.maxComputeInvocationsPerWorkgroup >= 256 &&
        frameSize * frameCount * 8 <= device.limits.maxStorageBufferBindingSize,
      'frameSize and frameCount must fit the GPUFFT1D device limits'
    );

    const windowed = createSpectrogramScratch(
      graph,
      `${id}-internal-windowed`,
      fftStats.elementCount
    );
    const transformed = createSpectrogramScratch(
      graph,
      `${id}-internal-transformed`,
      fftStats.elementCount
    );
    const settings = getWGSLKernelBinding('settings', parameters);
    const gather = createWGSLKernelNode(graph, {
      id: `${id}-gather`,
      operation: 'GPUSpectrogram',
      variant: window,
      invocationCount: fftStats.elementCount,
      bindings: [
        getWGSLKernelBinding('signal', signal),
        settings,
        getWGSLKernelBinding('windowed', windowed, 'read_write')
      ],
      body: getSpectrogramGatherWGSL(window, frameSize, hopSize, signalLength)
    });
    const transform = new GPUFFT1D({
      id: `${id}-internal-fft`,
      input: windowed,
      output: transformed,
      length: frameSize,
      batchCount: frameCount,
      direction: 'forward'
    });
    const magnitude = createWGSLKernelNode(graph, {
      id: `${id}-magnitude`,
      operation: 'GPUSpectrogram',
      invocationCount: magnitudeCount,
      bindings: [
        getWGSLKernelBinding('transformed', transformed),
        settings,
        getWGSLKernelBinding('magnitudes', magnitudes, 'read_write')
      ],
      body: getSpectrogramMagnitudeWGSL(frameSize, binCount)
    });
    return [gather, ...transform.getCommandNodes(graph), magnitude];
  }
}

function createSpectrogramScratch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  baseId: string,
  length: number
): GraphDataView<'float32x2'> {
  for (let suffix = 0; ; suffix++) {
    const resourceId = suffix === 0 ? baseId : `${baseId}-${suffix}`;
    try {
      return createTransientView(graph, resourceId, 'float32x2', length);
    } catch (error) {
      if (
        !(
          error instanceof Error &&
          error.message === `GPUCommandGraph resource id "${resourceId}" is already in use`
        )
      ) {
        throw error;
      }
    }
  }
}
