// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const MAXIMUM_AUDIO_TRANSFORM_LENGTH = 2048;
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
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {Buffer, type Device} from '@luma.gl/core';
import {
  createTransientView,
  getViewElementOffset,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT1D} from '@luma.gl/graph/gpu-primitives';
import {isPowerOfTwo} from '../signal-processing/fourier-transform';
import {SYNTHESIS_BLOCK_FRAMES} from './gpu-synthesis-types';
import {MappedReadbackRing} from './mapped-readback';
import {prepareMimoConvolver, validateMimoConvolverBlock} from './mimo-convolver-cpu';
import type {MimoConvolver, MimoConvolverLayout, MimoConvolverSpec} from './mimo-convolver-types';
import {getMimoConvolverShaders} from './mimo-convolver-wgsl';

const DEFAULT_ID = 'gpu-mimo-convolver';
const CLOCK_WORDS = 2;
const GATHER_STORAGE_BINDINGS = 4;
const MULTIPLY_STORAGE_BINDINGS = 5;

/**
 * Caller-owned packed views for a GPU convolver, typically built with prepareMimoConvolver.
 * Each writable view uses a dedicated buffer.
 */
export type GPUMimoConvolverProps = Omit<MimoConvolverLayout, 'blockFrames'> & {
  /** Unique prefix for graph commands and scratch. */
  id?: string;
  /** Frames per block, a power of two. Defaults to 512. */
  blockFrames?: number;
  /** Element-major samples [input][frame]. Can be the output view of a GPU synthesis bank. */
  inputs: GraphDataView<'float32'>;
  /** Channel-major samples [output][frame], overwritten every block. */
  outputs: GraphDataView<'float32'>;
  /** Packed sparse uint32 table from prepareMimoConvolver. */
  routing: GraphDataView<'uint32'>;
  /** Packed impulse-response spectra [response partition][bin], DC through Nyquist. */
  spectra: GraphDataView<'float32x2'>;
  /** Mutable previous input samples [input][frame]. */
  previousInput: GraphDataView<'float32'>;
  /** Mutable frequency-domain delay line [input][slot][bin], DC through Nyquist. */
  delayLine: GraphDataView<'float32x2'>;
  /** Mutable uint32 words [next slot, valid history in blocks]. Write two zeros initially and to reset. */
  clock: GraphDataView<'uint32'>;
};

/**
 * Advances one convolution block per graph encoding. Batched transforms run at twice the block
 * length, and the sparse multiply-accumulate produces one inverse transform per output channel.
 * Zeroing the clock logically discards all history. Previous input and delay storage are then
 * overwritten before use. Submit successive blocks in stream order on the same device.
 */
export class GPUMimoConvolver implements GPUCommandNodeProducer {
  /** Prefix for graph commands and scratch. */
  readonly id: string;
  /** Frames per channel processed by one encoding. */
  readonly blockFrames: number;
  /** Caller-owned output sample view. */
  readonly outputs: GraphDataView<'float32'>;
  /** Exact command count for one packed overlap-save block. */
  readonly estimatedCommandNodeCount: number;

  private readonly layout: MimoConvolverLayout;
  private readonly views: Pick<
    GPUMimoConvolverProps,
    'inputs' | 'outputs' | 'routing' | 'spectra' | 'previousInput' | 'delayLine' | 'clock'
  >;

  /** Captures the geometry and validates the caller's packed GPU views. */
  constructor(props: GPUMimoConvolverProps) {
    const {
      id = DEFAULT_ID,
      blockFrames = SYNTHESIS_BLOCK_FRAMES,
      inputCount,
      outputCount,
      partitionCount,
      spectrumPartitionCount,
      tileCount,
      inputs,
      outputs,
      routing,
      spectra,
      previousInput,
      delayLine,
      clock
    } = props;
    this.id = id;
    this.blockFrames = blockFrames;
    this.outputs = outputs;
    this.layout = {
      blockFrames,
      inputCount,
      outputCount,
      partitionCount,
      spectrumPartitionCount,
      tileCount
    };
    this.views = {inputs, outputs, routing, spectra, previousInput, delayLine, clock};

    validateCapacity(id, 'blockFrames', blockFrames, 1, MAXIMUM_AUDIO_TRANSFORM_LENGTH / 2);
    validateRequirement(id, isPowerOfTwo(blockFrames), 'blockFrames must be a power of two');
    const maximumChannelCount = Math.floor(0xffffffff / (4 * blockFrames));
    validateCapacity(id, 'inputCount', inputCount, 1, maximumChannelCount);
    validateCapacity(id, 'outputCount', outputCount, 1, maximumChannelCount);
    const transformPasses = 1 + Math.log2(2 * blockFrames);

    validateCapacity(id, 'partitionCount', partitionCount, 1, 0x7fffffff);
    validateCapacity(id, 'spectrumPartitionCount', spectrumPartitionCount, 0);
    validateCapacity(id, 'tileCount', tileCount, 0, spectrumPartitionCount);
    validateRequirement(
      id,
      (tileCount === 0) === (spectrumPartitionCount === 0),
      'tileCount must be positive when spectrumPartitionCount is positive'
    );
    const binCount = blockFrames + 1;
    for (const [name, view, format, length] of [
      ['inputs', inputs, 'float32', inputCount * blockFrames],
      ['outputs', outputs, 'float32', outputCount * blockFrames],
      ['routing', routing, 'uint32', outputCount + 1 + 4 * tileCount],
      ['spectra', spectra, 'float32x2', Math.max(1, spectrumPartitionCount * binCount)],
      ['previousInput', previousInput, 'float32', inputCount * blockFrames],
      ['delayLine', delayLine, 'float32x2', inputCount * partitionCount * binCount],
      ['clock', clock, 'uint32', CLOCK_WORDS]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
      validateMaximumCount(
        id,
        `${name} scalar components`,
        view.length * (view.rowByteLength / 4) + getViewElementOffset(view),
        0xffffffff
      );
    }
    const readOnly = {inputs, routing, spectra};
    const writable = {outputs, previousInput, delayLine, clock};
    validateGraphOutputsDisjointFromInputs(id, writable, readOnly);
    validateGraphOutputsDisjointFromInputs(id, {outputs}, {previousInput, delayLine, clock});
    validateGraphOutputsDisjointFromInputs(id, {previousInput}, {delayLine, clock});
    validateGraphOutputsDisjointFromInputs(id, {delayLine}, {clock});
    this.estimatedCommandNodeCount = 2 * transformPasses + (tileCount > 0 ? 5 : 4);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /** Declares the overlap gather, forward FFT, delay update, sparse sum, inverse FFT and output. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, layout, views} = this;
    const {blockFrames, inputCount, outputCount, tileCount} = layout;
    const {inputs, outputs, routing, spectra, previousInput, delayLine, clock} = views;
    const {device} = graph;
    const length = 2 * blockFrames;
    const binCount = blockFrames + 1;
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateMaximumCount(
      id,
      'required storage bindings',
      tileCount > 0 ? MULTIPLY_STORAGE_BINDINGS : GATHER_STORAGE_BINDINGS,
      device.limits.maxStorageBuffersPerShaderStage
    );
    validateMimoStorage(device, id, 'partial sums', tileCount * binCount * 8);
    for (const [name, view] of Object.entries(views)) {
      validateMimoStorage(
        device,
        id,
        name,
        view.length * view.rowByteLength + 4 * getViewElementOffset(view)
      );
    }
    for (const batchCount of [inputCount, outputCount]) {
      validateRequirement(
        id,
        device.limits.maxComputeWorkgroupSizeX >= 256 &&
          device.limits.maxComputeInvocationsPerWorkgroup >= 256 &&
          length * batchCount * 8 <= device.limits.maxStorageBufferBindingSize,
        'FFT dimensions must fit the device limits'
      );
    }
    const windowed = createTransientView(graph, `${id}-windowed`, 'float32x2', inputCount * length);
    const transformed = createTransientView(
      graph,
      `${id}-transformed`,
      'float32x2',
      inputCount * length
    );
    const summed = createTransientView(graph, `${id}-summed`, 'float32x2', outputCount * length);
    const timeDomain = createTransientView(
      graph,
      `${id}-time-domain`,
      'float32x2',
      outputCount * length
    );
    const shaders = getMimoConvolverShaders(layout);
    const node = (
      stage: keyof typeof shaders,
      invocationCount: number,
      bindings: WGSLKernelBinding[]
    ) =>
      createWGSLKernelNode(graph, {
        id: `${id}-${stage}`,
        operation: 'GPUMimoConvolver',
        invocationCount,
        bindings,
        body: shaders[stage]
      });
    const clockRead = getWGSLKernelBinding('clock', clock);
    const routingRead = getWGSLKernelBinding('routing', routing);
    const nodes = [
      node('gather', inputCount * blockFrames, [
        getWGSLKernelBinding('inputs', inputs),
        clockRead,
        getWGSLKernelBinding('previousInput', previousInput, 'read_write'),
        getWGSLKernelBinding('windowed', windowed, 'read_write')
      ]),
      ...new GPUFFT1D({
        id: `${id}-forward`,
        input: windowed,
        output: transformed,
        length,
        batchCount: inputCount
      }).getCommandNodes(graph),
      node('store', inputCount * binCount, [
        getWGSLKernelBinding('transformed', transformed),
        clockRead,
        getWGSLKernelBinding('delayLine', delayLine, 'read_write')
      ])
    ];
    const summedWrite = getWGSLKernelBinding('summed', summed, 'read_write');
    if (tileCount === 0) {
      nodes.push(node('sum', outputCount * length, [summedWrite]));
    } else {
      const partials = createTransientView(
        graph,
        `${id}-partials`,
        'float32x2',
        tileCount * binCount
      );
      nodes.push(
        node('multiply', tileCount * binCount, [
          clockRead,
          routingRead,
          getWGSLKernelBinding('spectra', spectra),
          getWGSLKernelBinding('delayLine', delayLine),
          getWGSLKernelBinding('partials', partials, 'read_write')
        ]),
        node('sum', outputCount * binCount, [
          routingRead,
          getWGSLKernelBinding('partials', partials),
          summedWrite
        ])
      );
    }
    nodes.push(
      ...new GPUFFT1D({
        id: `${id}-inverse`,
        input: summed,
        output: timeDomain,
        length,
        batchCount: outputCount,
        direction: 'inverse'
      }).getCommandNodes(graph),
      node('scatter', outputCount * blockFrames, [
        getWGSLKernelBinding('timeDomain', timeDomain),
        getWGSLKernelBinding('outputs', outputs, 'read_write'),
        getWGSLKernelBinding('clock', clock, 'read_write')
      ])
    );
    return nodes;
  }
}

function validateMimoStorage(device: Device, id: string, name: string, byteLength: number): void {
  validateGPUStorageBindingByteLength(
    device,
    id,
    name,
    byteLength,
    'reduce the channel count or response length'
  );
  validateMaximumCount(id, `${name} byteLength`, byteLength, device.limits.maxBufferSize);
}

/** Options for CPU-to-GPU streaming and readback. */
export interface GPUMimoConvolverOptions {
  /** Maximum outstanding blocks. Defaults to three. Calls at capacity reject without consuming a block. */
  maximumBlocksInFlight?: number;
}

/**
 * Creates a Worker-safe adapter for 512-frame blocks on a caller-owned WebGPU device. Inputs are
 * consumed during the call. Keep output arrays available until the returned promise resolves.
 * Accepted calls complete in submission order. Reset takes effect on the next submitted block,
 * and destroy releases resources after any accepted readbacks finish.
 */
export async function createGPUMimoConvolver(
  device: Device,
  spec: MimoConvolverSpec,
  {maximumBlocksInFlight = 3}: GPUMimoConvolverOptions = {}
): Promise<MimoConvolver> {
  validateCapacity(DEFAULT_ID, 'maximumBlocksInFlight', maximumBlocksInFlight);
  validateRequirement(DEFAULT_ID, device.type === 'webgpu', 'device must be WebGPU');
  const {layout, routing, spectra} = prepareMimoConvolver(spec);
  const {blockFrames, inputCount, outputCount, partitionCount} = layout;
  const graph = new GPUCommandGraph(device);
  const resources: Buffer[] = [];
  const inputLength = inputCount * blockFrames;
  const outputLength = outputCount * blockFrames;
  const outputBytes = outputLength * 4;
  const clockReset = new Uint32Array(CLOCK_WORDS);
  const uploaded = new Float32Array(inputLength);

  function createBuffer(
    id: string,
    byteLength: number,
    usage: number,
    data?: Float32Array | Uint32Array
  ) {
    validateMimoStorage(device, DEFAULT_ID, id, byteLength);
    const buffer = device.createBuffer({id, byteLength, usage, data});
    resources.push(buffer);
    return buffer;
  }

  function createView<Format extends 'float32' | 'float32x2' | 'uint32'>(
    buffer: Buffer,
    format: Format,
    length: number
  ) {
    const resource = graph.importBuffer(
      {id: buffer.id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(resource, {format, length});
  }

  let compiled: ReturnType<typeof graph.compile> | undefined;
  let readback: MappedReadbackRing | undefined;
  try {
    const inputBuffer = createBuffer(
      'mimo-inputs',
      inputLength * 4,
      Buffer.STORAGE | Buffer.COPY_DST
    );
    const outputBuffer = createBuffer(
      'mimo-outputs',
      outputBytes,
      Buffer.STORAGE | Buffer.COPY_SRC
    );
    const clockBuffer = createBuffer(
      'mimo-clock',
      clockReset.byteLength,
      Buffer.STORAGE | Buffer.COPY_DST,
      clockReset
    );
    const delayLength = inputCount * partitionCount * (blockFrames + 1);
    graph.add(
      new GPUMimoConvolver({
        ...layout,
        inputs: createView(inputBuffer, 'float32', inputLength),
        outputs: createView(outputBuffer, 'float32', outputLength),
        routing: createView(
          createBuffer('mimo-routing', routing.byteLength, Buffer.STORAGE, routing),
          'uint32',
          routing.length
        ),
        spectra: createView(
          createBuffer('mimo-spectra', spectra.byteLength, Buffer.STORAGE, spectra),
          'float32x2',
          spectra.length / 2
        ),
        previousInput: createView(
          createBuffer('mimo-previous', inputLength * 4, Buffer.STORAGE),
          'float32',
          inputLength
        ),
        delayLine: createView(
          createBuffer('mimo-delay', delayLength * 8, Buffer.STORAGE),
          'float32x2',
          delayLength
        ),
        clock: createView(clockBuffer, 'uint32', CLOCK_WORDS)
      })
    );
    const executable = graph.compile();
    compiled = executable;
    const finished = Promise.resolve();
    let tail = finished;
    let destroyed = false;
    const samples = Array.from(
      {length: maximumBlocksInFlight},
      () => new Float32Array(outputLength)
    );
    const readbackRing = new MappedReadbackRing(device, samples, 'mimo-readback');
    readback = readbackRing;
    const slots = samples.map(createSlot);

    function createSlot(samples: Float32Array, index: number) {
      const channels = Array.from({length: outputCount}, (_, channel) =>
        samples.subarray(channel * blockFrames, (channel + 1) * blockFrames)
      );
      const destinations = new Array<Float32Array | undefined>(outputCount).fill(undefined);
      const slot = {index, read, release};
      async function read(orderedAfter: Promise<void>, outputs: Float32Array[]): Promise<void> {
        for (let channel = 0; channel < outputCount; channel++) {
          destinations[channel] = outputs[channel];
        }
        try {
          try {
            await readbackRing.read(index);
          } finally {
            // Publish samples and settle even failed reads in submission order.
            await orderedAfter;
          }
          for (let channel = 0; channel < outputCount; channel++) {
            destinations[channel]!.set(channels[channel]);
          }
        } finally {
          release();
        }
      }
      function release() {
        destinations.fill(undefined);
        slots.push(slot);
      }
      return slot;
    }

    async function process(
      inputs: readonly Float32Array[],
      outputs: Float32Array[]
    ): Promise<void> {
      if (destroyed) throw new Error(`${DEFAULT_ID} has been destroyed`);
      validateMimoConvolverBlock(inputs, outputs, inputCount, outputCount, blockFrames);
      const slot = slots.pop();
      if (!slot) {
        throw new Error(
          `${DEFAULT_ID} maximumBlocksInFlight limit ${maximumBlocksInFlight} reached`
        );
      }
      try {
        for (let channel = 0; channel < inputCount; channel++) {
          uploaded.set(inputs[channel], channel * blockFrames);
        }
        inputBuffer.write(uploaded);
        const encoder = device.createCommandEncoder({id: DEFAULT_ID});
        executable.encode(encoder, {parameters: undefined});
        readbackRing.copyToStaging(encoder, outputBuffer, slot.index);
        device.submit(encoder.finish());
      } catch (error) {
        slot.release();
        throw error;
      }
      const result = slot.read(tail, outputs);
      tail = result.catch(ignoreReadbackError);
      return result;
    }

    function releaseResources() {
      executable.destroy();
      readbackRing.destroy();
      for (const resource of resources) resource.destroy();
    }

    return {
      spec,
      process,
      reset() {
        if (!destroyed) clockBuffer.write(clockReset);
      },
      destroy() {
        if (destroyed) return;
        destroyed = true;
        if (slots.length === maximumBlocksInFlight) releaseResources();
        else void tail.then(releaseResources);
      }
    };
  } catch (error) {
    compiled?.destroy();
    readback?.destroy();
    for (const resource of resources) resource.destroy();
    throw error;
  }
}

// Preserve completion ordering after a failed readback. The caller still receives its rejection.
function ignoreReadbackError(): void {}
