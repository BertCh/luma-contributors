// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  validateGPUStorageBindingByteLength
} from '@luma-contributors/analysis/analysis-core';
import {Buffer, type CommandEncoder, type Device, type QuerySet} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createExcitationRecords} from './excitation-records';
import type {ExcitationBank} from './excitation-scheduler';
import {GPUMembraneBank} from './gpu-membrane-bank';
import {GPUModalBank} from './gpu-modal-bank';
import {GPUStiffStringBank} from './gpu-stiff-string-bank';
import {EXCITATION_RECORD_FLOATS} from './gpu-synthesis-types';
import {MappedReadbackRing} from './mapped-readback';
import {
  createMembraneBankParameters,
  getMembraneDisplacementLength
} from './membrane-bank-parameters';
import {packModalBankParameters} from './modal-bank-parameters';
import {
  createStiffStringBankParameters,
  getStiffStringDisplacementLength
} from './string-bank-parameters';
import {SynthesisEngineBase} from './synthesis-engine-base';
import type {
  SynthesisBlock,
  SynthesisEngineProps,
  SynthesisVisualState
} from './synthesis-engine-types';

const ID = 'GPUSynthesisEngine';
const BYTES_PER_FLOAT = Float32Array.BYTES_PER_ELEMENT;
const STORAGE = Buffer.STORAGE | Buffer.COPY_DST | Buffer.COPY_SRC;
const ENCODE_OPTIONS = {parameters: undefined};

type ReadbackSlot = {
  staging?: Buffer;
  readonly interactionStaging?: Buffer;
  querySet?: QuerySet;
};

type CompiledBlockGraph = ReturnType<GPUCommandGraph<undefined>['compile']>;
type WarmUpBinding = {buffer: Buffer; kind: 'scratch' | 'excitation'};

/**
 * Renders on a caller-owned WebGPU device from a Worker or page. One submission advances
 * strings, sums their bridge forces in declaration order, and renders modal and membrane pressure.
 * Audio readback maps a reusable staging buffer and copies directly into the leased array.
 * The mapped view and asynchronous API allocate small wrappers. luma allocates and resolves a
 * timestamp snapshot per profiled submission, independently of subsequent submissions.
 */
export class GPUSynthesisEngine extends SynthesisEngineBase {
  /** Resolves when the GPU block graph's pipelines have been created. */
  readonly ready: Promise<void>;
  private readonly device: Device;
  private readonly resources: (Buffer | QuerySet)[] = [];
  private readonly storageBuffers = new Map<string, Buffer>();
  private readonly warmUpBindings = new Map<string, WarmUpBinding>();
  private readonly excitationBuffers: Partial<Record<ExcitationBank, Buffer>> = {};
  private readonly uploadedCounts: Partial<Record<ExcitationBank, number>> = {};
  private releasedPluckShapesBuffer?: Buffer;
  private readonly output: Buffer;
  private uncompiledGraph?: GPUCommandGraph<undefined>;
  private compiled?: CompiledBlockGraph;
  private warmUpPromise?: Promise<void>;
  private warmingUp = false;
  private readonly readbackSlots: readonly ReadbackSlot[];
  private readonly pooledReadback?: MappedReadbackRing;
  private readonly visualState: SynthesisVisualState<Buffer>;

  /** Allocates the block graph's buffers and starts pipeline creation. */
  constructor(props: SynthesisEngineProps) {
    const {device} = props;
    if (device?.type !== 'webgpu')
      throw new Error(`${ID} device must be a caller-owned WebGPU device`);
    super(props, 'gpu');
    this.device = device;
    try {
      this.output = this.createStorage('pressure', this.channelCount * this.blockFrames);
      const {graph, visualState, stringModels} = this.createBlockGraph();
      this.visualState = visualState;
      if (props.interactionTimeline) this.enableInteractionCapture(visualState, stringModels);
      const interactionBytes = this.interactionCapture?.byteLength;
      this.readbackSlots = this.slots.map(() => ({
        interactionStaging: interactionBytes
          ? this.createReadbackBuffer('synthesis-interaction-readback', interactionBytes)
          : undefined
      }));
      if (this.configuration.readback && this.channelCount) {
        this.pooledReadback = new MappedReadbackRing(
          device,
          this.slots.map(({block}) => block.samples!),
          'synthesis-readback'
        );
      }
      this.uncompiledGraph = graph;
      this.ready = Promise.resolve().then(() => this.compileBlockGraphAsync());
      // Callers using only renderBlock observe errors through the synchronous compile path.
      void this.ready.catch(() => {});
    } catch (error) {
      this.destroyResources();
      throw error;
    }
  }

  /** Renders one silent block into scratch storage. Await this before issuing render calls. */
  warmUp(): Promise<void> {
    if (this.warmUpPromise) return this.warmUpPromise;
    if (this.pendingCount)
      return Promise.reject(new Error(`${ID} warmUp requires outstanding blocks to settle first`));
    this.warmingUp = true;
    this.warmUpPromise = this.runWarmUp().finally(() => {
      this.warmingUp = false;
    });
    return this.warmUpPromise;
  }

  protected renderNextBlock(samples?: Float32Array): Promise<SynthesisBlock> {
    try {
      this.requireOpen();
      if (this.warmingUp) throw new Error(`${ID} render requires warmUp to settle first`);
      // Preserve immediate submission for callers that queue another GPU graph after this call.
      const compiled = this.compiled ?? this.compileBlockGraphSynchronously();
      const index = this.acquireSlot();
      return this.completeInOrder(index, this.submitBlock(compiled, index, samples), samples);
    } catch (error) {
      return Promise.reject(error);
    }
  }

  /**
   * Returns channel-major pressure storage in Pa at 1 m. With readback disabled, import this
   * buffer as a packed float32 input view on the same device, with one convolver input per
   * channel and the same block size. After calling renderBlock(), submit the consumer graph
   * to the same queue before calling renderBlock() again. Each synthesis block overwrites it.
   */
  getOutputBuffer(): Buffer {
    this.requireOpen();
    return this.output;
  }

  /** @inheritDoc SynthesisEngineBase.getVisualStateBuffers */
  getVisualStateBuffers(): SynthesisVisualState<Buffer> {
    this.requireOpen();
    return this.visualState;
  }

  /** Stops admission and frees engine resources after outstanding work settles. */
  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    const dispose = () => {
      this.uncompiledGraph = undefined;
      this.compiled?.destroy();
      this.pooledReadback?.destroy();
      this.destroyResources();
    };
    if (this.pendingCount) void this.lastRender.then(dispose);
    else if (this.warmingUp) void this.warmUpPromise?.then(dispose, dispose);
    else dispose();
  }

  private createBlockGraph() {
    const graph = new GPUCommandGraph<undefined>(this.device);
    const {modalIds, stringIds, membraneIds, excitationCapacity, channelRoutes} =
      this.configuration;
    const modalLength = modalIds.length * this.blockFrames;
    const outputId = channelRoutes ? 'emitter-pressure' : 'pressure';
    const emitterOutput = channelRoutes
      ? this.createStorage(outputId, this.emitterIds.length * this.blockFrames)
      : this.output;
    const outputResource = this.importStorage(graph, outputId, emitterOutput, 'scratch');
    const modalOutput = modalIds.length
      ? graph.createDataView(outputResource, {format: 'float32', length: modalLength})
      : undefined;
    const drive = stringIds.length
      ? this.createStringBank(graph, excitationCapacity, modalLength)
      : undefined;
    const modalStates = modalOutput
      ? this.createModalBank(graph, modalOutput, drive?.forces)
      : undefined;
    const membraneDisplacements = membraneIds.length
      ? this.createMembraneBank(
          graph,
          graph.createDataView(outputResource, {
            format: 'float32',
            byteOffset: modalLength * BYTES_PER_FLOAT,
            length: membraneIds.length * this.blockFrames
          }),
          excitationCapacity
        )
      : undefined;
    if (channelRoutes && this.channelCount) {
      this.addChannelSum(
        graph,
        graph.createDataView(outputResource, {
          format: 'float32',
          length: emitterOutput.byteLength / BYTES_PER_FLOAT
        }),
        channelRoutes
      );
    }
    return {
      graph,
      visualState: {modalStates, stringDisplacements: drive?.visualState, membraneDisplacements},
      stringModels: drive?.models ?? []
    };
  }

  private async compileBlockGraphAsync(): Promise<void> {
    if (this.compiled) return;
    this.requireOpen();
    const graph = this.uncompiledGraph ?? this.createBlockGraph().graph;
    this.uncompiledGraph = undefined;
    const started = performance.now();
    const compiled = await graph.compileAsync().catch((error: unknown) => {
      if (!this.compiled) throw error;
      // An immediate render already compiled the same graph successfully.
      return undefined;
    });
    if (!compiled) return;
    if (this.destroyed || this.compiled) compiled.destroy();
    else this.installCompiledGraph(compiled, performance.now() - started);
  }

  private compileBlockGraphSynchronously(): CompiledBlockGraph {
    // If asynchronous compilation already started, build another definition on the live buffers.
    const graph = this.uncompiledGraph ?? this.createBlockGraph().graph;
    this.uncompiledGraph = undefined;
    const started = performance.now();
    const compiled = graph.compile();
    this.installCompiledGraph(compiled, performance.now() - started);
    return compiled;
  }

  private installCompiledGraph(compiled: CompiledBlockGraph, milliseconds: number): void {
    const queryCount = compiled.stats.nodeOrder.length * 2;
    const querySets: QuerySet[] = [];
    try {
      if (queryCount && this.device.features.has('timestamp-query')) {
        for (let index = 0; index < this.readbackSlots.length; index++) {
          querySets.push(this.device.createQuerySet({type: 'timestamp', count: queryCount}));
        }
      }
    } catch (error) {
      for (const querySet of querySets) querySet.destroy();
      compiled.destroy();
      throw error;
    }
    for (const [index, querySet] of querySets.entries()) {
      this.readbackSlots[index].querySet = querySet;
      this.resources.push(querySet);
    }
    this.compiled = compiled;
    this.pipelineCreateMs = milliseconds;
  }

  private async runWarmUp(): Promise<void> {
    this.requireOpen();
    await this.ready;
    this.requireOpen();
    const buffers: Record<string, Buffer> = {};
    let encoder: CommandEncoder | undefined;
    try {
      // Override every mutable imported binding. Static parameters are shared, and the
      // graph's private transient workspace is initialized by its kernels on each dispatch.
      let records: Float32Array | undefined;
      for (const [id, {buffer, kind}] of this.warmUpBindings) {
        if (kind === 'excitation') {
          records ??= createExcitationRecords(this.configuration.excitationCapacity);
        }
        buffers[id] = this.device.createBuffer({
          id: `${id}-warm-up`,
          byteLength: buffer.byteLength,
          usage: buffer.usage,
          data: kind === 'excitation' ? records : undefined
        });
      }
      // Encode directly so the live scheduler, output leases, interaction capture and budget
      // stay untouched.
      encoder = this.device.createCommandEncoder({id: `${ID}-warm-up`});
      this.compiled!.encode(encoder, {parameters: undefined, buffers});
      const command = encoder.finish();
      encoder = undefined;
      const submitted = performance.now();
      this.device.submit(command);
      this.firstBlockMs = await this.measureQueueCompletion(submitted);
    } finally {
      encoder?.destroy();
      for (const buffer of Object.values(buffers)) buffer.destroy();
    }
  }

  private uploadExcitations(bank: ExcitationBank): void {
    const buffer = this.excitationBuffers[bank];
    if (!buffer) return;
    const records = this.scheduler.records[bank];
    const count = this.scheduler.getRecordCount(bank);
    // A fresh buffer needs every unused element marked -1. On subsequent blocks
    // overwrite live records and clear any retired tail, including after reset/import.
    const previous = this.uploadedCounts[bank] ?? this.configuration.excitationCapacity;
    const length = Math.max(count, previous) * EXCITATION_RECORD_FLOATS;
    if (length) buffer.write(length === records.length ? records : records.subarray(0, length));
    this.uploadedCounts[bank] = count;
  }

  private async submitBlock(compiled: CompiledBlockGraph, index: number, samples?: Float32Array) {
    const started = performance.now();
    const slot = this.slots[index];
    const readbackSlot = this.readbackSlots[index];
    const {querySet, interactionStaging} = readbackSlot;
    if (samples?.length) {
      readbackSlot.staging ??= this.createReadbackBuffer(
        'synthesis-caller-readback',
        this.output.byteLength
      );
    }
    const staging = samples ? readbackSlot.staging : undefined;
    const pooledReadback = samples ? undefined : this.pooledReadback;
    slot.block.startFrame = this.scheduler.prepareBlock();
    const interaction = this.interactionCapture?.prepare(index, this.scheduler.records);
    this.uploadExcitations('modal');
    this.uploadExcitations('string');
    if (this.scheduler.hasReleasedPluckShapes)
      this.releasedPluckShapesBuffer?.write(
        this.scheduler.releasedPluckShapes!.subarray(0, this.scheduler.releasedPluckEnd)
      );
    this.uploadExcitations('membrane');

    let encoder: CommandEncoder | undefined = this.device.createCommandEncoder({
      id: ID,
      timeProfilingQuerySet: querySet
    });
    try {
      compiled.encode(encoder, ENCODE_OPTIONS);
      const timestampCount = encoder.getTimeProfilingSlotCount();
      const timestamps =
        querySet && timestampCount >= 2 ? encoder.captureTimestampQuerySet?.(querySet) : undefined;
      if (staging)
        encoder.copyBufferToBuffer({
          sourceBuffer: this.output,
          destinationBuffer: staging,
          size: this.output.byteLength
        });
      pooledReadback?.copyToStaging(encoder, this.output, index);
      if (interaction && interactionStaging) {
        for (const {bank, sourceOffset, destinationOffset, length} of interaction.regions) {
          encoder.copyBufferToBuffer({
            sourceBuffer: this.visualState[bank]!.buffer,
            sourceOffset: sourceOffset * BYTES_PER_FLOAT,
            destinationBuffer: interactionStaging,
            destinationOffset: destinationOffset * BYTES_PER_FLOAT,
            size: length * BYTES_PER_FLOAT
          });
        }
      }
      const command = encoder.finish();
      encoder = undefined;
      const submitted = performance.now();
      this.device.submit(command);
      this.visualStateFrame = this.renderFrame;
      const measureFirstBlock = this.firstBlockMs === undefined && this.pendingCount === 1;
      const queueTiming =
        measureFirstBlock || !timestamps ? this.measureQueueCompletion(submitted) : undefined;
      const firstBlockTiming = measureFirstBlock
        ? queueTiming!.then(
            milliseconds => {
              this.firstBlockMs = milliseconds;
            },
            () => {}
          )
        : undefined;
      const gpuTiming = timestamps
        ? timestamps
            .readResults({firstQuery: 0, queryCount: timestampCount})
            .then(values => Number(values[timestampCount - 1] - values[0]) / 1e6)
        : queueTiming!;
      const reads: [Promise<number>, Promise<void> | undefined, Promise<void>?] = [
        gpuTiming,
        staging && samples ? this.readInto(staging, samples) : pooledReadback?.read(index)
      ];
      if (interaction && interactionStaging)
        reads.push(interactionStaging.mapAndReadAsync(interaction.copyMapped));
      const [timing, readback, interactionReadback] = await Promise.allSettled(reads);
      const wallMilliseconds = performance.now() - started;
      if (firstBlockTiming) await firstBlockTiming;
      if (readback.status === 'rejected') throw readback.reason;
      if (interactionReadback?.status === 'rejected') throw interactionReadback.reason;
      if (timing.status === 'rejected') throw timing.reason;
      return {
        gpuMilliseconds: timing.value,
        wallMilliseconds
      };
    } finally {
      encoder?.destroy();
    }
  }

  private async readInto(staging: Buffer, samples: Float32Array): Promise<void> {
    let copyError: unknown;
    await staging.mapAndReadAsync(mapped => {
      try {
        samples.set(new Float32Array(mapped, 0, samples.length));
      } catch (error) {
        // Let luma unmap even if a caller resized or detached its target during the render.
        copyError = error;
      }
    });
    if (copyError !== undefined) throw copyError;
  }

  private createReadbackBuffer(id: string, byteLength: number): Buffer {
    const buffer = this.device.createBuffer({
      id,
      byteLength,
      usage: Buffer.MAP_READ | Buffer.COPY_DST
    });
    this.resources.push(buffer);
    return buffer;
  }

  private addChannelSum(
    graph: GPUCommandGraph<undefined>,
    emitterPressure: GraphDataView<'float32'>,
    channelRoutes: Uint32Array<ArrayBuffer>
  ): void {
    const {blockFrames} = this;
    const routeBuffer = this.createStorage('channel-routes', channelRoutes);
    const routeResource = graph.importBuffer(
      {id: 'channel-routes', byteLength: routeBuffer.byteLength, usage: routeBuffer.usage},
      routeBuffer
    );
    const outputResource = this.importStorage(graph, 'channel-pressure', this.output, 'scratch');
    const invocationCount = this.channelCount * blockFrames;
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'sum-synthesis-channels',
        operation: ID,
        invocationCount,
        bindings: [
          {
            name: 'routes',
            view: graph.createDataView(routeResource, {
              format: 'uint32',
              length: channelRoutes.length
            }),
            type: 'u32',
            access: 'read'
          },
          {name: 'emitters', view: emitterPressure, type: 'f32', access: 'read'},
          {
            name: 'pressure',
            view: graph.createDataView(outputResource, {
              format: 'float32',
              length: invocationCount
            }),
            type: 'f32',
            access: 'read_write'
          }
        ],
        body: /* wgsl */ `
let channel = index / ${blockFrames}u;
let frameIndex = index % ${blockFrames}u;
var sum = 0.0;
for (var routeIndex = routes[routesOffset + channel]; routeIndex < routes[routesOffset + channel + 1u]; routeIndex++) {
  let emitterIndex = routes[routesOffset + routeIndex];
  sum += emitters[emittersOffset + emitterIndex * ${blockFrames}u + frameIndex];
}
pressure[pressureOffset + index] = sum;
`
      })
    );
  }

  private async measureQueueCompletion(submitted: number): Promise<number> {
    const fence = this.device.createFence();
    try {
      await fence.signaled;
      return performance.now() - submitted;
    } finally {
      fence.destroy();
    }
  }

  private createModalBank(
    graph: GPUCommandGraph<undefined>,
    output: GraphDataView<'float32'>,
    drivingForces: GraphDataView<'float32'> | undefined
  ): NonNullable<SynthesisVisualState<Buffer>['modalStates']> {
    const {modals, modalIds, modalOptions} = this.configuration;
    const {layout, parameters, shapes} = packModalBankParameters(modals, modalOptions);
    const state = this.bindFloats(graph, 'modal-state', layout.stateLength);
    graph.add(
      new GPUModalBank({
        layout,
        state: state.view,
        output,
        drivingForces,
        parameters: this.bindFloats(graph, 'modal-parameters', parameters).view,
        shapes: this.bindFloats(graph, 'modal-shapes', shapes).view,
        excitations: this.bindExcitations(graph, 'modal')
      })
    );
    return {buffer: state.buffer, layout, elementIds: modalIds};
  }

  private createStringBank(
    graph: GPUCommandGraph<undefined>,
    excitationCapacity: number,
    modalLength: number
  ) {
    const {stringOptions, stringIds, bridgeRoutes} = this.configuration;
    const {
      values,
      models,
      elementCount,
      blockFrames,
      sampleRate,
      stateStride,
      hammerCapacityPerString
    } = createStiffStringBankParameters(stringOptions);
    const layout = {elementCount, blockFrames, sampleRate, stateStride, hammerCapacityPerString};
    const displacement = this.bindFloats(
      graph,
      'string-state',
      getStiffStringDisplacementLength(layout)
    );
    const output = this.bindFloats(graph, 'bridge-force', stringIds.length * blockFrames).view;
    const releasedPluckShapes = this.scheduler.releasedPluckShapes
      ? this.bindFloats(graph, 'released-pluck-shapes', this.scheduler.releasedPluckShapes.length)
      : undefined;
    this.releasedPluckShapesBuffer = releasedPluckShapes?.buffer;
    graph.add(
      new GPUStiffStringBank({
        layout,
        excitationCapacity,
        displacement: displacement.view,
        output,
        parameters: this.bindFloats(graph, 'string-parameters', values).view,
        excitations: this.bindExcitations(graph, 'string'),
        releasedPluckShapes: releasedPluckShapes?.view
      })
    );

    const routeBuffer = this.createStorage('bridge-routes', bridgeRoutes);
    const resource = graph.importBuffer(
      {id: 'bridge-routes', byteLength: routeBuffer.byteLength, usage: routeBuffer.usage},
      routeBuffer
    );
    const routes = graph.createDataView(resource, {format: 'uint32', length: bridgeRoutes.length});
    const forces = this.bindFloats(graph, 'body-drive', modalLength).view;
    graph.add(
      createWGSLKernelNode(graph, {
        id: 'route-bridge-forces',
        operation: ID,
        invocationCount: modalLength,
        bindings: [
          {name: 'routes', view: routes, type: 'u32', access: 'read'},
          {name: 'bridge', view: output, type: 'f32', access: 'read'},
          {name: 'drive', view: forces, type: 'f32', access: 'read_write'}
        ],
        body: /* wgsl */ `
let body = index / ${blockFrames}u;
let frameIndex = index % ${blockFrames}u;
var force = 0.0;
for (var routeIndex = routes[routesOffset + body]; routeIndex < routes[routesOffset + body + 1u]; routeIndex++) {
  let stringIndex = routes[routesOffset + routeIndex];
  force += bridge[bridgeOffset + stringIndex * ${blockFrames}u + frameIndex];
}
drive[driveOffset + index] = force;
`
      })
    );
    return {
      forces,
      models,
      visualState: {buffer: displacement.buffer, layout, elementIds: stringIds}
    };
  }

  private createMembraneBank(
    graph: GPUCommandGraph<undefined>,
    output: GraphDataView<'float32'>,
    excitationCapacity: number
  ): NonNullable<SynthesisVisualState<Buffer>['membraneDisplacements']> {
    const {membraneOptions, membraneIds} = this.configuration;
    const {values, elementCount, gridSize, sampleRate, blockFrames, hasFrequencyDependentLoss} =
      createMembraneBankParameters(membraneOptions);
    const layout = {elementCount, gridSize, sampleRate, blockFrames, hasFrequencyDependentLoss};
    const displacement = this.bindFloats(
      graph,
      'membrane-state',
      getMembraneDisplacementLength(layout)
    );
    graph.add(
      new GPUMembraneBank({
        layout,
        displacement: displacement.view,
        output,
        excitationCapacity,
        parameters: this.bindFloats(graph, 'membrane-parameters', values).view,
        excitations: this.bindExcitations(graph, 'membrane')
      })
    );
    return {buffer: displacement.buffer, layout, elementIds: membraneIds};
  }

  private bindExcitations(
    graph: GPUCommandGraph<undefined>,
    bank: ExcitationBank
  ): GraphDataView<'float32'> {
    const {view, buffer} = this.bindFloats(
      graph,
      `${bank}-excitation`,
      this.scheduler.records[bank].length,
      'excitation'
    );
    this.excitationBuffers[bank] = buffer;
    return view;
  }

  private bindFloats(
    graph: GPUCommandGraph<undefined>,
    id: string,
    contents: number | Float32Array<ArrayBuffer>,
    warmUpKind: WarmUpBinding['kind'] | undefined = typeof contents === 'number'
      ? 'scratch'
      : undefined
  ) {
    const buffer = this.createStorage(id, contents);
    const resource = this.importStorage(graph, id, buffer, warmUpKind);
    const view = graph.createDataView(resource, {
      format: 'float32',
      length: buffer.byteLength / BYTES_PER_FLOAT
    });
    return {buffer, view};
  }

  private importStorage(
    graph: GPUCommandGraph<undefined>,
    id: string,
    buffer: Buffer,
    kind?: WarmUpBinding['kind']
  ) {
    if (kind) this.warmUpBindings.set(id, {buffer, kind});
    return graph.importBuffer({id, byteLength: buffer.byteLength, usage: buffer.usage}, buffer);
  }

  private createStorage(
    id: string,
    contents: number | Float32Array<ArrayBuffer> | Uint32Array<ArrayBuffer>
  ): Buffer {
    const existing = this.storageBuffers.get(id);
    if (existing) return existing;
    const length = typeof contents === 'number' ? contents : contents.length;
    const byteLength = Math.max(1, length) * BYTES_PER_FLOAT;
    validateGPUStorageBindingByteLength(
      this.device,
      ID,
      id,
      byteLength,
      'reduce the scene or block size'
    );
    const data = typeof contents === 'number' || !contents.length ? undefined : contents;
    const buffer = this.device.createBuffer({id, byteLength, data, usage: STORAGE});
    this.resources.push(buffer);
    this.storageBuffers.set(id, buffer);
    return buffer;
  }

  private destroyResources(): void {
    for (const resource of this.resources) resource.destroy();
    this.resources.length = 0;
    this.storageBuffers.clear();
    this.warmUpBindings.clear();
  }
}
