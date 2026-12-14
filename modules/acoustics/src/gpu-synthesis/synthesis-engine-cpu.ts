// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MembraneBankTwin} from './membrane-bank-cpu';
import {createMembraneBankParameters} from './membrane-bank-parameters';
import {ModalBankTwin} from './modal-bank-cpu';
import {StiffStringBankTwin} from './string-bank-cpu';
import {createStiffStringBankParameters} from './string-bank-parameters';
import {sumSynthesisChannels} from './synthesis-channel-map';
import {SynthesisEngineBase} from './synthesis-engine-base';
import type {
  SynthesisBlock,
  SynthesisEngineProps,
  SynthesisVisualState
} from './synthesis-engine-types';

/** Node- and Worker-safe synthesis using the banks' float32 CPU twins. */
export class CPUSynthesisEngine extends SynthesisEngineBase {
  /** Resolves immediately because the CPU backend has no pipelines to compile. */
  readonly ready: Promise<void> = Promise.resolve();
  private readonly modal?: ModalBankTwin;
  private readonly strings?: StiffStringBankTwin;
  private readonly membrane?: MembraneBankTwin;
  private readonly bridgeForces?: Float32Array;
  private readonly drivingForces?: Float32Array;
  private readonly outputViews: readonly {modal: Float32Array; membrane: Float32Array}[];
  private readonly emitterPressure?: Float32Array;
  private readonly modalLength: number;
  private readonly visualState: SynthesisVisualState<Float32Array>;

  /** Allocates scene state, scratch and a pool of dry pressure blocks. */
  constructor(props: SynthesisEngineProps) {
    super(props, 'cpu');
    this.pipelineCreateMs = 0;
    const {
      modals,
      modalOptions,
      stringOptions,
      membraneOptions,
      modalIds,
      stringIds,
      membraneIds,
      readback,
      channelRoutes
    } = this.configuration;
    const {blockFrames} = this;

    let modalStates: SynthesisVisualState<Float32Array>['modalStates'];
    let stringDisplacements: SynthesisVisualState<Float32Array>['stringDisplacements'];
    let membraneDisplacements: SynthesisVisualState<Float32Array>['membraneDisplacements'];
    let stringModels: ReturnType<typeof createStiffStringBankParameters>['models'] | undefined;
    if (modals.length) {
      this.modal = new ModalBankTwin(modals, modalOptions);
      modalStates = {buffer: this.modal.state, layout: this.modal.layout, elementIds: modalIds};
    }
    if (stringIds.length) {
      this.strings = new StiffStringBankTwin(stringOptions);
      const {elementCount, sampleRate, stateStride, hammerCapacityPerString, models} =
        createStiffStringBankParameters(stringOptions);
      stringModels = models;
      const layout = {elementCount, sampleRate, blockFrames, stateStride, hammerCapacityPerString};
      stringDisplacements = {buffer: this.strings.displacement, layout, elementIds: stringIds};
      this.bridgeForces = new Float32Array(stringIds.length * blockFrames);
      this.drivingForces = new Float32Array(modals.length * blockFrames);
    }
    if (membraneIds.length) {
      this.membrane = new MembraneBankTwin(membraneOptions);
      const {elementCount, sampleRate, gridSize, hasFrequencyDependentLoss} =
        createMembraneBankParameters(membraneOptions);
      const layout = {elementCount, sampleRate, blockFrames, gridSize, hasFrequencyDependentLoss};
      membraneDisplacements = {buffer: this.membrane.displacement, layout, elementIds: membraneIds};
    }
    this.visualState = {modalStates, stringDisplacements, membraneDisplacements};
    if (props.interactionTimeline)
      this.enableInteractionCapture(this.visualState, stringModels ?? []);

    if (channelRoutes)
      this.emitterPressure = new Float32Array(this.emitterIds.length * blockFrames);
    const scratch =
      this.emitterPressure ??
      (readback ? undefined : new Float32Array(this.emitterIds.length * blockFrames));
    this.modalLength = modals.length * blockFrames;
    this.outputViews = this.slots.map(({block}) => {
      const output = scratch ?? block.samples!;
      return {
        modal: output.subarray(0, this.modalLength),
        membrane: output.subarray(this.modalLength)
      };
    });
  }

  /** Resolves immediately without advancing the engine. */
  warmUp(): Promise<void> {
    return this.ready;
  }

  protected renderNextBlock(samples?: Float32Array): Promise<SynthesisBlock> {
    let index: number;
    try {
      index = this.acquireSlot();
    } catch (error) {
      return Promise.reject(error);
    }
    const ordered = Boolean(samples || this.interactionCapture) || this.pendingCount > 1;
    try {
      const started = performance.now();
      const {block} = this.slots[index];
      block.startFrame = this.scheduler.prepareBlock();
      const {records} = this.scheduler;
      const {channelRoutes} = this.configuration;
      const output =
        samples && !channelRoutes
          ? {
              modal: samples.subarray(0, this.modalLength),
              membrane: samples.subarray(this.modalLength)
            }
          : this.outputViews[index];
      if (this.strings && this.bridgeForces && this.drivingForces) {
        this.strings.renderBlock(
          records.string,
          this.bridgeForces,
          this.scheduler.hasReleasedPluckShapes ? this.scheduler.releasedPluckShapes : undefined
        );
        this.routeBridgeForces(this.bridgeForces, this.drivingForces);
      }
      this.modal?.renderBlock(records.modal, output.modal, this.drivingForces);
      this.membrane?.renderBlock(records.membrane, output.membrane);
      this.visualStateFrame = this.renderFrame;
      const channelOutput = samples ?? block.samples;
      if (channelRoutes && this.emitterPressure && channelOutput)
        sumSynthesisChannels(channelRoutes, this.blockFrames, this.emitterPressure, channelOutput);
      const capture = this.interactionCapture?.prepare(index, records);
      if (capture) {
        for (const {bank, sourceOffset, destinationOffset, length} of capture.regions) {
          const source = this.visualState[bank]!.buffer;
          for (let offset = 0; offset < length; offset++) {
            capture.state[destinationOffset + offset] = source[sourceOffset + offset];
          }
        }
      }
      const wallMilliseconds = performance.now() - started;
      this.firstBlockMs ??= wallMilliseconds;
      return ordered
        ? this.completeInOrder(index, Promise.resolve({wallMilliseconds}), samples)
        : Promise.resolve(this.completeSlot(index, wallMilliseconds));
    } catch (error) {
      if (ordered) return this.completeInOrder(index, Promise.reject(error));
      this.failSlot(index);
      return Promise.reject(error);
    }
  }

  /** @inheritDoc SynthesisEngineBase.getVisualStateBuffers */
  getVisualStateBuffers(): SynthesisVisualState<Float32Array> {
    this.requireOpen();
    return this.visualState;
  }

  /** Closes the engine to new work. Returned output leases can still be released. */
  destroy(): void {
    this.destroyed = true;
  }

  private routeBridgeForces(bridge: Float32Array, drive: Float32Array): void {
    const {bridgeRoutes, modalIds} = this.configuration;
    const {blockFrames} = this;
    drive.fill(0);
    for (let bodyIndex = 0; bodyIndex < modalIds.length; bodyIndex++) {
      const bodyOffset = bodyIndex * blockFrames;
      for (
        let routeIndex = bridgeRoutes[bodyIndex];
        routeIndex < bridgeRoutes[bodyIndex + 1];
        routeIndex++
      ) {
        const stringOffset = bridgeRoutes[routeIndex] * blockFrames;
        for (let frameIndex = 0; frameIndex < blockFrames; frameIndex++) {
          drive[bodyOffset + frameIndex] += bridge[stringOffset + frameIndex];
        }
      }
    }
  }
}
