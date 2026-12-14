// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ExcitationEvent} from '../physical-synthesis/excitation';
import {ExcitationScheduler, getFrameForTime} from './excitation-scheduler';
import {SynthesisBudget} from './synthesis-budget';
import {
  convertExcitation,
  prepareSynthesisEngine,
  supportsExcitation
} from './synthesis-engine-configuration';
import {SynthesisInteractionCapture} from './synthesis-interaction-timeline';
import type {
  ScheduleResult,
  SynthesisBlock,
  SynthesisEngine,
  SynthesisEngineProps,
  SynthesisEngineState,
  SynthesisEngineStats,
  SynthesisInteractionTimeline,
  SynthesisScheduledExcitation,
  SynthesisTimeAnchor,
  SynthesisVisualState
} from './synthesis-engine-types';

/** Keys of the three portable state buffers. @internal */
export const SYNTHESIS_STATE_KEYS = [
  'modalStates',
  'stringDisplacements',
  'membraneDisplacements'
] as const;

type BlockSlot = {
  status: 'free' | 'rendering' | 'ready';
  block: {
    startFrame: number;
    emitterCount: number;
    channelCount: number;
    blockFrames: number;
    samples?: Float32Array<ArrayBuffer>;
    gpuMilliseconds?: number;
  };
};

type BlockTiming = {wallMilliseconds: number; gpuMilliseconds?: number};

const EMPTY_TIMELINE: SynthesisInteractionTimeline = Object.freeze({
  startFrame: undefined,
  endFrame: undefined,
  elements: Object.freeze([])
});

/** Shared scheduling, block leases, and portable state for the two backends. @internal */
export abstract class SynthesisEngineBase implements SynthesisEngine {
  /** Modal IDs in input order, followed by membrane IDs in input order. */
  readonly emitterIds: readonly string[];
  /** Number of pressure channels. */
  readonly channelCount: number;
  /** IDs whose simulation belongs to the caller. */
  readonly externalElementIds: readonly string[];
  /** Frames per block. */
  readonly blockFrames: number;
  /** Samples per second. */
  readonly sampleRate: number;
  /** @inheritDoc SynthesisEngine.ready */
  abstract readonly ready: Promise<void>;
  protected readonly configuration: ReturnType<typeof prepareSynthesisEngine>;
  protected readonly scheduler: ExcitationScheduler;
  protected readonly slots: readonly BlockSlot[];
  protected pendingCount = 0;
  protected destroyed = false;
  protected faulted = false;
  protected visualStateFrame: number;
  protected lastRender = Promise.resolve();
  protected interactionCapture?: SynthesisInteractionCapture;
  protected pipelineCreateMs?: number;
  protected firstBlockMs?: number;
  private readonly budget: SynthesisBudget;

  protected constructor(
    props: SynthesisEngineProps,
    private readonly backend: 'gpu' | 'cpu'
  ) {
    const configuration = prepareSynthesisEngine(props);
    this.configuration = configuration;
    const {
      emitterIds,
      channelCount,
      externalElementIds,
      sampleRate,
      blockFrames,
      excitationCapacity,
      maximumBlocksInFlight,
      readback,
      gpuBudgetMilliseconds,
      budgetHysteresisBlocks,
      statsWindowBlocks
    } = configuration;
    this.emitterIds = emitterIds;
    this.channelCount = channelCount;
    this.externalElementIds = externalElementIds;
    this.sampleRate = sampleRate;
    this.blockFrames = blockFrames;
    this.scheduler = new ExcitationScheduler(
      blockFrames,
      sampleRate,
      excitationCapacity,
      props.lateExcitationPolicy ?? 'play-at-next-block',
      props.startFrame ?? 0,
      configuration.releasedPlucks
    );
    this.visualStateFrame = this.scheduler.renderFrame;
    this.budget = new SynthesisBudget(
      gpuBudgetMilliseconds,
      budgetHysteresisBlocks,
      statsWindowBlocks
    );
    this.slots = Array.from({length: maximumBlocksInFlight}, () => ({
      status: 'free',
      block: {
        startFrame: 0,
        emitterCount: emitterIds.length,
        channelCount,
        blockFrames,
        samples: readback ? new Float32Array(channelCount * blockFrames) : undefined,
        gpuMilliseconds: undefined
      }
    }));
  }

  /** Absolute frame of the next block that has yet to be submitted. */
  get renderFrame(): number {
    return this.scheduler.renderFrame;
  }

  /** Schedules one excitation at an absolute wrapping frame. */
  schedule(elementId: string, frame: number, event: ExcitationEvent): ScheduleResult {
    this.requireOpen();
    const target = this.configuration.targets.get(elementId);
    if (this.configuration.externalIds.has(elementId))
      return {status: 'rejected', reason: 'external-element'};
    if (!target) return {status: 'rejected', reason: 'unknown-element'};
    if (!supportsExcitation(target, event)) return {status: 'rejected', reason: 'unsupported-kind'};
    const excitation = convertExcitation(target, event);
    if (!excitation) return {status: 'rejected', reason: 'invalid-event'};
    return this.scheduler.schedule(frame, excitation);
  }

  /** Schedules a batch of absolute excitations in input order. */
  scheduleExcitations(events: readonly SynthesisScheduledExcitation[]): ScheduleResult[] {
    return events.map(({elementId, frame, event}) => this.schedule(elementId, frame, event));
  }

  /** Returns the frame nearest the requested audio-clock time in seconds. */
  getFrameForTime(seconds: number, anchor: SynthesisTimeAnchor): number {
    return getFrameForTime(seconds, anchor, this.sampleRate);
  }

  /** Releases the block slot and invalidates the returned view and metadata. */
  releaseBlock(block: SynthesisBlock): void {
    for (const slot of this.slots) {
      if (slot.block !== block) continue;
      if (slot.status !== 'ready') break;
      slot.status = 'free';
      return;
    }
    throw new Error(
      'SynthesisEngine releaseBlock requires a currently leased block from this engine'
    );
  }

  /** Resets motion and pending events. Issued blocks must have settled. */
  resetTo(frame: number): void {
    this.requireIdle();
    this.scheduler.resetTo(frame);
    const visualState = this.getVisualStateBuffers();
    for (const name of SYNTHESIS_STATE_KEYS) {
      const storage = visualState[name]?.buffer;
      if (storage instanceof Float32Array) storage.fill(0);
      else if (storage) storage.write(new Float32Array(storage.byteLength / 4));
    }
    this.visualStateFrame = this.renderFrame;
    this.interactionCapture?.reset();
    this.faulted = false;
    this.budget.resetSignal();
  }

  /** Returns cumulative counts and sliding-window timings in milliseconds. */
  getStats(): SynthesisEngineStats {
    return {
      backend: this.backend,
      blocksRendered: this.budget.blocksRendered,
      lateExcitations: this.scheduler.lateExcitations,
      droppedExcitations: this.scheduler.droppedExcitations,
      deferredExcitations: this.scheduler.deferredExcitations,
      compressedPluckCount: this.scheduler.compressedPluckCount,
      gpuMilliseconds: this.budget.getGPUPercentiles(),
      wallMilliseconds: this.budget.getWallPercentiles(),
      overBudgetBlocks: this.budget.overBudgetBlocks,
      budgetState: this.budget.budgetState,
      pipelineCreateMs: this.pipelineCreateMs,
      firstBlockMs: this.firstBlockMs
    };
  }

  /** Copies persistent motion and the score queue at the next unsubmitted frame. */
  async exportState(): Promise<SynthesisEngineState> {
    this.requireOpen();
    if (this.faulted)
      throw new Error('SynthesisEngine requires reset or import after a render failure');
    const {renderFrame, sampleRate, blockFrames} = this;
    const schedule = this.scheduler.exportState();
    const liveState = this.getVisualStateBuffers();
    const visualState = Object.fromEntries(
      await Promise.all(
        SYNTHESIS_STATE_KEYS.map(async name => {
          const entry = liveState[name];
          if (!entry) return [name, undefined];
          const storage = entry.buffer;
          let buffer: Float32Array;
          if (storage instanceof Float32Array) buffer = storage.slice();
          else {
            const bytes = await storage.readAsync();
            buffer = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
          }
          return [name, {...entry, buffer}];
        })
      )
    ) as SynthesisVisualState<Float32Array>;
    return {renderFrame, sampleRate, blockFrames, visualState, schedule};
  }

  /** Restores persistent motion and pending events at the snapshot's absolute frame. */
  importState(state: SynthesisEngineState): void {
    this.requireIdle();
    const liveState = this.getVisualStateBuffers();
    if (state.sampleRate !== this.sampleRate || state.blockFrames !== this.blockFrames) {
      throw new RangeError('SynthesisEngine state sampleRate and blockFrames must match');
    }
    for (const name of SYNTHESIS_STATE_KEYS) {
      const source = state.visualState[name];
      const target = liveState[name];
      if (
        source?.buffer.byteLength !== target?.buffer.byteLength ||
        source?.elementIds.length !== target?.elementIds.length ||
        source?.elementIds.some((id, index) => id !== target?.elementIds[index])
      ) {
        throw new RangeError(`SynthesisEngine state ${name} must match the configured bank layout`);
      }
    }
    this.scheduler.importState(state.renderFrame, state.schedule);
    for (const name of SYNTHESIS_STATE_KEYS) {
      const source = state.visualState[name];
      const target = liveState[name]?.buffer;
      if (!source || !target) continue;
      if (target instanceof Float32Array) target.set(source.buffer);
      else target.write(source.buffer);
    }
    this.visualStateFrame = this.renderFrame;
    this.interactionCapture?.reset(state.visualState);
    this.faulted = false;
    this.budget.resetSignal();
  }

  /** Advances and returns the next block in Pa at 1 m. */
  renderBlock(): Promise<SynthesisBlock> {
    return this.renderNextBlock();
  }

  /** @inheritDoc SynthesisEngine.renderBlockInto */
  renderBlockInto(target: Float32Array): Promise<SynthesisBlock> {
    const length = this.channelCount * this.blockFrames;
    try {
      if (target.length < length)
        throw new RangeError(
          `SynthesisEngine renderBlockInto target needs at least ${length} floats`
        );
      return this.renderNextBlock(target.subarray(0, length));
    } catch (error) {
      return Promise.reject(error);
    }
  }

  /** @inheritDoc SynthesisEngine.getVisualStateFrame */
  getVisualStateFrame(): number {
    return this.visualStateFrame;
  }

  /** @inheritDoc SynthesisEngine.getInteractionTimeline */
  getInteractionTimeline(): SynthesisInteractionTimeline {
    return this.interactionCapture?.completed ?? EMPTY_TIMELINE;
  }
  /** @inheritDoc SynthesisEngine.warmUp */
  abstract warmUp(): Promise<void>;
  /** Destroys engine-owned resources. */
  abstract destroy(): void;
  /** @inheritDoc SynthesisEngine.getVisualStateBuffers */
  abstract getVisualStateBuffers(): SynthesisVisualState;

  protected abstract renderNextBlock(samples?: Float32Array): Promise<SynthesisBlock>;

  protected enableInteractionCapture(
    visualState: SynthesisVisualState,
    stringModels: readonly {intervals: number}[]
  ): void {
    const {modals, stringOptions, membraneOptions, targets, excitationCapacity} =
      this.configuration;
    this.interactionCapture = new SynthesisInteractionCapture({
      visualState,
      modals: modals.map(({id}) => {
        const {positions, bounds, stiffness, hysteresis} = targets.get(id)!.modal!;
        const {center, axis, axisLength} = bounds;
        return {
          model: {...positions, modeShapes: positions.modeShapes.slice()},
          axis,
          axisMinimum: center[axis] - axisLength / 2,
          axisLength,
          stiffness,
          hysteresis
        };
      }),
      strings: stringOptions.strings.map(({length}, index) => {
        const id = visualState.stringDisplacements!.elementIds[index];
        const {element, hasHammer} = targets.get(id)!;
        return {
          intervals: stringModels[index].intervals,
          length,
          bodyId: element.kind === 'string' ? element.bodyId : '',
          hasHammer: Boolean(hasHammer)
        };
      }),
      membranes: membraneOptions.membranes,
      sampleRate: this.sampleRate,
      blockFrames: this.blockFrames,
      excitationCapacity,
      slotCount: this.slots.length
    });
  }

  protected acquireSlot(): number {
    this.requireOpen();
    if (this.faulted)
      throw new Error('SynthesisEngine requires reset or import after a render failure');
    for (let index = 0; index < this.slots.length; index++) {
      if (this.slots[index].status !== 'free') continue;
      this.slots[index].status = 'rendering';
      this.pendingCount++;
      return index;
    }
    throw new Error(
      'SynthesisEngine output slots are busy. Release consumed blocks before rendering more.'
    );
  }

  protected completeSlot(
    index: number,
    wallMilliseconds: number,
    gpuMilliseconds?: number,
    samples?: Float32Array
  ): SynthesisBlock {
    const slot = this.slots[index];
    this.interactionCapture?.publish(index, slot.block.startFrame, this.blockFrames);
    slot.block.gpuMilliseconds = gpuMilliseconds;
    slot.status = samples ? 'free' : 'ready';
    this.pendingCount--;
    this.budget.recordBlock(wallMilliseconds, gpuMilliseconds);
    return samples ? {...slot.block, samples} : slot.block;
  }

  protected completeInOrder(
    index: number,
    work: Promise<BlockTiming>,
    samples?: Float32Array
  ): Promise<SynthesisBlock> {
    const predecessor = this.lastRender;
    const completion = work.then(
      async ({wallMilliseconds, gpuMilliseconds}) => {
        await predecessor;
        try {
          return this.completeSlot(index, wallMilliseconds, gpuMilliseconds, samples);
        } catch (error) {
          this.failSlot(index);
          throw error;
        }
      },
      async (error: unknown) => {
        this.faulted = true;
        await predecessor;
        this.failSlot(index);
        throw error;
      }
    );
    this.lastRender = completion.then(
      () => {},
      () => {}
    );
    return completion;
  }

  protected failSlot(index: number): void {
    this.slots[index].status = 'free';
    this.pendingCount--;
    this.faulted = true;
  }

  protected requireOpen(): void {
    if (this.destroyed) throw new Error('SynthesisEngine has been destroyed');
  }

  private requireIdle(): void {
    this.requireOpen();
    if (this.pendingCount)
      throw new Error('SynthesisEngine requires outstanding blocks to settle first');
  }
}
