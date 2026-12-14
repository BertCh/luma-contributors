// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import type {ExcitationEvent} from '../physical-synthesis/excitation';
import type {
  InteractionExciterKind,
  InteractionStateStream
} from '../physical-synthesis/interaction-state';
import type {ExcitationScheduleState} from './excitation-scheduler';
import type {MembraneBankLayout, MembranePhysicalProperties} from './membrane-bank-parameters';
import type {ModalBankElement, ModalBankLayout} from './modal-bank-parameters';
import type {StiffStringBankLayout, StiffStringProperties} from './string-bank-parameters';

/** A dry pressure emitter backed by a modal model, with mallet properties in SI units. */
export type SynthesisModalElement = ModalBankElement & {
  /** Unique element identifier. */
  id: string;
  /** Selects the modal bank. */
  kind: 'modal';
  /** Simulate in the engine (default), or leave to the caller. */
  backend?: 'gpu' | 'external';
};

/** A dry membrane pressure emitter with physical properties in SI units. */
export type SynthesisMembraneElement = MembranePhysicalProperties & {
  /** Unique element identifier. */
  id: string;
  /** Selects the membrane bank. */
  kind: 'membrane';
  /** Simulate in the engine (default), or leave to the caller. */
  backend?: 'gpu' | 'external';
};

/**
 * A stiff string with a pinned bridge that drives one modal body's point-force input.
 * Harp clips from WaveguideString use two-way ModalBodyCoupling, so body motion changes
 * string pitch and decay. Exact clip parity requires two-way coupling (ACO-17) and matching
 * string and pluck models. Use `backend: 'external'` to retain the waveguide clip for A/B.
 */
export type SynthesisStringElement = StiffStringProperties & {
  /** Unique element identifier. */
  id: string;
  /** Selects the string bank. */
  kind: 'string';
  /** Simulate in the engine (default), or leave to the caller. */
  backend?: 'gpu' | 'external';
  /** ID of the modal body. Its drive vertex defaults to vertex zero for routed strings. */
  bodyId: string;
  /**
   * Event frame for a force ramp. Defaults to 'onset'. With 'release' the ramp ends just
   * before the event frame and shortens to fit the unsubmitted audio. If no lead remains,
   * the event frame carries one peak-force sample and the next frame releases.
   */
  pluckTiming?: 'onset' | 'release';
  /**
   * Defaults to 'ramp'. 'released' adds the pinned string's static point-force displacement
   * with zero added velocity at the event frame, irrespective of pluckTiming and duration.
   */
  pluckModel?: 'ramp' | 'released';
};

/** Instrument elements in the engine scene. Multiple strings may drive one modal body. */
export type SynthesisElement =
  | SynthesisModalElement
  | SynthesisMembraneElement
  | SynthesisStringElement;

/** How to handle an event frame earlier than the next unsubmitted engine frame. */
export type LateExcitationPolicy = 'play-at-next-block' | 'drop';

/** Shared GPU and CPU engine configuration. Construct the fallback with matching physical settings. */
export interface SynthesisEngineProps {
  /** Scene elements with unique IDs. For relative modal weights, outputGain must calibrate Pa at 1 m. */
  elements: readonly SynthesisElement[];
  /** Caller-owned WebGPU device, required by GPUSynthesisEngine. */
  device?: Device;
  /** Samples per second. Defaults to SYNTHESIS_SAMPLE_RATE. */
  sampleRate?: number;
  /** Frames per block. Defaults to SYNTHESIS_BLOCK_FRAMES. */
  blockFrames?: number;
  /** Initial absolute engine frame, default zero. */
  startFrame?: number;
  /** Number of interior samples on each axis of every membrane. Defaults to 64. */
  membraneGridSize?: number;
  /** Ambient air density in kg/m³ for membrane radiation. */
  airDensity?: number;
  /** Maximum simultaneous dynamic hammer contacts per string. */
  hammerCapacityPerString?: number;
  /** Maximum packed records across all three banks per block, including continuing pulses. */
  excitationCapacity?: number;
  /** Defaults to play-at-next-block. */
  lateExcitationPolicy?: LateExcitationPolicy;
  /** Number of output slots, including in-flight promises and returned blocks. Defaults to 3. */
  maximumBlocksInFlight?: number;
  /** Expose pooled CPU samples. Defaults to true. */
  readback?: boolean;
  /**
   * Zero-based channel per modal or membrane ID. Every simulated emitter needs an entry. Strings
   * are mapped through their bodies. External emitters may have an entry and contribute silence.
   * Contributors to a shared channel are added in emitterIds order.
   */
  outputChannels?: Readonly<Record<string, number>>;
  /** With a map, defaults to its highest channel plus one. Otherwise equals emitterIds.length. */
  channelCount?: number;
  /** Capture contact activity and block-end motion for the interaction timeline. Defaults to false. */
  interactionTimeline?: boolean;
  /** GPU budget in milliseconds per block. Defaults to half the block's audio duration. */
  gpuBudgetMilliseconds?: number;
  /** Consecutive samples needed to enter or leave the over-budget state. Defaults to 3. */
  budgetHysteresisBlocks?: number;
  /** Number of recent blocks retained for percentile calculation. */
  statsWindowBlocks?: number;
}

/** Absolute engine frame at a known audio-clock time in seconds. */
export interface SynthesisTimeAnchor {
  /** Absolute frame, interpreted as a wrapping int32. */
  frame: number;
  /** Audio-clock time in seconds. */
  seconds: number;
}

/** An absolute excitation addressed by ID. Its event.time is ignored. */
export interface SynthesisScheduledExcitation {
  /** Target element ID. */
  elementId: string;
  /** Absolute engine frame, interpreted as a wrapping int32. */
  frame: number;
  /** Physical inputs in SI units. A membrane tuple supplies normalized x and y in its first two entries. */
  event: ExcitationEvent;
}

/** Acceptance and any rescheduling or rejection of a single event. */
export type ScheduleResult =
  | {status: 'scheduled' | 'late'; frame: number}
  | {status: 'dropped'; reason: 'late'}
  | {
      status: 'rejected';
      reason:
        | 'unknown-element'
        | 'unsupported-kind'
        | 'invalid-frame'
        | 'invalid-event'
        | 'external-element';
    };

/** One rendered output block. Release it only if obtained through renderBlock. */
export interface SynthesisBlock {
  /** Absolute signed frame of the first sample. */
  readonly startFrame: number;
  /** Number of simulated emitters, in emitterIds order. */
  readonly emitterCount: number;
  /** Number of output channels. */
  readonly channelCount: number;
  /** Frames per channel. */
  readonly blockFrames: number;
  /** Dry pressure in Pa at 1 m, indexed by channel × blockFrames + frame. Pooled samples are valid until release. */
  readonly samples?: Float32Array;
  /** GPU execution time, or submit-to-completion time without timestamp queries, in milliseconds. */
  readonly gpuMilliseconds?: number;
}

/** An onset, force observation, active snapshot, or release in the interaction-state vocabulary. */
export interface SynthesisInteractionEvent {
  /** ID of the simulated element receiving the contact. */
  readonly elementId: string;
  /** Scheduled onset, prescribed-pulse sample, or observed block end, as a wrapping int32. */
  readonly frame: number;
  /** Point in the contact lifecycle represented by this observation. */
  readonly phase: 'start' | 'peak' | 'release' | 'snapshot';
  /** Exciter kind used by the physical-synthesis interaction stream. */
  readonly exciterKind: InteractionExciterKind;
  /** Mesh vertex for modal elements. Normalized position for strings or membrane x. */
  readonly contactPosition: number;
  /** Normalized membrane y, when available. */
  readonly contactPositionY?: number;
  /** Normal force magnitude in newtons. */
  readonly normalForce: number;
  /** Compression in metres, when available from the snapshot. */
  readonly penetration: number;
  /** Exciter velocity in m/s, positive away from the surface for mallets and hammers. */
  readonly exciterVelocity: number;
  /** Whether the event represents a contact rather than a release. */
  readonly active: boolean;
}

/** The contact observations and one block-end interaction frame for an element. */
export interface SynthesisElementInteraction {
  /** Simulated element ID. */
  readonly elementId: string;
  /** Contact observations ordered by wrapping engine frame. */
  readonly events: readonly SynthesisInteractionEvent[];
  /** One frame at the block end. The exciter fields represent the strongest active contact. */
  readonly state: Readonly<InteractionStateStream>;
}

/** A reusable view of the last completed block. Copy data that must outlive the next completion. */
export interface SynthesisInteractionTimeline {
  /** Absolute wrapping engine frames. Undefined before the first captured block or after a seek. */
  readonly startFrame: number | undefined;
  /** Exclusive end in wrapping engine frames. Undefined when the timeline is empty. */
  readonly endFrame: number | undefined;
  /** Captured elements, including frames with no contacts. */
  readonly elements: readonly SynthesisElementInteraction[];
}

/** Nearest-rank percentiles in milliseconds, or zero before the first measurement. */
export interface SynthesisPercentiles {
  readonly p50: number;
  readonly p95: number;
  readonly p99: number;
}

/** Cumulative render counts and a sliding timing window, in milliseconds. */
export interface SynthesisEngineStats {
  readonly backend: 'gpu' | 'cpu';
  readonly blocksRendered: number;
  readonly lateExcitations: number;
  readonly droppedExcitations: number;
  /** Counts each block in which an onset is deferred by capacity. */
  readonly deferredExcitations: number;
  /** Number of release-timed ramps shortened or reduced to a peak-force sample. */
  readonly compressedPluckCount: number;
  readonly gpuMilliseconds: SynthesisPercentiles;
  readonly wallMilliseconds: SynthesisPercentiles;
  readonly overBudgetBlocks: number;
  readonly budgetState: 'ok' | 'over';
  /** Wall time to create the GPU pipelines in milliseconds, or zero on CPU. */
  readonly pipelineCreateMs?: number;
  /** GPU warm-up or first real block submit-to-completion time, or CPU first render time, in milliseconds. */
  readonly firstBlockMs?: number;
}

/** Live backend storage and bank layouts. String and membrane displacement is in metres. */
export interface SynthesisVisualState<Storage = Buffer | Float32Array> {
  /**
   * Per layout.elements: modeCount interleaved (q, q̇) pairs at stateOffset, MODAL_CONTACT_SLOTS
   * mallets at contactOffset (MODAL_CONTACT_STATE fields), one silence-check phase at phaseOffset,
   * and optional tube state at tubeOffset (MODAL_TUBE_STATE fields). Two-way tubes store
   * scaled acoustic pressure and flow there. Multiply by tubePressureScale for mouth pressure.
   * Offsets count floats.
   */
  readonly modalStates?: {
    readonly buffer: Storage;
    readonly layout: ModalBankLayout;
    readonly elementIds: readonly string[];
  };
  /** Per string: current and previous displacement planes (stateStride floats each), then
   *  hammerCapacityPerString groups of STRING_HAMMER_STATE_FLOATS (point, displacement, velocity, force). */
  readonly stringDisplacements?: {
    readonly buffer: Storage;
    readonly layout: StiffStringBankLayout;
    readonly elementIds: readonly string[];
  };
  /** Per membrane: current then previous displacement, each a row-major gridSize × gridSize interior grid. */
  readonly membraneDisplacements?: {
    readonly buffer: Storage;
    readonly layout: MembraneBankLayout;
    readonly elementIds: readonly string[];
  };
}

/** A portable block-boundary snapshot for engines with matching physical and scheduling settings. */
export interface SynthesisEngineState {
  /** First absolute frame to render after import. */
  readonly renderFrame: number;
  /** Samples per second at export. */
  readonly sampleRate: number;
  /** Frames per block at export. */
  readonly blockFrames: number;
  /** Motion and persistent exciter state, copied into standalone CPU arrays. */
  readonly visualState: SynthesisVisualState<Float32Array>;
  /** Pending onsets, active pulses and scheduler counters. */
  readonly schedule: ExcitationScheduleState;
}

/** Renders source pressure at engine time for a caller-owned producer and transport. */
export interface SynthesisEngine {
  /** Modal IDs in input order, followed by membrane IDs in input order. Strings drive bodies. */
  readonly emitterIds: readonly string[];
  /** Number of pressure channels, including any silent channels in the output map. */
  readonly channelCount: number;
  /** IDs whose simulation belongs to the caller, in scene declaration order. */
  readonly externalElementIds: readonly string[];
  /** Absolute frame of the next block that has yet to be submitted. */
  readonly renderFrame: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Samples per second. */
  readonly sampleRate: number;
  /** Resolves when the backend is ready to render, including GPU pipeline creation. */
  readonly ready: Promise<void>;
  /**
   * Warms up once without advancing engine state. Await before GPU rendering.
   * A first call rejects while a GPU block is in flight.
   */
  warmUp(): Promise<void>;
  /**
   * Schedules an excitation at a wrapping absolute frame less than half an int32 cycle ahead.
   * At 48 kHz, match ElementStemRenderer clip timing with
   * `frame = (clipOriginFrame + Math.round(localTimeSeconds * 48000)) | 0`.
   * Modal strikes contribute pressure on their scheduled frame. A scalar position outside
   * [0, 1] uses the modal element's `excitationVertexIndex` (defaults to zero).
   * Bow and breath require the application's continuous-excitation voices.
   * Accepted contacts still follow the target bank's simultaneous contact policy.
   */
  schedule(elementId: string, frame: number, event: ExcitationEvent): ScheduleResult;
  /** Schedules a batch in input order, returning one result per event. */
  scheduleExcitations(events: readonly SynthesisScheduledExcitation[]): ScheduleResult[];
  /** Rounds the audio-clock offset from the anchor to the nearest frame. */
  getFrameForTime(seconds: number, anchor: SynthesisTimeAnchor): number;
  /** Reserves and renders the next block. Promises settle in order. Rejects if no slots are free. */
  renderBlock(): Promise<SynthesisBlock>;
  /**
   * Renders the next block into target, which must have room for channelCount × blockFrames floats.
   * Works with either readback setting. Keep target attached and reserved until the promise settles.
   * The returned samples are a caller-owned subarray and the block requires no release.
   * WebGPU unmap detaches only the mapped ArrayBuffer in the GPU worker's isolate. The target,
   * including a SharedArrayBuffer-backed target, is never detached by the engine.
   */
  renderBlockInto(target: Float32Array): Promise<SynthesisBlock>;
  /** Releases a block returned by this engine. The block and its samples may be reused immediately. */
  releaseBlock(block: SynthesisBlock): void;
  /** Clears all motion and queued excitations. Call after outstanding render promises settle. */
  resetTo(frame: number): void;
  /** Releases engine-owned resources. */
  destroy(): void;
  /**
   * Views the read-only live bank state in the layouts described by SynthesisVisualState.
   * The state is at the end of the most recently submitted block and can be up to
   * maximumBlocksInFlight blocks ahead of audio being heard. Compare getVisualStateFrame()
   * with the playback engine frame using int32 subtraction, then interpolate between saved
   * states or delay the visual update to match playback.
   */
  getVisualStateBuffers(): SynthesisVisualState;
  /** Absolute wrapping end frame of the last submitted block, or the current reset/import frame. */
  getVisualStateFrame(): number;
  /**
   * Reports the most recently resolved block when interactionTimeline is enabled.
   * Returns an empty timeline before the first captured block, after reset/import, or when disabled.
   * Onsets are the scheduler's actual frames after deferrals. Dynamic forces and releases are observed
   * at block boundaries. Modal peaks are the slot's retained maximum since onset, with block-end
   * kinematics. Hammer peaks are increases in the observed block-end force. Contacts that begin and
   * disappear between snapshots may leave only an onset or retained peak. Prescribed pulses use
   * the packed waveform for peak and release frames. Dynamic contact fraction is unavailable.
   */
  getInteractionTimeline(): SynthesisInteractionTimeline;
  /** Returns timing information and excitation counters. */
  getStats(): SynthesisEngineStats;
  /**
   * Captures state at the next unsubmitted frame. For GPU-to-CPU handoff, stop issuing blocks,
   * consume the in-flight blocks, then import this snapshot into a matching CPU engine and resume.
   */
  exportState(): Promise<SynthesisEngineState>;
  /** Restores a snapshot. Call after outstanding render promises settle. */
  importState(state: SynthesisEngineState): void;
}
