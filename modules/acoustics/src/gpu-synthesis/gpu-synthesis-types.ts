// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {ExcitationEvent} from '../physical-synthesis/excitation';

/** Default frames per rendered block, matching a 512-frame producer block. */
export const SYNTHESIS_BLOCK_FRAMES = 512;

/** Default audio sample rate in hertz. */
export const SYNTHESIS_SAMPLE_RATE = 48000;

/** Float32 values per packed excitation record. See {@link EXCITATION_RECORD}. */
export const EXCITATION_RECORD_FLOATS = 8;

/**
 * Field offsets inside one packed excitation record. Every bank and its CPU twin read the same
 * record layout, so GPU and CPU rendering of one block see identical input.
 *
 * - ELEMENT: zero-based element index as a float. A negative value marks an unused record.
 * - FRAME_OFFSET: integer start frame relative to the block's first frame. Prescribed pulses
 *   that started in an earlier block carry a negative offset; dynamic contacts only start at
 *   offsets in [0, blockFrames).
 * - KIND: {@link EXCITATION_KIND_CODE} value.
 * - POSITION_X: normalized position 0..1 along a string or across a membrane, or the mesh vertex
 *   index of a modal element.
 * - POSITION_Y: normalized membrane position 0..1; zero elsewhere.
 * - AMPLITUDE: impact velocity in m/s for a dynamic (Hertz) contact, or peak force in N for a
 *   prescribed half-sine pulse.
 * - DURATION: prescribed pulse duration in seconds, or zero for a dynamic Hertz contact.
 * - WIDTH: normalized spatial half-width of a distributed string or membrane force; zero elsewhere.
 */
export const EXCITATION_RECORD = Object.freeze({
  ELEMENT: 0,
  FRAME_OFFSET: 1,
  KIND: 2,
  POSITION_X: 3,
  POSITION_Y: 4,
  AMPLITUDE: 5,
  DURATION: 6,
  WIDTH: 7
});

/** Numeric codes stored in {@link EXCITATION_RECORD}.KIND. Bow and breath stay on the CPU. */
export const EXCITATION_KIND_CODE = Object.freeze({
  strike: 0,
  pluck: 1,
  hammer: 2
});

/** An excitation addressed to one element of one bank, at an absolute engine frame. */
export interface ScheduledExcitation {
  /**
   * Absolute engine frame of onset. Frame counters may wrap as signed 32-bit integers, so
   * compare frames with `(later - earlier) | 0`.
   */
  frame: number;
  /** Zero-based element index within the target bank. */
  elementIndex: number;
  /** Physical excitation. Its `time` field is ignored once `frame` is set. */
  event: ExcitationEvent;
}

/**
 * CPU twin of a GPU synthesis bank: the same algorithm in float32-compatible arithmetic, reading
 * the same packed excitation records and producing the same element-major block output.
 */
export interface SynthesisBankTwin {
  /** Number of independently radiating elements. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Sample rate in hertz. */
  readonly sampleRate: number;
  /**
   * Advances one block. `excitations` holds packed records ({@link EXCITATION_RECORD_FLOATS}
   * floats each; unused records have a negative element). `output` has length
   * elementCount × blockFrames, element-major, in the bank's documented physical unit (pascals
   * at 1 m for radiating banks, newtons of bridge force for string banks), and is overwritten.
   */
  renderBlock(excitations: Float32Array, output: Float32Array): void;
  /** Returns every element to rest and clears contacts. */
  reset(): void;
}

/** A GPU synthesis bank: a command-node producer advancing one block per submission. */
export interface GPUSynthesisBank extends GPUCommandNodeProducer {
  /** Prefix for command nodes and scratch resources. */
  readonly id: string;
  /** Number of independently radiating elements. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Maximum packed excitation records read per block. */
  readonly excitationCapacity: number;
  /**
   * Element-major block output [element × blockFrames + frame] in the bank's documented unit:
   * pascals at 1 m for radiating banks, newtons of bridge force for string banks.
   */
  readonly output: GraphDataView<'float32'>;
}
