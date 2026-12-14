// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {InstrumentVoice} from './instrument-voice';

/** Physical exciter acting on an element. */
export type InteractionExciterKind =
  | 'none'
  | 'mallet'
  | 'hammer'
  | 'pluck'
  | 'bow'
  | 'reed'
  | 'jet';

/** Every exciter kind, in the order used by the numeric INTERACTION_FIELD.EXCITER_KIND code. */
export const INTERACTION_EXCITER_KINDS: readonly InteractionExciterKind[] = Object.freeze([
  'none',
  'mallet',
  'hammer',
  'pluck',
  'bow',
  'reed',
  'jet'
]);

/**
 * Meaning of the element section of a frame.
 * - `modal`: modal coordinates qᵢ in the model's normalization, then modal velocities q̇ᵢ.
 * - `string-profile`: transverse string displacement in metres at layout.profilePositions, then
 *   transverse velocity in m/s at the same points (sum of the travelling waves).
 * - `bore-pressure`: acoustic pressure in pascals at layout.profilePositions along the bore, then
 *   acoustic volume velocity in m³/s at the same points.
 * - `none`: no element section.
 */
export type InteractionDisplacementKind = 'modal' | 'string-profile' | 'bore-pressure' | 'none';

/**
 * Offsets of the fixed exciter record that starts every frame. Every quantity is in the
 * element's local frame, independent of world placement. Fields that do not apply to an
 * exciter are written as zero. Lengths in metres, velocities in m/s, forces in newtons,
 * pressures in pascals.
 */
export const INTERACTION_FIELD = Object.freeze({
  /** Index into INTERACTION_EXCITER_KINDS. */
  EXCITER_KIND: 0,
  /** 1 while the exciter touches the element at the frame instant (mallet, hammer, bow, finger, closed reed), else 0. */
  CONTACT: 1,
  /** Fraction 0..1 of the frame period's samples during which the exciter was in contact. */
  CONTACT_FRACTION: 2,
  /** Contact location as a fraction 0..1 along the element (string from bridge, bore from mouthpiece, bar along its longest axis). */
  CONTACT_POSITION: 3,
  /** Contact point x in element-local metres (model vertex coordinates; strings and bores: distance along the axis). */
  CONTACT_POINT_X: 4,
  /** Contact point y in element-local metres. */
  CONTACT_POINT_Y: 5,
  /** Contact point z in element-local metres. */
  CONTACT_POINT_Z: 6,
  /**
   * Exciter position along its drive axis in metres. Mallet and hammer: height of the exciter's
   * undeformed contact surface above the element's rest surface along the contact normal
   * (negative while compressing). Pluck: transverse finger displacement. Bow: bow travel along
   * the hair since the stroke began. Reed: reed tip opening. Jet: transverse jet deflection.
   */
  EXCITER_POSITION: 7,
  /** Exciter velocity along the same axis in m/s (mallet and hammer: positive away from the element). */
  EXCITER_VELOCITY: 8,
  /** Felt or tip compression in metres, at least zero. */
  COMPRESSION: 9,
  /** Normal contact force in newtons: Hertz force for mallet and hammer, bow normal force, finger force before release. */
  NORMAL_FORCE: 10,
  /** Largest NORMAL_FORCE in newtons during the frame period, so sub-frame impacts remain visible. */
  PEAK_NORMAL_FORCE: 11,
  /** Tangential force in newtons: bow friction force on the string. */
  TANGENTIAL_FORCE: 12,
  /** Exciter minus element velocity at the contact in m/s: bow slip velocity, mallet compression rate. */
  RELATIVE_VELOCITY: 13,
  /** Bow state: 1 sticking, 0 slipping. */
  STICKING: 14,
  /** Element displacement at the contact point in metres along the contact normal or transverse direction. */
  ELEMENT_DISPLACEMENT: 15,
  /** Element velocity at the contact point in m/s. */
  ELEMENT_VELOCITY: 16,
  /** Blowing (mouth) pressure in pascals for reed and jet. */
  MOUTH_PRESSURE: 17,
  /** Volume flow in m³/s through the reed channel or into the bore from the jet. */
  VOLUME_FLOW: 18,
  /** Piano damper engagement 0 (lifted) to 1 (resting on the strings). */
  DAMPER: 19,
  /**
   * Acoustic pressure in pascals of a coupled air resonator (marimba tube at its open mouth),
   * or zero when there is none.
   */
  RESONATOR_PRESSURE: 20,
  /** Force in newtons the element applies to its support or bridge (input to a coupled body). */
  BRIDGE_FORCE: 21,
  /** Reserved for additive fields. Written as zero. */
  RESERVED_22: 22,
  /** Reserved for additive fields. Written as zero. */
  RESERVED_23: 23
});

/** Number of floats in the fixed exciter record at the start of every frame. */
export const INTERACTION_EXCITER_FIELD_COUNT = 24;

/** Layout of each frame produced by a voice. Frames are flat Float32Array rows of frameLength values. */
export interface InteractionStateLayout {
  /** Exciter kind this voice reports. */
  exciterKind: InteractionExciterKind;
  /** Meaning of the element section. */
  displacementKind: InteractionDisplacementKind;
  /** Number of element displacement values; the element velocity section has the same count. */
  displacementCount: number;
  /**
   * For string-profile and bore-pressure: sample positions as fractions 0..1 along the element
   * (0 at the bridge or mouthpiece). Empty for modal.
   */
  profilePositions: Float32Array;
  /** Physical element length in metres for string or bore profiles, else zero. */
  elementLength: number;
  /** Number of coupled body (soundboard, violin body) modal coordinates; the body velocity section has the same count. */
  bodyModeCount: number;
  /** Offset of the element displacement section: INTERACTION_EXCITER_FIELD_COUNT. */
  displacementOffset: number;
  /** Offset of the element velocity section. */
  velocityOffset: number;
  /** Offset of the body modal coordinate section. */
  bodyDisplacementOffset: number;
  /** Offset of the body modal velocity section. */
  bodyVelocityOffset: number;
  /** Total floats per frame. */
  frameLength: number;
}

/** Capture options passed to enableInteractionState. */
export interface InteractionStateOptions {
  /** Number of evenly spaced profile sample points for string and bore voices, including both ends. Defaults to 33. */
  profilePointCount?: number;
}

/**
 * A voice that can report its physical interaction state. Capture is off until
 * enableInteractionState is called, so voices that are never asked pay no per-sample cost.
 */
export interface InteractionStateVoice extends InstrumentVoice {
  /** Turns on per-sample tracking (peaks, contact fraction) and returns the frame layout. */
  enableInteractionState(options?: InteractionStateOptions): InteractionStateLayout;
  /**
   * Writes one frame of layout.frameLength values at target[offset], describing the state at
   * the current render instant, then restarts the per-period accumulators (PEAK_NORMAL_FORCE,
   * CONTACT_FRACTION). Must not allocate.
   */
  writeInteractionState(target: Float32Array, offset: number): void;
}

/** A regularly sampled sequence of interaction frames. */
export interface InteractionStateStream {
  /** Layout of every frame. */
  layout: InteractionStateLayout;
  /** Audio sample rate in samples per second. */
  sampleRate: number;
  /** Audio samples between frames. */
  framePeriodFrames: number;
  /** Time in seconds of frame 0. Frame k describes time startTime + k × framePeriodFrames / sampleRate. */
  startTime: number;
  /** Number of frames. */
  frameCount: number;
  /** Row-major frames, frameCount × layout.frameLength values. */
  frames: Float32Array;
}

const DISCRETE_FIELDS: readonly number[] = [
  INTERACTION_FIELD.EXCITER_KIND,
  INTERACTION_FIELD.CONTACT,
  INTERACTION_FIELD.STICKING
];

/** Returns true when the voice implements the InteractionStateVoice methods. */
export function isInteractionStateVoice(voice: InstrumentVoice): voice is InteractionStateVoice {
  const candidate = voice as Partial<InteractionStateVoice>;
  return (
    typeof candidate.enableInteractionState === 'function' &&
    typeof candidate.writeInteractionState === 'function'
  );
}

/** Builds a layout with consistent section offsets. */
export function createInteractionStateLayout(options: {
  exciterKind: InteractionExciterKind;
  displacementKind: InteractionDisplacementKind;
  displacementCount: number;
  profilePositions?: Float32Array;
  elementLength?: number;
  bodyModeCount?: number;
}): InteractionStateLayout {
  const {
    exciterKind,
    displacementKind,
    displacementCount,
    profilePositions = new Float32Array(0),
    elementLength = 0,
    bodyModeCount = 0
  } = options;
  if (
    !(Number.isSafeInteger(displacementCount) && displacementCount >= 0) ||
    !(Number.isSafeInteger(bodyModeCount) && bodyModeCount >= 0)
  ) {
    throw new RangeError('createInteractionStateLayout counts must be non-negative integers');
  }
  const displacementOffset = INTERACTION_EXCITER_FIELD_COUNT;
  const velocityOffset = displacementOffset + displacementCount;
  const bodyDisplacementOffset = velocityOffset + displacementCount;
  const bodyVelocityOffset = bodyDisplacementOffset + bodyModeCount;
  return {
    exciterKind,
    displacementKind,
    displacementCount,
    profilePositions,
    elementLength,
    bodyModeCount,
    displacementOffset,
    velocityOffset,
    bodyDisplacementOffset,
    bodyVelocityOffset,
    frameLength: bodyVelocityOffset + bodyModeCount
  };
}

/** Creates evenly spaced profile positions from 0 to 1 inclusive. */
export function createProfilePositions(pointCount: number): Float32Array {
  if (!(Number.isSafeInteger(pointCount) && pointCount >= 2)) {
    throw new RangeError('createProfilePositions requires at least two points');
  }
  const positions = new Float32Array(pointCount);
  for (let pointIndex = 0; pointIndex < pointCount; pointIndex++) {
    positions[pointIndex] = pointIndex / (pointCount - 1);
  }
  return positions;
}

/** Copies frame frameIndex of the stream into target, which needs layout.frameLength entries. */
export function readInteractionFrame(
  stream: InteractionStateStream,
  frameIndex: number,
  target: Float32Array = new Float32Array(stream.layout.frameLength)
): Float32Array {
  const {frameLength} = stream.layout;
  if (!(Number.isInteger(frameIndex) && frameIndex >= 0 && frameIndex < stream.frameCount)) {
    throw new RangeError('readInteractionFrame frameIndex is outside the stream');
  }
  target.set(stream.frames.subarray(frameIndex * frameLength, (frameIndex + 1) * frameLength));
  return target;
}

/**
 * Interpolates the state at a time in seconds into target without allocating. Continuous fields
 * are linearly interpolated; EXCITER_KIND, CONTACT and STICKING take the earlier frame's value;
 * PEAK_NORMAL_FORCE takes the later frame's value, because it summarises the period ending there.
 * Times outside the stream clamp to the first or last frame. Returns false for an empty stream.
 */
export function interpolateInteractionState(
  stream: InteractionStateStream,
  time: number,
  target: Float32Array
): boolean {
  const {frameCount, frames, layout, sampleRate, framePeriodFrames, startTime} = stream;
  if (frameCount === 0) {
    return false;
  }
  const {frameLength} = layout;
  const position = ((time - startTime) * sampleRate) / framePeriodFrames;
  const clamped = Math.min(Math.max(position, 0), frameCount - 1);
  const earlier = Math.floor(clamped);
  const later = Math.min(earlier + 1, frameCount - 1);
  const weight = clamped - earlier;
  const earlierOffset = earlier * frameLength;
  const laterOffset = later * frameLength;
  for (let fieldIndex = 0; fieldIndex < frameLength; fieldIndex++) {
    target[fieldIndex] =
      (1 - weight) * frames[earlierOffset + fieldIndex] + weight * frames[laterOffset + fieldIndex];
  }
  for (let discreteIndex = 0; discreteIndex < DISCRETE_FIELDS.length; discreteIndex++) {
    const fieldIndex = DISCRETE_FIELDS[discreteIndex];
    target[fieldIndex] = frames[earlierOffset + fieldIndex];
  }
  target[INTERACTION_FIELD.PEAK_NORMAL_FORCE] =
    frames[laterOffset + INTERACTION_FIELD.PEAK_NORMAL_FORCE];
  return true;
}

/** Returns the exciter kind encoded in a frame's EXCITER_KIND field. */
export function getInteractionExciterKind(frame: Float32Array, offset = 0): InteractionExciterKind {
  return (
    INTERACTION_EXCITER_KINDS[Math.round(frame[offset + INTERACTION_FIELD.EXCITER_KIND])] ?? 'none'
  );
}
