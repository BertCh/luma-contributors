// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';

/** Physical mechanism that transfers energy to an instrument. */
export type ExcitationKind = 'strike' | 'pluck' | 'bow' | 'breath' | 'hammer';

/** Every excitation kind, in declaration order, for validation and user interfaces. */
export const EXCITATION_KINDS: readonly ExcitationKind[] = Object.freeze([
  'strike',
  'pluck',
  'bow',
  'breath',
  'hammer'
]);

/** A timed physical input to an instrument voice. */
export interface ExcitationEvent {
  /** Event time in seconds on the audio clock. */
  time: number;
  /** Mechanism that produces the excitation. */
  kind: ExcitationKind;
  /** Normalized position from 0 to 1 along a string or bore, or a mesh point in metres. */
  position: number | Vector3Tuple;
  /** Peak applied force in newtons. */
  force?: number;
  /** Mallet, hammer, or bow velocity in metres per second. */
  velocity?: number;
  /** Breath pressure in pascals, or bow force in newtons. */
  pressure?: number;
  /** Contact or sustain duration in seconds. */
  duration?: number;
  /** Optional zero-based mesh vertex index for the excitation. */
  vertexIndex?: number;
}
