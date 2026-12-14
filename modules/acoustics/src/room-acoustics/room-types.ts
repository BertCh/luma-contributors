// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';

export {OCTAVE_BAND_CENTER_FREQUENCIES} from '../signal-processing/octave-band-filter';

/** One value per octave band in ascending center frequency order, in the units of the containing field. */
export type OctaveBandValues = readonly [number, number, number, number, number, number];

/** Reflection properties of one room surface. */
export interface SurfaceMaterial {
  /** Human-readable material name. */
  name: string;
  /** Fraction of incident energy absorbed in each octave band, from 0 to 1. */
  absorption: OctaveBandValues;
  /**
   * Fraction of reflected energy redirected from specular paths into diffuse reverberation,
   * from 0 to 1. Defaults to zero and leaves the Eyring absorption and decay rate unchanged.
   */
  scattering?: number;
}

/** Materials assigned to the six faces of a shoebox room. */
export interface ShoeboxSurfaces {
  /** Material on the left wall. */
  left: SurfaceMaterial;
  /** Material on the right wall. */
  right: SurfaceMaterial;
  /** Material on the front wall. */
  front: SurfaceMaterial;
  /** Material on the back wall. */
  back: SurfaceMaterial;
  /** Material on the floor. */
  floor: SurfaceMaterial;
  /** Material on the ceiling. */
  ceiling: SurfaceMaterial;
}

/** Rectangular room dimensions and acoustic surfaces. */
export interface RoomGeometry {
  /** Geometry model used for the room. */
  kind: 'shoebox';
  /** Interior width in metres. */
  width: number;
  /** Interior depth in metres. */
  depth: number;
  /** Interior height in metres. */
  height: number;
  /** Acoustic material for each face. */
  surfaces: ShoeboxSurfaces;
}

/** Inputs for an impulse response between a source and listener in a room. */
export interface ImpulseResponseOptions {
  /** Room dimensions and surface materials. */
  room: RoomGeometry;
  /** Source position in room coordinates, in metres. */
  sourcePosition: Vector3Tuple;
  /** Listener position in room coordinates, in metres. */
  listenerPosition: Vector3Tuple;
  /** Output sample rate in samples per second. */
  sampleRate: number;
  /** Optional impulse response length in seconds. */
  duration?: number;
  /** Maximum number of surface reflections along a path. Zero includes only the direct path. */
  maximumReflectionOrder?: number;
  /** Sound speed in metres per second. Defaults to 343. */
  speedOfSound?: number;
  /** Whether to include energy loss from air absorption. */
  airAbsorption?: boolean;
  /** Whether to synthesize diffuse scattering and the stochastic late tail. Defaults to true. */
  lateReverberation?: boolean;
  /** Equal-power transition duration in seconds. Defaults to 0.02. */
  crossfadeTime?: number;
  /** Number of output channels. Defaults to one. */
  channelCount?: 1 | 2;
  /** Separation of the stereo receivers in metres. Defaults to 0.175. */
  earSpacing?: number;
  /** Counterclockwise rotation in radians about +z from facing +y. Defaults to zero. */
  listenerAzimuth?: number;
  /** Integer random seed for the diffuse tail. Defaults to one. */
  seed?: number;
}

/** Default speed of sound in air in metres per second. */
export const SPEED_OF_SOUND = 343;
