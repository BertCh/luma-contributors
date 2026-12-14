// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  filterOctaveBand,
  OCTAVE_BAND_CENTER_FREQUENCIES,
  splitOctaveBands
} from '../signal-processing/octave-band-filter';
export type {OctaveBandFilterOptions} from '../signal-processing/octave-band-filter';
export {SPEED_OF_SOUND} from './room-types';
export type {
  ImpulseResponseOptions,
  OctaveBandValues,
  RoomGeometry,
  ShoeboxSurfaces,
  SurfaceMaterial
} from './room-types';
export {
  AIR_ABSORPTION_DECIBELS_PER_KILOMETRE,
  ROOM_SURFACE_MATERIALS,
  computeAirAbsorption,
  getAirAttenuationCoefficients
} from './materials';
export type {AirAbsorptionOptions} from './materials';
export {ROOM_PRESETS} from './room-presets';
export type {RoomPreset} from './room-presets';
export {
  computeSchroederDecay,
  estimateReverberationTime,
  getMeanAbsorption,
  getMixingTime,
  getRoomSurfaceArea,
  getRoomVolume,
  measureReverberationTime
} from './reverberation-time';
export type {
  ReverberationTimeMeasurement,
  ReverberationTimeMeasurementOptions,
  ReverberationTimeOptions
} from './reverberation-time';
export {computeRoomAcousticMetrics} from './room-acoustic-metrics';
export type {
  RoomAcousticMetrics,
  RoomDecayMetrics,
  RoomOctaveBandMetrics
} from './room-acoustic-metrics';
export {
  MAXIMUM_DEFAULT_REFLECTION_ORDER,
  computeImageSources,
  computeImpulseResponse
} from './image-source-method';
export type {
  ImageSource,
  ImageSourceReflectionCounts,
  RoomImpulseResponse
} from './image-source-method';
export {
  computeEarlyReflections,
  computeSourceEarlyResponses,
  renderEarlyImpulseResponse,
  renderSharedLateTail
} from './source-early-reflections';
export type {
  EarlyImpulseResponseOptions,
  EarlyReflection,
  EarlyReflectionOptions,
  EarlyReflections,
  SharedLateTailOptions,
  SourceEarlyResponseOptions
} from './source-early-reflections';
export {
  computeHybridImpulseResponse,
  createRoomSourcePulse,
  getRoomSourceTerm,
  getShoeboxFaceAdmittances,
  simulateRoomPressureResponse3D
} from './hybrid-room-response';
export type {
  HybridImpulseResponseDiagnostics,
  HybridImpulseResponseOptions,
  HybridRoomImpulseResponse,
  RoomPressureResponse3D,
  RoomPressureSimulationOptions,
  RoomWallAbsorption
} from './hybrid-room-response';
