// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {A4_FREQUENCY, A4_MIDI_NOTE} from './performance-action';
export type {ControlEnvelope, PerformanceAction} from './performance-action';
export type {Articulation, Score, ScoreNote, ScorePart, TempoChange, TempoMap} from './score-types';
export {convertBeatsToSeconds, convertSecondsToBeats, createTempoMap} from './tempo-map';
export {
  createScore,
  formatPitchName,
  getPitchFrequency,
  parsePitchName,
  parseVoiceNotation
} from './score-notation';
export type {ScoreAuthoringOptions, VoiceNotationOptions} from './score-notation';
export {
  BACH_INVENTION_8_BEATS_PER_MINUTE,
  BACH_INVENTION_8_MEASURE_COUNT,
  BACH_INVENTION_8_SCORE,
  createBachInvention8Arrangement
} from './bach-invention-8';
export type {BachInvention8Arrangement} from './bach-invention-8';
export {convertTicksToSeconds, parseMidiFile} from './midi-file';
export type {MidiParseOptions, MidiParseResult, MidiPartInfo, MidiTempoChange} from './midi-file';
export {
  getChunksToRender,
  INSTRUMENT_PROFILES,
  PerformancePlayhead,
  planRenderChunks,
  schedulePerformance
} from './performance-scheduler';
export type {
  InstrumentPerformanceProfile,
  PerformanceMeasurePosition,
  PerformancePlayheadOptions,
  PerformanceRenderChunkOptions,
  PerformanceSchedule,
  PerformanceScheduleOptions,
  RenderChunk
} from './performance-scheduler';
export {planPerformanceGestures, sampleExciterTrajectory} from './gesture-planner';
export type {
  ExciterLimits,
  ExciterTrajectory,
  GestureElement,
  GesturePlan,
  GesturePlanOptions,
  PartGestureOptions,
  PlannedContact
} from './gesture-planner';
