// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Load the processor with audioWorklet.addModule using the bundled ./physical-synthesis/worklet
// entry point. That module registers the processor when it runs in the audio worklet scope.

export {EXCITATION_KINDS} from './excitation';
export type {ExcitationEvent, ExcitationKind} from './excitation';
export type {InstrumentVoice} from './instrument-voice';
export {
  AIR_DENSITY,
  REFERENCE_A4_FREQUENCY,
  REFERENCE_A4_MIDI_NOTE,
  SPEED_OF_SOUND_IN_AIR,
  computeCentsDifference,
  computeMidiNoteFrequency,
  computeModalDecayTime
} from './tuning';
export {
  ChunkedRenderer,
  measureRenderSpeed,
  renderOffline,
  renderOfflineWithModalFrames,
  sortExcitationEvents
} from './offline-renderer';
export type {
  ChunkedRendererOptions,
  ModalFrameOptions,
  RenderedChunk,
  RenderedModalAudio
} from './offline-renderer';
export {MALLETS, computeContactForce, computeHertzianContact} from './hertzian-contact';
export type {HertzianContact, HertzianContactOptions, MalletProperties} from './hertzian-contact';
export {ModalResonatorBank, solveTubeLength} from './modal-resonator-bank';
export type {ModalResonatorBankOptions, TubeResonatorProperties} from './modal-resonator-bank';
export {
  createFreeFreeBarModel,
  createTimpaniModel,
  createTubularBellModel,
  createUndercutBarModel,
  solveFreeFreeBarLength,
  solveTimpaniTension,
  solveTubularBellLength
} from './percussion-models';
export type {
  FreeFreeBarModelOptions,
  TimpaniModelOptions,
  TubularBellModelOptions,
  UndercutBarModelOptions
} from './percussion-models';
export {
  computeMarimbaBarWidth,
  createMarimbaBar,
  createTimpani,
  createTubularBell
} from './percussion-instruments';
export type {
  MarimbaBarOptions,
  PercussionInstrument,
  PercussionInstrumentOptions
} from './percussion-instruments';
export {
  STRING_MATERIALS,
  computeLinearDensity,
  computePartialDecayRate,
  computePartialDecayTime,
  computeStringFundamental,
  computeStiffStringInharmonicity,
  computeStringPartialFrequency,
  computeWaveImpedance,
  createStringPhysicalProperties,
  solveStringTension
} from './string-physics';
export type {
  StringMaterialName,
  StringMaterialProperties,
  StringPhysicalOptions,
  StringPhysicalProperties
} from './string-physics';
export {
  DelayLine,
  DispersionAllpassCascade,
  OnePoleLossFilter,
  ThiranAllpass,
  computeLoopDelayCompensation,
  designDispersionFilter,
  designLossFilter,
  designThiranAllpass
} from './waveguide-components';
export type {LoopDelayCompensation, PhaseDelayFilter} from './waveguide-components';
export {ExtendedKarplusStrong, WaveguideString} from './waveguide-string';
export type {ExtendedKarplusStrongOptions, WaveguideStringOptions} from './waveguide-string';
export {createHarpString} from './string-instruments';
export {BowedString, computeSchellengForceLimits} from './bowed-string';
export type {BowedStringOptions} from './bowed-string';
export {createCelloString, createViolinString} from './bowed-instruments';
export type {
  BowedInstrument,
  BowedInstrumentOptions,
  CelloStringName,
  ViolinStringName
} from './bowed-instruments';
export {PianoString, createSoundboardModel} from './piano-string';
export type {
  PianoHammerProperties,
  PianoStringModeLayout,
  PianoStringOptions,
  SoundboardModel,
  SoundboardOptions
} from './piano-string';
export {createPianoNote} from './piano-instruments';
export type {PianoNote, PianoNoteOptions} from './piano-instruments';
export {
  BreathEnvelope,
  FLUTE_EMBOUCHURE_END_CORRECTION,
  JET_CONVECTION_FRACTION,
  JetConvectionAverage,
  OPEN_END_CORRECTION,
  OpenEndReflection,
  WindBore,
  computeBoreImpedance,
  solveClarinetBoreLength,
  solveFluteBoreLength,
  solveFluteEmbouchure
} from './wind-physics';
export type {WindVoiceOptions} from './wind-physics';
export {CLARINET_BORE_RADIUS, ClarinetVoice} from './clarinet-voice';
export type {ClarinetVoiceOptions} from './clarinet-voice';
export {FLUTE_BORE_RADIUS, FluteVoice} from './flute-voice';
export type {FluteVoiceOptions} from './flute-voice';
export {createClarinet, createFlute} from './wind-instruments';
export {INSTRUMENT_KINDS, createInstrumentVoice} from './instrument-descriptor';
export type {InstrumentDescriptor} from './instrument-descriptor';
export {PHYSICAL_SYNTHESIS_PROCESSOR_NAME} from './worklet-protocol';
export type {
  PhysicalSynthesisProcessorRequest,
  PhysicalSynthesisProcessorResponse
} from './worklet-protocol';
export {createPhysicalSynthesisProcessorClass} from './physical-synthesis-processor';
export type {
  PhysicalSynthesisProcessorOptions,
  PhysicalSynthesisProcessorPort
} from './physical-synthesis-processor';
export type {HarpStringOptions} from './string-instruments';
export type {ViolinStringOptions} from './bowed-instruments';
export {computeImpliedRestitution} from './hertzian-contact';
export {
  INTERACTION_EXCITER_FIELD_COUNT,
  INTERACTION_EXCITER_KINDS,
  INTERACTION_FIELD,
  createInteractionStateLayout,
  createProfilePositions,
  getInteractionExciterKind,
  interpolateInteractionState,
  isInteractionStateVoice,
  readInteractionFrame
} from './interaction-state';
export type {
  InteractionDisplacementKind,
  InteractionExciterKind,
  InteractionStateLayout,
  InteractionStateOptions,
  InteractionStateStream,
  InteractionStateVoice
} from './interaction-state';
export {
  ElementStemRenderer,
  collectElementStemTransferables,
  renderElementStemsOffline
} from './element-stem-renderer';
export type {
  ElementStem,
  ElementStemChunk,
  ElementStemRendererOptions,
  ElementStemSource
} from './element-stem-renderer';
export {computeStemGroupPosition, groupElementStems, mixStemGroups} from './stem-grouping';
export type {StemGroup, StemGroupingElement, StemGroupingOptions} from './stem-grouping';
export {
  ModalBodyCoupling,
  createHarpSoundboardModel,
  createViolinBodyModel
} from './modal-body';
export type {ModalBodyCouplingOptions, ModalBodyOptions} from './modal-body';
export {createHarpBodyModel} from './harp-body';
export type {HarpBodyOptions} from './harp-body';
export {CoupledModalVoice} from './coupled-modal-voice';
export type {CoupledModalExcitationEvent, CoupledModalVoiceOptions} from './coupled-modal-voice';
export {
  adaptCoupledSurfaceVelocitySource,
  captureCoupledSurfaceVelocities,
  createCoupledSurfaceVelocitySampler
} from './coupled-surface-velocity';
export type {
  CoupledSurfaceVelocityCaptureOptions,
  CoupledSurfaceVelocitySampler,
  CoupledSurfaceVelocitySamplerOptions,
  CoupledSurfaceVelocitySource
} from './coupled-surface-velocity';
