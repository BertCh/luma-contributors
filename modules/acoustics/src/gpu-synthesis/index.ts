// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  EXCITATION_KIND_CODE,
  EXCITATION_RECORD,
  EXCITATION_RECORD_FLOATS,
  SYNTHESIS_BLOCK_FRAMES,
  SYNTHESIS_SAMPLE_RATE
} from './gpu-synthesis-types';
export type {
  GPUSynthesisBank,
  ScheduledExcitation,
  SynthesisBankTwin
} from './gpu-synthesis-types';
export {
  clearExcitationRecords,
  createExcitationRecords,
  writeExcitationRecord
} from './excitation-records';
export type {ExcitationRecordFields} from './excitation-records';

export {GPUModalBank} from './gpu-modal-bank';
export type {GPUModalBankProps} from './gpu-modal-bank';
export {ModalBankTwin} from './modal-bank-cpu';
export {
  getModalBankLayout,
  MODAL_CONTACT_SLOTS,
  MODAL_CONTACT_STATE,
  packModalBankParameters,
  resolveModalExcitationVertex
} from './modal-bank-parameters';
export type {
  ModalBankElement,
  ModalBankElementLayout,
  ModalBankLayout,
  ModalBankOptions
} from './modal-bank-parameters';

export {GPUStiffStringBank} from './gpu-stiff-string-bank';
export type {FiniteDifferenceBankViews, GPUStiffStringBankProps} from './gpu-stiff-string-bank';
export {StiffStringBankTwin} from './string-bank-cpu';
export {
  createStiffStringBankParameters,
  getStiffStringDisplacementLength,
  STRING_HAMMER_STATE_FLOATS
} from './string-bank-parameters';
export type {
  StiffStringBankLayout,
  StiffStringBankOptions,
  StiffStringProperties
} from './string-bank-parameters';

export {GPUMembraneBank} from './gpu-membrane-bank';
export type {GPUMembraneBankProps} from './gpu-membrane-bank';
export {MembraneBankTwin} from './membrane-bank-cpu';
export {
  createMembraneBankParameters,
  getMembraneDisplacementLength
} from './membrane-bank-parameters';
export type {
  MembraneBankLayout,
  MembraneBankOptions,
  MembranePhysicalProperties
} from './membrane-bank-parameters';

export {createGPUMimoConvolver, GPUMimoConvolver} from './gpu-mimo-convolver';
export type {GPUMimoConvolverOptions, GPUMimoConvolverProps} from './gpu-mimo-convolver';
export {createCPUMimoConvolver} from './mimo-convolver-cpu';
export type {
  MimoConvolver,
  MimoConvolverFactory,
  MimoConvolverLayout,
  MimoConvolverSpec
} from './mimo-convolver-types';

export {GPUSynthesisEngine} from './gpu-synthesis-engine';
export {CPUSynthesisEngine} from './synthesis-engine-cpu';
export {getFrameForTime} from './excitation-scheduler';
export type {ExcitationScheduleState} from './excitation-scheduler';
export type {
  LateExcitationPolicy,
  ScheduleResult,
  SynthesisBlock,
  SynthesisElement,
  SynthesisElementInteraction,
  SynthesisEngine,
  SynthesisEngineProps,
  SynthesisEngineState,
  SynthesisEngineStats,
  SynthesisInteractionEvent,
  SynthesisInteractionTimeline,
  SynthesisMembraneElement,
  SynthesisModalElement,
  SynthesisPercentiles,
  SynthesisScheduledExcitation,
  SynthesisStringElement,
  SynthesisTimeAnchor,
  SynthesisVisualState
} from './synthesis-engine-types';

export {MappedReadbackRing} from './mapped-readback';
