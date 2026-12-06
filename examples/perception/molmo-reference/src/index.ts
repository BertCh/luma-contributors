// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  loadMolmoReferenceAnswer,
  loadMolmoReferenceManifest,
  readMolmoReferenceManifest
} from './reference-loader';
export type {
  MolmoReferenceAnswer,
  MolmoReferenceCameraEvaluation,
  MolmoReferenceEntry,
  MolmoReferenceManifest,
  MolmoReferenceQuestion
} from './reference-loader';
export {
  adaptMolmoBoxForAP3D,
  adaptObjectBoxForAP3D,
  createAP3DGravityFrame,
  packAP3DCameraToGravity
} from './ap3d-box-adapter';
export type {
  AP3DBox,
  AP3DBoxAdaptation,
  AP3DGravityFrame,
  AP3DScoringRoute
} from './ap3d-box-adapter';
export {addAP3DBoxComparison, GPUAP3DBoxAdapter, GPU_AP3D_BOX_STATUS} from './gpu-ap3d-box-adapter';
export type {
  AP3DBoxComparisonProps,
  AP3DParameterizedBoxComparisonProps,
  GPUAP3DBoxAdapterOutput,
  GPUAP3DBoxAdapterProps
} from './gpu-ap3d-box-adapter';
export {addTrackMaskEvaluation, prepareTrackMaskSlots} from './gpu-track-mask-evaluation';
export type {TrackMaskEvaluationProps, TrackMaskLabelSource} from './gpu-track-mask-evaluation';
export {
  getMolmoReferencePinhole,
  prepareMolmoReferenceMasks,
  scoreMolmoReferenceVideoTracks,
  selectMolmoReferenceCamera,
  selectMolmoReferenceQuestion
} from './reference-evaluation';
export type {
  MolmoReferenceMaskAnnotation,
  MolmoReferenceMaskPlanes,
  MolmoReferenceTrackPoint
} from './reference-evaluation';
