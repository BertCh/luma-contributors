// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {WAVE_COURANT_LIMIT_1D, WAVE_COURANT_LIMIT_2D} from './wave-simulation-types';
export type {
  WaveBoundaryCondition,
  WaveGridDescriptor,
  WaveSimulationParameters
} from './wave-simulation-types';

export {
  computeWaveEquationOnCPU,
  getWaveEquationParameterValues,
  WAVE_EQUATION_PARAMETER_LENGTH,
  WaveEquationSimulator
} from './wave-equation-cpu';
export type {WaveFieldState, WaveSourceParameters} from './wave-equation-cpu';
export {
  WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
  WAVE_EQUATION_MAXIMUM_CELLS,
  WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION
} from './wave-equation-grid';
export {
  getDiscreteWaveModeFrequency,
  getRectangularMembraneModeFrequency,
  getStableTimeStep,
  getWaveModeFrequency1D,
  getWaveStabilityLimit
} from './wave-mode-frequencies';
export {
  createRoomSliceWaveGrid,
  createWaveGridForRegion,
  estimateWaveSimulationCost
} from './wave-grid-planning';
export type {
  RoomSliceWaveGridOptions,
  WaveGridRegionOptions,
  WaveSimulationCost
} from './wave-grid-planning';
export {GPUWaveEquation1D} from './gpu-wave-equation-1d';
export type {GPUWaveEquation1DOutput, GPUWaveEquation1DProps} from './gpu-wave-equation-1d';
export {GPUWaveEquation2D} from './gpu-wave-equation-2d';
export type {GPUWaveEquation2DOutput, GPUWaveEquation2DProps} from './gpu-wave-equation-2d';
export {GPUWaveEquationOperation} from './gpu-wave-equation-operation';
export type {WaveEquationOperationProps} from './gpu-wave-equation-operation';
export {CPUWaveEquationOperation} from './cpu-wave-equation-operation';
export {
  WaveSourceInjector,
  computeSurfaceNormalVelocities,
  sampleSourceVelocity
} from './wave-source-injection';
export type {WaveSourceInjectorOptions} from './wave-source-injection';

export {WAVE_CELL_SOLID, WAVE_COURANT_LIMIT_3D} from './wave-equation-3d-types';
export type {
  SurfaceVelocitySource,
  WaveFaceAdmittances3D,
  WaveField3DSourceTarget,
  WaveGrid3DDescriptor,
  WaveSpatialGrid3D
} from './wave-equation-3d-types';
export {
  createHallWaveGrid3D,
  createNearFieldWaveGrid3D,
  estimateWaveSimulationCost3D,
  getAdmittanceFromAbsorption,
  getAdmittanceFromRandomIncidenceAbsorption,
  getDiscreteRoomModeFrequency3D,
  getMaximumWaveTimeStep3D,
  getNormalIncidenceReflection,
  getRoomModeFrequency3D,
  getStableTimeStep3D,
  getWaveEquation3DMaterialAdmittanceValues,
  getWaveEquation3DParameterValues,
  WAVE_ABSORBING_FACE_ADMITTANCES,
  WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT,
  WAVE_EQUATION_3D_PARAMETER_LENGTH,
  WAVE_RIGID_FACE_ADMITTANCES
} from './wave-equation-3d-grid';
export type {HallWaveGrid3D, NearFieldWaveGrid3D} from './wave-equation-3d-grid';
export {computeWaveEquation3DOnCPU, WaveEquation3DSimulator} from './wave-equation-3d-cpu';
export type {WaveEquation3DOptions, WaveEquation3DSubmissionOptions} from './wave-equation-3d-cpu';
export {GPUWaveEquation3D} from './gpu-wave-equation-3d';
export type {GPUWaveEquation3DOutput, GPUWaveEquation3DProps} from './gpu-wave-equation-3d';
export {
  applySolidToCellMaterials,
  assignSurfaceMaterial3D,
  createCellMaterials3D,
  createTriangleSurfaceSamples,
  voxelizeTriangleMesh
} from './mesh-voxelizer-3d';
export type {TriangleMesh3D, VoxelizedSolid3D, VoxelSurfaceCells3D} from './mesh-voxelizer-3d';
export {
  createSurfaceVelocitySource,
  SurfaceVelocityInjector3D
} from './surface-velocity-injection-3d';
export type {SurfaceVelocityInjector3DOptions} from './surface-velocity-injection-3d';
export {
  computeMaximumAbsoluteValue,
  extractWaveFieldSlice,
  getWaveField3DTextureLayout,
  getWaveFieldSliceIndex,
  packWaveField3DForTexture,
  WaveFieldColourScale
} from './wave-field-3d-readout';
