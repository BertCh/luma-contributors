// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {MATERIALS} from './materials';
export type {MaterialName, MaterialProperties} from './materials';
export type {ModalBoundaryCondition, ModalModel, Vector3Tuple} from './modal-model';
export {
  computeBarFrequencies,
  computeBeamCharacteristicRoots,
  createBarModalModel,
  solveBarLengthForFrequency,
  solveBarThicknessForFrequency,
  solveBarUndercutDepthForFrequency,
  solveBarUndercutForPartialRatio,
  solveBarUndercutForPartialRatios
} from './bar-modes';
export type {BarBoundaryCondition, BarModalOptions, BarUndercut} from './bar-modes';
export {computeDampingRatios, computeDecayTime60} from './damping';
export type {DampingModel} from './damping';
export {
  computeBaffledMembraneAddedMass,
  computeMembraneFrequencies,
  createMembraneModalModel,
  solveMembraneTensionForFrequency
} from './membrane-modes';
export type {MembraneModalOptions} from './membrane-modes';
export {
  computeCircularPlateFrequencies,
  computeRectangularPlateFrequencies,
  createCircularPlateModalModel,
  createRectangularPlateModalModel
} from './plate-modes';
export type {
  CircularPlateBoundaryCondition,
  CircularPlateModalOptions,
  RectangularPlateModalOptions
} from './plate-modes';
export {
  computeBoxedPlateRadiationWeights,
  computeRadiationWeightsFromSurface,
  computeSlenderTubeRadiationWeights,
  computeThinBodyRadiationWeights
} from './radiation';
export type {
  BoxedPlateRadiationSamples,
  RadiationOptions,
  SlenderTubeRadiationSamples,
  StripCrossSection,
  SurfaceRadiationModel,
  ThinBodyRadiationSamples
} from './radiation';
export {
  computeBesselJ,
  computeBesselJDerivative,
  computeBesselJZeros,
  computeModifiedBesselI,
  computeModifiedBesselIDerivative,
  findRootsByScanning
} from './special-functions';
export {
  computeStringFrequencies,
  computeStringInharmonicity,
  createStringModalModel,
  solveStringLengthForFrequency,
  solveStringTensionForFrequency
} from './string-modes';
export type {StringModalOptions} from './string-modes';
export {
  computeCholeskyFactorization,
  computeEigenResidualNorm,
  computeSymmetricEigendecomposition,
  computeTridiagonalEigendecomposition,
  solveCholeskySystem,
  solveGeneralizedSymmetricEigenproblem
} from './linear-algebra/dense-matrix';
export type {SymmetricEigendecomposition} from './linear-algebra/dense-matrix';
export {solveSparseGeneralizedEigenproblem} from './linear-algebra/lanczos';
export type {GeneralizedEigenOptions, GeneralizedEigenResult} from './linear-algebra/lanczos';
export {
  computeSparseCholeskyFactorization,
  solveSparseCholeskySystem
} from './linear-algebra/sparse-cholesky';
export type {SparseCholeskyFactor, SparseCholeskyOptions} from './linear-algebra/sparse-cholesky';
export {
  addScaledSparseMatrices,
  applyDirichletConstraints,
  computeSparseEigenResidualNorm,
  convertSparseToDense,
  multiplySparseMatrixVector,
  reduceSparseMatrix,
  SparseMatrixBuilder
} from './linear-algebra/sparse-matrix';
export type {CompressedSparseRowMatrix} from './linear-algebra/sparse-matrix';
export {computeModalMultipoleMoments, computeRadiationDampingRatios} from './radiation';
export type {ModalMultipoleMoments, ModalSurfaceSamples} from './radiation';
export {
  computeBeamElementMatrices,
  evaluateBeamShapeFunctions
} from './finite-element/beam-elements';
export type {BeamSection} from './finite-element/beam-elements';
export {createBeamModalModel} from './finite-element/beam-modal-model';
export type {BeamModalOptions} from './finite-element/beam-modal-model';
export {assembleSolidMatrices} from './finite-element/tetrahedral-elements';
export {computeSolidModesForMesh, createSolidModalModel} from './finite-element/solid-modal-model';
export type {SolidModalOptions, SolidModalStatistics} from './finite-element/solid-modal-model';
export {createBoxTetrahedralMesh} from './mesh/tetrahedral-box';
export {createCylinderTetrahedralMesh} from './mesh/tetrahedral-cylinder';
export {
  computeBoundaryNodeNormals,
  computeTetrahedralMeshVolume,
  convertToQuadraticTetrahedralMesh,
  extractBoundarySurface
} from './mesh/tetrahedral-mesh';
export type {TetrahedralMesh} from './mesh/tetrahedral-mesh';
export {computeTetrahedralMeshSamples} from './mesh/tetrahedral-mesh-sampling';
export {createRevolvedShellTetrahedralMesh} from './mesh/tetrahedral-revolved-shell';
export {createAxisymmetricModalModel} from './finite-element/axisymmetric-modal-model';
export type {
  AxisymmetricModalModel,
  AxisymmetricModalOptions,
  AxisymmetricModalStatistics,
  AxisymmetricModeInfo
} from './finite-element/axisymmetric-modal-model';
export type {AxisymmetricOrderStatistics} from './finite-element/axisymmetric-order';
export {
  createAxisymmetricRectangleSectionMesh,
  createAxisymmetricSectionMesh
} from './finite-element/axisymmetric-section-mesh';
export type {
  AxisymmetricRectangleSectionOptions,
  AxisymmetricSectionMesh,
  AxisymmetricSectionOptions
} from './finite-element/axisymmetric-section-mesh';
export {createChurchBellProfile, solveBellScaleForFrequency} from './finite-element/bell-profiles';
export {AIR_AT_20_CELSIUS} from './structural-acoustic/structural-acoustic-types';
export type {
  AcousticBoundaryCondition,
  AcousticFluid,
  AcousticModalModel,
  AcousticModalStatistics,
  AcousticOpening,
  RadiationListener,
  StructuralAcousticInterface,
  StructuralModalPart,
  StructuralSurfaceQuadrature
} from './structural-acoustic/structural-acoustic-types';
export {
  assembleAcousticBoundaryMass,
  assembleAcousticMatrices
} from './structural-acoustic/acoustic-elements';
export {createAcousticModalModel} from './structural-acoustic/acoustic-modal-model';
export type {AcousticModalOptions} from './structural-acoustic/acoustic-modal-model';
export {
  createSolidStructuralPart,
  selectSurfaceSamples
} from './structural-acoustic/structural-parts';
export {createMembraneStructuralPart} from './structural-acoustic/membrane-finite-element';
export type {MembranePartOptions} from './structural-acoustic/membrane-finite-element';
export {computeSkewSymmetricSchurDecomposition} from './structural-acoustic/skew-symmetric-decomposition';
export type {
  SkewSymmetricSchurDecomposition,
  SkewSymmetricSchurOptions
} from './structural-acoustic/skew-symmetric-decomposition';
export {
  computeCoupledListenerCoefficients,
  createCoupledModalSystem
} from './structural-acoustic/coupled-modal-system';
export type {
  CoupledModalSystem,
  CoupledModalSystemOptions
} from './structural-acoustic/coupled-modal-system';
export {createStructuredGridTetrahedralMesh} from './instrument-geometry/structured-grid-mesh';
export type {
  StructuredGridMesh,
  StructuredGridMeshOptions
} from './instrument-geometry/structured-grid-mesh';
export {
  computeBoundaryTriangleArea,
  computeEquivalentRadius,
  selectBoundaryTriangles
} from './instrument-geometry/boundary-selection';
export {
  convertToQuadraticTriangleMesh,
  createDiskTriangleMesh
} from './instrument-geometry/disk-triangle-mesh';
export type {TriangleMesh2D} from './instrument-geometry/disk-triangle-mesh';
export {createMarimbaGeometry} from './instrument-geometry/marimba-geometry';
export {createTimpaniGeometry} from './instrument-geometry/timpani-geometry';
export {createViolinGeometry} from './instrument-geometry/violin-geometry';
export {createHarpGeometry} from './instrument-geometry/harp-geometry';
export {
  createChurchBellGeometry,
  createTubularBellGeometry
} from './instrument-geometry/bell-geometry';
export type {
  ChurchBellParameters,
  HarpParameters,
  InstrumentGeometry,
  InstrumentModalSystemOptions,
  InstrumentParameters,
  MarimbaParameters,
  TimpaniParameters,
  TubularBellParameters,
  ViolinParameters,
  WettedRegion
} from './instrument-geometry/instrument-geometry-types';
export {
  buildInstrumentModalSystem,
  collectInstrumentTransferables
} from './instrument-geometry/build-instrument-modal-system';
export type {InstrumentModalSystemResult} from './instrument-geometry/build-instrument-modal-system';
export {computeInstrumentCacheKey} from './instrument-geometry/instrument-cache-key';
