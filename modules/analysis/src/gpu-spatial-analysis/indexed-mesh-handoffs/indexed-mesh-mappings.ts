// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUMeshSignedDistanceFieldProps} from '../mesh-signed-distance-field/gpu-mesh-signed-distance-field';
import type {
  GPUWindingNumberMeshInput,
  GPUWindingNumberProps
} from '../winding-number/gpu-winding-number';
import type {GPUMeshDifferentialOperatorsProps} from '../mesh-differential/gpu-mesh-differential-operators';
import {
  MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
  MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT
} from '../mesh-differential/mesh-differential-parameters';
import type {GPUTerrainAdaptiveMeshOutput} from '../../gpu-terrain/terrain-adaptive-mesh/gpu-terrain-adaptive-mesh';
import type {GPULabelSurfaceNetsOutput} from '../../raster-analysis/label-surface-nets/gpu-label-surface-nets';
import type {GPUVolumeIsosurfaceOutput} from '../../raster-analysis/volume-isosurface/gpu-volume-isosurface';
import type {GPUVolumeVoxelizationTriangleMesh} from '../../raster-analysis/voxelization/gpu-volume-voxelization';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUIndexedMesh,
  type GPUIndexedMeshStatusValues
} from '../../analysis-core/representation-contract/gpu-indexed-mesh';
import {validateIndexedMeshCartesianFrame} from '../../analysis-core/representation-contract/indexed-mesh-cartesian-frame';
import type {GPURepresentationFrame} from '../../analysis-core/representation-contract/representation-descriptor';
import {validateGPURepresentationFrameCompatibility} from '../../analysis-core/representation-contract/representation-frame';

export type GPUIndexedMeshHandoffOptions = Readonly<{
  /** Accept extracted geometry whose optional smoothing exhausted its iteration budget. Defaults to false. */
  allowBudgetLimitedSmoothing?: boolean;
}>;

/** Maps either isosurface topology mode. `frame` describes the stored XYZ lattice output. */
export function getGPUVolumeIsosurfaceMesh(
  id: string,
  output: GPUVolumeIsosurfaceOutput,
  frame: GPURepresentationFrame
): GPUIndexedMesh {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must be a volume isosurface output'
  );
  const {positions, triangles, normals, sourceCellRows, status} = captureConstructionFields(
    output,
    ['positions', 'triangles', 'normals', 'sourceCellRows', 'status']
  );
  return new GPUIndexedMesh(id, {
    frame,
    positions,
    triangles,
    normals,
    triangleSourceRows: sourceCellRows,
    status
  });
}

/** Maps the sample-index mesh and its smoothing status. The source output retains interface labels. */
export function getGPULabelSurfaceNetsMesh(
  id: string,
  output: GPULabelSurfaceNetsOutput,
  frame: GPURepresentationFrame
): GPUIndexedMesh {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must be a label surface nets output'
  );
  const {positions, triangles, sourceCellRows, status} = captureConstructionFields(output, [
    'positions',
    'triangles',
    'sourceCellRows',
    'status'
  ]);
  return new GPUIndexedMesh(id, {
    frame,
    positions,
    triangles,
    triangleSourceRows: sourceCellRows,
    status
  });
}

/** Maps affine XY and elevation. DEM sample rows follow the vertex domain. */
export function getGPUTerrainAdaptiveMesh(
  id: string,
  output: GPUTerrainAdaptiveMeshOutput,
  frame: GPURepresentationFrame
): GPUIndexedMesh {
  validateRequirement(
    id,
    output != null && typeof output === 'object',
    'output must be an adaptive terrain mesh output'
  );
  const {vertices, triangles, vertexSourceRows, status} = captureConstructionFields(output, [
    'vertices',
    'triangles',
    'vertexSourceRows',
    'status'
  ]);
  validateRequirement(
    id,
    status != null && typeof status === 'object',
    'output.status must supply terrain mesh status views'
  );
  // Terrain's iteration count describes hierarchy levels, not optional smoothing.
  const geometryStatus = captureConstructionFields(status, [
    'vertexCount',
    'requiredVertexCount',
    'count',
    'requiredCount',
    'overflow',
    'complete'
  ]);
  return new GPUIndexedMesh(id, {
    frame,
    positions: vertices,
    triangles,
    vertexSourceRows,
    status: geometryStatus
  });
}

/**
 * Validates a fresh producer snapshot before differential consumption. Size outputs from these views.
 * Recheck after every producer submission, even when reusing a graph with the same lengths.
 */
export function getGPUIndexedMeshDifferentialInputs<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues,
  expectedFrame: GPURepresentationFrame,
  options?: GPUIndexedMeshHandoffOptions
): Pick<GPUMeshDifferentialOperatorsProps, 'positions' | 'triangles' | 'spatialContext'> {
  const {positions, triangles, spatialContext} = getCompleteMeshViews(
    graph,
    mesh,
    status,
    expectedFrame,
    ['native'],
    options
  );
  validateCapacity(
    mesh.id,
    'status.count',
    triangles.length,
    1,
    MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT,
    'MESH_DIFFERENTIAL_MAXIMUM_TRIANGLE_COUNT'
  );
  validateCapacity(
    mesh.id,
    'status.vertexCount',
    positions.length,
    3,
    MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT,
    'MESH_DIFFERENTIAL_MAXIMUM_VERTEX_COUNT'
  );
  return {positions, triangles, spatialContext};
}

/**
 * Validates a fresh producer snapshot before voxelization, including a complete empty mesh.
 * Recheck after every producer submission, even when reusing a graph with the same lengths.
 */
export function getGPUIndexedMeshVoxelizationInputs<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues,
  expectedFrame: GPURepresentationFrame,
  options: Pick<GPUVolumeVoxelizationTriangleMesh, 'mode' | 'candidateCapacity'> &
    GPUIndexedMeshHandoffOptions
): {input: GPUVolumeVoxelizationTriangleMesh; spatialContext?: GPUSpatialContext} {
  validateRequirement(
    mesh.id,
    options != null && typeof options === 'object',
    'options must specify mode and candidateCapacity'
  );
  const settings = captureConstructionFields(options, [
    'mode',
    'candidateCapacity',
    'allowBudgetLimitedSmoothing'
  ]);
  const {positions, triangles, spatialContext} = getCompleteMeshViews(
    graph,
    mesh,
    status,
    expectedFrame,
    ['native', 'none'],
    settings
  );
  return {
    input: {
      kind: 'mesh',
      positions,
      indices: triangles,
      mode: settings.mode,
      candidateCapacity: settings.candidateCapacity
    },
    spatialContext
  };
}

/** Borrows exact live vertices and triangles from a complete mesh submission. */
export function getGPUIndexedMeshSignedDistanceInputs<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues,
  expectedFrame: GPURepresentationFrame,
  options?: GPUIndexedMeshHandoffOptions
): Pick<GPUMeshSignedDistanceFieldProps, 'positions' | 'triangles' | 'spatialContext'> {
  const {positions, triangles, spatialContext} = getCompleteMeshViews(
    graph,
    mesh,
    status,
    expectedFrame,
    ['native'],
    options
  );
  return {positions, triangles, spatialContext};
}

/** Borrows exact live mesh prefixes for winding queries in the matching Cartesian frame. */
export function getGPUIndexedMeshWindingNumberInputs<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues,
  expectedFrame: GPURepresentationFrame,
  options?: GPUIndexedMeshHandoffOptions
): Omit<GPUWindingNumberMeshInput, 'queries'> & Pick<GPUWindingNumberProps, 'spatialContext'> {
  const {positions, triangles, spatialContext} = getCompleteMeshViews(
    graph,
    mesh,
    status,
    expectedFrame,
    ['native', 'none'],
    options
  );
  return {kind: 'triangle-mesh', positions, triangles, spatialContext};
}

function getCompleteMeshViews<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  mesh: GPUIndexedMesh,
  status: GPUIndexedMeshStatusValues,
  expectedFrame: GPURepresentationFrame,
  metrics: readonly GPUSpatialContext['metric'][],
  options: GPUIndexedMeshHandoffOptions | undefined
) {
  validateGPURepresentationFrameCompatibility(mesh.id, mesh.frame, expectedFrame);
  const spatialContext = resolveGPUSpatialContext(
    `${mesh.id} frame.spatialContext`,
    mesh.frame.spatialContext ?? expectedFrame.spatialContext,
    {coordinateSpaces: ['planar'], metrics}
  );
  validateIndexedMeshCartesianFrame(mesh.id, mesh.frame, spatialContext);
  const views = mesh.getLiveViews(graph, status);
  validateRequirement(
    mesh.id,
    views.status.overflow === 0,
    'status.overflow must be 0 for a static mesh consumer'
  );
  validateRequirement(
    mesh.id,
    views.status.complete === 1,
    'status.complete must be 1 for a static mesh consumer'
  );
  validateRequirement(
    mesh.id,
    views.status.iterationLimitReached !== 1 || options?.allowBudgetLimitedSmoothing === true,
    'status.iterationLimitReached must be 0 unless options.allowBudgetLimitedSmoothing is true'
  );
  return {...views, spatialContext};
}
