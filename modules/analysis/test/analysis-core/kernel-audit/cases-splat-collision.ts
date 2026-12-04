// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatClearanceCorridor,
  GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH,
  GPUSplatCollisionQuery,
  GPUSplatWalkableSurface,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS,
  GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS,
  GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildClearanceCorridor(
  {graph, view}: KernelAuditContext,
  waypointCount: number,
  sceneCount: number,
  usePackedParameters: boolean
) {
  const sectionCount = waypointCount - 1;
  const emptyBuffer = sceneCount === 0 ? view('float32x3', 1).buffer : undefined;
  const sceneView = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format
  ) =>
    emptyBuffer
      ? graph.createDataView(emptyBuffer, {format, length: 0, byteOffset: emptyBuffer.byteLength})
      : view(format, sceneCount);
  graph.add(
    new GPUSplatClearanceCorridor({
      search: 'exhaustive',
      scene: {
        positions: sceneView('float32x3'),
        scales: sceneView('float32x3'),
        rotations: sceneView('float32x4'),
        opacities: sceneView('float32'),
        mask: sceneView('uint32')
      },
      path: view('float32x3', waypointCount),
      parameters: usePackedParameters
        ? view('float32', GPU_SPLAT_CLEARANCE_CORRIDOR_PARAMETER_LENGTH)
        : undefined,
      output: {
        positions: view('float32x3', sectionCount),
        radii: view('float32', sectionCount),
        clearance: view('float32', sectionCount),
        validity: view('uint32', sectionCount),
        obstacleIds: view('uint32', sectionCount),
        rowStatus: view('uint32', sectionCount),
        firstBlockedOrUnresolvedSection: view('uint32', 1),
        status: {
          count: view('uint32', 1),
          complete: view('uint32', 1),
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1)
        }
      }
    })
  );
}

function buildCollisionQuery(
  {graph, view}: KernelAuditContext,
  sceneCount: number,
  usePackedParameters: boolean,
  search: 'exhaustive' | 'indexed' = 'exhaustive'
) {
  const poseCount =
    search === 'indexed' ? 128 : GPU_SPLAT_COLLISION_QUERY_MAXIMUM_PAIRS / sceneCount;
  graph.add(
    new GPUSplatCollisionQuery({
      search,
      scene: {
        positions: view('float32x3', sceneCount),
        scales: view('float32x3', sceneCount),
        rotations: view('float32x4', sceneCount),
        opacities: view('float32', sceneCount),
        mask: view('uint32', sceneCount)
      },
      queries: {
        positions: view('float32x3', poseCount),
        radii: view('float32x3', poseCount),
        rotations: view('float32x4', poseCount)
      },
      ...(search === 'indexed' ? {sourceIds: view('uint32', sceneCount)} : {}),
      parameters: usePackedParameters
        ? view('float32', GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH)
        : undefined,
      output: {
        collides: view('uint32', poseCount),
        collisionCount: view('uint32', poseCount),
        nearestMargin: view('float32', poseCount),
        ...(search === 'indexed' ? {nearestSourceIds: view('uint32', poseCount)} : {}),
        validity: view('uint32', poseCount),
        status: {
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    })
  );
}

export const SPLAT_COLLISION_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatClearanceCorridor',
    name: 'maximum waypoints with packed runtime parameters',
    build: context => buildClearanceCorridor(context, 4097, 12, true)
  },
  {
    exportName: 'GPUSplatClearanceCorridor',
    name: 'maximum prepared scene rows and near-maximum pairs',
    build: context => buildClearanceCorridor(context, 2, 52428, false)
  },
  {
    exportName: 'GPUSplatClearanceCorridor',
    name: 'empty scene with zero-row views at the buffer end',
    build: context => buildClearanceCorridor(context, 2, 0, false)
  },
  {
    exportName: 'GPUSplatCollisionQuery',
    name: 'maximum pairs with packed runtime parameters',
    build: context => buildCollisionQuery(context, 256, true)
  },
  {
    exportName: 'GPUSplatCollisionQuery',
    name: 'maximum scene rows and pairs with default parameters',
    build: context => buildCollisionQuery(context, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS, false)
  },
  {
    exportName: 'GPUSplatCollisionQuery',
    name: 'indexed scene and subtree task limits with mask, parameters and source IDs',
    build: context =>
      buildCollisionQuery(context, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS, true, 'indexed')
  },
  {
    exportName: 'GPUSplatWalkableSurface',
    name: 'maximum layers, reach and capsule pairs with packed frame and lattice views',
    build: ({graph, view}) => {
      const sceneCount = 256;
      const capsuleCount = GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS / sceneCount;
      const width = 16;
      const height = 16;
      const cellCount = width * height;
      const layerCount = GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS;
      graph.add(
        new GPUSplatWalkableSurface({
          scene: {
            positions: view('float32x3', sceneCount),
            scales: view('float32x3', sceneCount),
            rotations: view('float32x4', sceneCount),
            opacities: view('float32', sceneCount),
            mask: view('uint32', sceneCount)
          },
          grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
          minimumElevation: 0,
          layerHeight: 0.5,
          layerCount,
          maximumReachCells: GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS,
          parameters: view('float32', GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH),
          latticeParameters: view('float32', GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH),
          capsules: {
            search: 'exhaustive',
            positions: view('float32x3', capsuleCount),
            radii: view('float32', capsuleCount),
            halfLengths: view('float32', capsuleCount)
          },
          output: {
            occupancy: view('uint32', cellCount * layerCount),
            elevation: view('float32', cellCount),
            slowness: view('float32', cellCount),
            validity: view('uint32', cellCount),
            regionLabels: view('uint32', cellCount),
            status: {
              invalidCount: view('uint32', 1),
              unresolvedCount: view('uint32', 1),
              candidateOverflow: view('uint32', 1),
              approximation: view('uint32', 1),
              iterationCount: view('uint32', 1),
              converged: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              complete: view('uint32', 1)
            },
            collisions: {
              collides: view('uint32', capsuleCount),
              validity: view('uint32', capsuleCount),
              status: {
                invalidCount: view('uint32', 1),
                unresolvedCount: view('uint32', 1),
                complete: view('uint32', 1)
              }
            }
          }
        })
      );
    }
  }
];
